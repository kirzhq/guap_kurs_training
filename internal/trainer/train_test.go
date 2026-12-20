package trainer

import (
	"context"
	"errors"
	"math"
	"slices"
	"sync"
	"testing"
	"time"

	"go.uber.org/zap"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	"github.com/kirzhq/guap_kurs_training/internal/fakeworker"
	"github.com/kirzhq/guap_kurs_training/internal/model"
	"github.com/kirzhq/guap_kurs_training/internal/nodes"
	"github.com/kirzhq/guap_kurs_training/internal/transport/workerclient"
	"github.com/kirzhq/guap_kurs_training/pb"
)

// Evaluate у подделки: возвращает evalErr или постоянную оценку.
func (f *fakeWorkers) Evaluate(_ context.Context, _ string, _ *pb.EvaluateRequest) (*pb.EvaluateResponse, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.evalCalls++
	if f.evalErr != nil {
		return nil, f.evalErr
	}
	return &pb.EvaluateResponse{Loss: 0.5, Accuracy: 0.9, SampleCount: 100}, nil
}

func (f *fakeWorkers) setEvalErr(err error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.evalErr = err
}

func testSettings() Settings {
	return Settings{
		CallTimeout: time.Second,
		EvalTimeout: time.Second,
		MaxRounds:   3,
		RetryDelay:  10 * time.Millisecond,
	}
}

// testConfig — 10 примеров, батч 4: 3 шага на эпоху (4, 4, 2).
func testConfig() Config {
	return Config{
		ExperimentID: "exp-1",
		Network:      &pb.NetworkConfig{LayerSizes: []int32{3, 2}},
		Optimizer:    OptimizerConfig{Kind: OptimizerSGD, LearningRate: 0.1},
		Init:         model.He,
		Seed:         42,
		TrainSize:    10,
		BatchSize:    4,
		Epochs:       2,
	}
}

func newTestTrainer(t *testing.T, addrs ...string) (*Trainer, *nodes.Registry, *fakeWorkers) {
	t.Helper()
	reg := nodes.NewRegistry()
	workers := newFakeWorkers()
	for _, addr := range addrs {
		reg.Register(addr)
		workers.set(addr, constGrads(1))
	}
	tr, err := NewTrainer(reg, workers, testSettings(), zap.NewNop())
	if err != nil {
		t.Fatalf("NewTrainer: %v", err)
	}
	return tr, reg, workers
}

// recorder собирает всё, что тренер сообщает через Hooks.
type recorder struct {
	mu      sync.Mutex
	steps   []StepMetric
	evals   []EvalMetric
	weights []*model.Weights
}

func (r *recorder) hooks() Hooks {
	return Hooks{
		OnStep: func(m StepMetric) { r.mu.Lock(); r.steps = append(r.steps, m); r.mu.Unlock() },
		OnEval: func(m EvalMetric) { r.mu.Lock(); r.evals = append(r.evals, m); r.mu.Unlock() },
		OnWeights: func(w *model.Weights) {
			r.mu.Lock()
			r.weights = append(r.weights, w)
			r.mu.Unlock()
		},
	}
}

func TestConfigValidate(t *testing.T) {
	tests := []struct {
		name   string
		modify func(*Config)
	}{
		{"nil network", func(c *Config) { c.Network = nil }},
		{"one layer", func(c *Config) { c.Network = &pb.NetworkConfig{LayerSizes: []int32{3}} }},
		{"unknown optimizer", func(c *Config) { c.Optimizer.Kind = "rmsprop" }},
		{"zero learning rate", func(c *Config) { c.Optimizer.LearningRate = 0 }},
		{"empty id", func(c *Config) { c.ExperimentID = "" }},
		{"unknown init", func(c *Config) { c.Init = "zeros" }},
		{"zero train size", func(c *Config) { c.TrainSize = 0 }},
		{"zero batch", func(c *Config) { c.BatchSize = 0 }},
		{"batch larger than train", func(c *Config) { c.BatchSize = 11 }},
		{"zero epochs", func(c *Config) { c.Epochs = 0 }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := testConfig()
			tt.modify(&cfg)
			if err := cfg.Validate(); !errors.Is(err, ErrInvalidConfig) {
				t.Fatalf("err = %v, want ErrInvalidConfig", err)
			}
		})
	}
	if err := testConfig().Validate(); err != nil {
		t.Fatalf("valid config: %v", err)
	}
}

func TestStepsPerEpoch(t *testing.T) {
	tests := []struct{ train, batch, want int }{
		{10, 4, 3},
		{10, 5, 2},
		{60000, 64, 938},
		{1, 1, 1},
	}
	for _, tt := range tests {
		cfg := Config{TrainSize: tt.train, BatchSize: tt.batch}
		if got := cfg.StepsPerEpoch(); got != tt.want {
			t.Fatalf("StepsPerEpoch(%d, %d) = %d, want %d", tt.train, tt.batch, got, tt.want)
		}
	}
}

func TestNewOptimizer(t *testing.T) {
	for _, kind := range []OptimizerKind{OptimizerSGD, OptimizerMomentum, OptimizerAdam} {
		if _, err := NewOptimizer(OptimizerConfig{Kind: kind, LearningRate: 0.01}); err != nil {
			t.Fatalf("%s: %v", kind, err)
		}
	}
	if _, err := NewOptimizer(OptimizerConfig{Kind: "rmsprop", LearningRate: 0.01}); err == nil {
		t.Fatal("unknown kind: want error")
	}
}

func TestRunEpochsAndSteps(t *testing.T) {
	tr, _, workers := newTestTrainer(t, addrA, addrB)
	rec := &recorder{}

	w, err := tr.Run(context.Background(), testConfig(), rec.hooks())
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if w == nil {
		t.Fatal("weights are nil")
	}

	// 2 эпохи по 3 шага, номера шагов сквозные.
	if len(rec.steps) != 6 {
		t.Fatalf("steps = %d, want 6", len(rec.steps))
	}
	for i, m := range rec.steps {
		wantEpoch := i/3 + 1
		wantSamples := []int{4, 4, 2}[i%3]
		if m.Step != i || m.Epoch != wantEpoch || m.Samples != wantSamples {
			t.Fatalf("step %d = %+v, want step %d epoch %d samples %d", i, m, i, wantEpoch, wantSamples)
		}
		if math.Abs(float64(m.Loss-1)) > 1e-6 {
			t.Fatalf("step %d loss = %v, want 1", i, m.Loss)
		}
	}

	// Каждая эпоха — каждый пример ровно один раз.
	calls := workers.allCalls()
	epochSize := len(calls) / 2
	for e := range 2 {
		got := coveredIndices(calls[e*epochSize : (e+1)*epochSize])
		if !slices.Equal(got, []int32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}) {
			t.Fatalf("epoch %d indices = %v, want 0..9 once each", e+1, got)
		}
	}

	if len(rec.evals) != 2 || rec.evals[0].Epoch != 1 || rec.evals[1].Epoch != 2 {
		t.Fatalf("evals = %+v, want epochs 1 and 2", rec.evals)
	}
	if rec.evals[0].Accuracy != 0.9 {
		t.Fatalf("eval accuracy = %v, want 0.9", rec.evals[0].Accuracy)
	}
	if len(rec.weights) != 2 {
		t.Fatalf("weight snapshots = %d, want 2", len(rec.weights))
	}
}

func TestRunWeightSnapshotsAreCopies(t *testing.T) {
	tr, _, _ := newTestTrainer(t, addrA)
	rec := &recorder{}

	final, err := tr.Run(context.Background(), testConfig(), rec.hooks())
	if err != nil {
		t.Fatalf("Run: %v", err)
	}

	// Снимок после первой эпохи не должен меняться от второй.
	first := rec.weights[0].Tensors["W1"].Data
	last := final.Tensors["W1"].Data
	if slices.Equal(first, last) {
		t.Fatal("snapshot after epoch 1 equals final weights: snapshot is not a copy or training did nothing")
	}
}

func TestRunSameSeedSameRun(t *testing.T) {
	run := func() ([]call, *model.Weights) {
		tr, _, workers := newTestTrainer(t, addrA)
		w, err := tr.Run(context.Background(), testConfig(), Hooks{})
		if err != nil {
			t.Fatalf("Run: %v", err)
		}
		return workers.allCalls(), w
	}
	calls1, w1 := run()
	calls2, w2 := run()

	for i := range calls1 {
		if !slices.Equal(calls1[i].indices, calls2[i].indices) {
			t.Fatalf("call %d: batches differ between runs with the same seed", i)
		}
	}
	if !slices.Equal(w1.Tensors["W1"].Data, w2.Tensors["W1"].Data) {
		t.Fatal("final weights differ between runs with the same seed")
	}
}

func TestRunWaitsForWorkers(t *testing.T) {
	tr, reg, workers := newTestTrainer(t)
	workers.set(addrA, constGrads(1))

	done := make(chan error, 1)
	go func() {
		_, err := tr.Run(context.Background(), testConfig(), Hooks{})
		done <- err
	}()

	// Узлов нет — обучение ждёт, а не падает.
	select {
	case err := <-done:
		t.Fatalf("Run returned without workers: %v", err)
	case <-time.After(50 * time.Millisecond):
	}

	reg.Register(addrA)
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("Run: %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("Run did not resume after a worker registered")
	}
}

func TestRunCanceled(t *testing.T) {
	tr, _, _ := newTestTrainer(t, addrA)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	steps := 0
	hooks := Hooks{OnStep: func(StepMetric) {
		steps++
		if steps == 2 {
			cancel()
		}
	}}

	w, err := tr.Run(ctx, testConfig(), hooks)

	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	if w == nil {
		t.Fatal("weights at the moment of stop must be returned")
	}
	if steps != 2 {
		t.Fatalf("steps = %d, want 2", steps)
	}
}

func TestRunCanceledWhileWaiting(t *testing.T) {
	tr, _, _ := newTestTrainer(t)
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()

	_, err := tr.Run(ctx, testConfig(), Hooks{})

	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err = %v, want DeadlineExceeded", err)
	}
}

func TestRunRejected(t *testing.T) {
	tr, _, workers := newTestTrainer(t, addrA)
	workers.set(addrA, failWith(status.Error(codes.InvalidArgument, "bad config")))

	_, err := tr.Run(context.Background(), testConfig(), Hooks{})

	if !errors.Is(err, ErrRejected) {
		t.Fatalf("err = %v, want ErrRejected", err)
	}
}

func TestRunEvaluationFailureDoesNotStopTraining(t *testing.T) {
	tr, _, workers := newTestTrainer(t, addrA)
	workers.setEvalErr(status.Error(codes.Unavailable, "down"))
	rec := &recorder{}

	_, err := tr.Run(context.Background(), testConfig(), rec.hooks())

	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if len(rec.steps) != 6 || len(rec.evals) != 0 {
		t.Fatalf("steps = %d, evals = %d; want 6 and 0", len(rec.steps), len(rec.evals))
	}
}

func TestRunInvalidConfig(t *testing.T) {
	tr, _, _ := newTestTrainer(t, addrA)
	cfg := testConfig()
	cfg.Epochs = 0

	if _, err := tr.Run(context.Background(), cfg, Hooks{}); !errors.Is(err, ErrInvalidConfig) {
		t.Fatalf("err = %v, want ErrInvalidConfig", err)
	}
}

func TestNewTrainerInvalid(t *testing.T) {
	reg := nodes.NewRegistry()
	workers := newFakeWorkers()
	bad := testSettings()
	bad.RetryDelay = 0
	tests := []struct {
		name     string
		reg      *nodes.Registry
		workers  Workers
		settings Settings
		log      *zap.Logger
	}{
		{"nil registry", nil, workers, testSettings(), zap.NewNop()},
		{"nil workers", reg, nil, testSettings(), zap.NewNop()},
		{"nil logger", reg, workers, testSettings(), nil},
		{"zero retry delay", reg, workers, bad, zap.NewNop()},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := NewTrainer(tt.reg, tt.workers, tt.settings, tt.log); !errors.Is(err, ErrInvalidStepConfig) {
				t.Fatalf("err = %v, want ErrInvalidStepConfig", err)
			}
		})
	}
}

// TestRunWithRealWorkers — эпоха целиком через gRPC на двух fake-воркерах.
func TestRunWithRealWorkers(t *testing.T) {
	reg := nodes.NewRegistry()
	for range 2 {
		reg.Register(startFakeWorker(t))
	}
	pool, err := workerclient.NewPool(time.Second)
	if err != nil {
		t.Fatalf("NewPool: %v", err)
	}
	t.Cleanup(func() { _ = pool.Close() })
	tr, err := NewTrainer(reg, pool, testSettings(), zap.NewNop())
	if err != nil {
		t.Fatalf("NewTrainer: %v", err)
	}
	cfg := testConfig()
	cfg.Network = &pb.NetworkConfig{LayerSizes: []int32{4, 3, 2}}
	cfg.TrainSize, cfg.BatchSize, cfg.Epochs = 20, 5, 1
	rec := &recorder{}

	if _, err := tr.Run(context.Background(), cfg, rec.hooks()); err != nil {
		t.Fatalf("Run: %v", err)
	}
	if len(rec.steps) != 4 {
		t.Fatalf("steps = %d, want 4", len(rec.steps))
	}
	if len(rec.evals) != 1 || rec.evals[0].Loss != fakeworker.FakeEvalLoss {
		t.Fatalf("evals = %+v, want one with loss ln 10", rec.evals)
	}
}

func TestRunPause(t *testing.T) {
	tr, _, _ := newTestTrainer(t, addrA)
	gate := NewGate()
	steps := make(chan StepMetric, 10)
	hooks := Hooks{
		Pause: gate,
		OnStep: func(m StepMetric) {
			if m.Step == 1 {
				gate.Pause() // пауза после второго шага
			}
			steps <- m
		},
	}
	done := make(chan error, 1)
	go func() {
		_, err := tr.Run(context.Background(), testConfig(), hooks)
		done <- err
	}()

	// Два шага прошли, дальше стоим.
	for range 2 {
		<-steps
	}
	select {
	case m := <-steps:
		t.Fatalf("step %d ran during pause", m.Step)
	case <-time.After(50 * time.Millisecond):
	}

	gate.Resume()
	if err := <-done; err != nil {
		t.Fatalf("Run: %v", err)
	}
	if got := len(steps) + 2; got != 6 {
		t.Fatalf("steps = %d, want 6", got)
	}
}
