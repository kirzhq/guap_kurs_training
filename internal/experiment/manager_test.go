package experiment

import (
	"context"
	"errors"
	"net"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"go.uber.org/zap"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	"github.com/kirzhq/guap_kurs_training/internal/fakeworker"
	"github.com/kirzhq/guap_kurs_training/internal/model"
	"github.com/kirzhq/guap_kurs_training/internal/nodes"
	"github.com/kirzhq/guap_kurs_training/internal/trainer"
	"github.com/kirzhq/guap_kurs_training/internal/transport/workerclient"
	"github.com/kirzhq/guap_kurs_training/pb"
)

// fakeRunner вместо настоящего обучения делает steps шагов, вызывая хуки как тренер.
// Если block не nil, перед завершением ждёт, пока его закроют или отменят ctx.
type fakeRunner struct {
	steps int
	err   error
	block chan struct{}

	mu   sync.Mutex
	cfgs []trainer.Config
}

func (r *fakeRunner) Run(ctx context.Context, cfg trainer.Config, hooks trainer.Hooks) (*model.Weights, error) {
	r.mu.Lock()
	r.cfgs = append(r.cfgs, cfg)
	r.mu.Unlock()

	w := model.NewWeights()
	w.Tensors["W1"] = model.Tensor{Name: "W1", Shape: []int{1}, Data: []float32{1}}
	for i := range r.steps {
		if hooks.Pause != nil {
			if err := hooks.Pause.Wait(ctx); err != nil {
				return w, err
			}
		}
		hooks.OnStep(trainer.StepMetric{Epoch: 1, Step: i, Loss: 1 / float32(i+1), Samples: 10, Duration: 10 * time.Millisecond})
	}
	if r.steps > 0 {
		hooks.OnWeights(w.Clone())
		hooks.OnEval(trainer.EvalMetric{Epoch: 1, Loss: 0.3, Accuracy: 0.9})
	}
	if r.block != nil {
		select {
		case <-r.block:
		case <-ctx.Done():
			return w, ctx.Err()
		}
	}
	return w, r.err
}

// fakeRecognizer отвечает заданными вероятностями.
type fakeRecognizer struct {
	probs []float32
	err   error
}

func (f fakeRecognizer) Recognize(context.Context, string, *pb.RecognizeRequest) (*pb.RecognizeResponse, error) {
	if f.err != nil {
		return nil, f.err
	}
	return &pb.RecognizeResponse{Probabilities: f.probs}, nil
}

// recordingPublisher запоминает все сообщения.
type recordingPublisher struct {
	mu   sync.Mutex
	msgs []any
}

func (p *recordingPublisher) Publish(msg any) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.msgs = append(p.msgs, msg)
}

func (p *recordingPublisher) statuses() []Status {
	p.mu.Lock()
	defer p.mu.Unlock()
	var out []Status
	for _, m := range p.msgs {
		if s, ok := m.(StatusMessage); ok {
			out = append(out, s.Status)
		}
	}
	return out
}

func (p *recordingPublisher) count(kind string) int {
	p.mu.Lock()
	defer p.mu.Unlock()
	n := 0
	for _, m := range p.msgs {
		switch m.(type) {
		case StepMessage:
			if kind == "step" {
				n++
			}
		case EpochMessage:
			if kind == "epoch" {
				n++
			}
		}
	}
	return n
}

func validParams() Params {
	return Params{
		Name:         "adam-128",
		LayerSizes:   []int32{784, 128, 10},
		Activation:   "relu",
		Optimizer:    "adam",
		LearningRate: 0.001,
		BatchSize:    64,
		Epochs:       2,
		Workers:      1,
	}
}

func testSettings() Settings {
	return Settings{TrainSize: 1000, RecognizeTimeout: time.Second}
}

type testEnv struct {
	m   *Manager
	reg *nodes.Registry
	run *fakeRunner
	pub *recordingPublisher
}

func newTestEnv(t *testing.T, run *fakeRunner, rec Recognizer, nodeCount int) testEnv {
	t.Helper()
	reg := nodes.NewRegistry()
	for i := range nodeCount {
		reg.Register(string(rune('a'+i)) + ":1")
	}
	pub := &recordingPublisher{}
	m, err := NewManager(run, rec, reg, pub, testSettings(), zap.NewNop())
	if err != nil {
		t.Fatalf("NewManager: %v", err)
	}
	t.Cleanup(m.Close)
	return testEnv{m: m, reg: reg, run: run, pub: pub}
}

// waitStatus ждёт, пока эксперимент перейдёт в нужный статус.
func waitStatus(t *testing.T, m *Manager, id int64, want Status) Experiment {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for {
		exp, err := m.Get(id)
		if err != nil {
			t.Fatalf("Get: %v", err)
		}
		if exp.Status == want {
			return exp
		}
		if time.Now().After(deadline) {
			t.Fatalf("status = %s, want %s", exp.Status, want)
		}
		time.Sleep(time.Millisecond)
	}
}

func TestCreateInvalidParams(t *testing.T) {
	env := newTestEnv(t, &fakeRunner{}, fakeRecognizer{}, 1)
	tests := []struct {
		name   string
		modify func(*Params)
	}{
		{"empty name", func(p *Params) { p.Name = " " }},
		{"one layer", func(p *Params) { p.LayerSizes = []int32{784} }},
		{"first layer not 784", func(p *Params) { p.LayerSizes = []int32{100, 10} }},
		{"last layer not 10", func(p *Params) { p.LayerSizes = []int32{784, 5} }},
		{"zero hidden layer", func(p *Params) { p.LayerSizes = []int32{784, 0, 10} }},
		{"unknown activation", func(p *Params) { p.Activation = "softplus" }},
		{"unknown optimizer", func(p *Params) { p.Optimizer = "rmsprop" }},
		{"zero learning rate", func(p *Params) { p.LearningRate = 0 }},
		{"zero batch", func(p *Params) { p.BatchSize = 0 }},
		{"batch larger than train set", func(p *Params) { p.BatchSize = 1001 }},
		{"zero epochs", func(p *Params) { p.Epochs = 0 }},
		{"zero workers", func(p *Params) { p.Workers = 0 }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p := validParams()
			tt.modify(&p)
			if _, err := env.m.Create(p); !errors.Is(err, ErrInvalidParams) {
				t.Fatalf("err = %v, want ErrInvalidParams", err)
			}
		})
	}
	if len(env.m.List()) != 0 {
		t.Fatal("invalid experiments must not be saved")
	}
}

func TestCreateListGet(t *testing.T) {
	env := newTestEnv(t, &fakeRunner{}, fakeRecognizer{}, 1)

	first, err := env.m.Create(validParams())
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	second, _ := env.m.Create(validParams())

	if first.ID != 1 || second.ID != 2 {
		t.Fatalf("ids = %d, %d; want 1, 2", first.ID, second.ID)
	}
	if first.Status != StatusCreated || first.StartedAt != nil || first.FinishedAt != nil {
		t.Fatalf("new experiment = %+v", first)
	}
	list := env.m.List()
	if len(list) != 2 || list[0].ID != 1 || list[1].ID != 2 {
		t.Fatalf("list = %+v", list)
	}
	if _, err := env.m.Get(3); !errors.Is(err, ErrNotFound) {
		t.Fatalf("Get(3) err = %v, want ErrNotFound", err)
	}
}

func TestCreateCopiesLayerSizes(t *testing.T) {
	env := newTestEnv(t, &fakeRunner{}, fakeRecognizer{}, 1)
	p := validParams()
	exp, _ := env.m.Create(p)
	p.LayerSizes[1] = 999
	got, _ := env.m.Get(exp.ID)
	if got.LayerSizes[1] != 128 {
		t.Fatal("experiment shares layer_sizes with the caller")
	}
}

func TestStartRunsToFinish(t *testing.T) {
	env := newTestEnv(t, &fakeRunner{steps: 3}, fakeRecognizer{}, 1)
	exp, _ := env.m.Create(validParams())

	if err := env.m.Start(exp.ID); err != nil {
		t.Fatalf("Start: %v", err)
	}
	got := waitStatus(t, env.m, exp.ID, StatusFinished)

	if got.StartedAt == nil || got.FinishedAt == nil {
		t.Fatalf("times not set: %+v", got)
	}
	if got.CurrentStep != 2 || got.CurrentEpoch != 1 {
		t.Fatalf("current = epoch %d step %d, want 1 and 2", got.CurrentEpoch, got.CurrentStep)
	}
	metrics, _ := env.m.Metrics(exp.ID)
	if len(metrics) != 3 {
		t.Fatalf("metrics = %d, want 3", len(metrics))
	}
	if metrics[0].TestLoss != nil || metrics[2].TestAccuracy == nil || *metrics[2].TestAccuracy != 0.9 {
		t.Fatal("test metrics must be only on the last step of the epoch")
	}
	if metrics[0].SamplesPerSec != 1000 {
		t.Fatalf("samples_per_sec = %v, want 1000 (10 samples / 10ms)", metrics[0].SamplesPerSec)
	}
	if !slices.Equal(env.pub.statuses(), []Status{StatusRunning, StatusFinished}) {
		t.Fatalf("published statuses = %v", env.pub.statuses())
	}
	if env.pub.count("step") != 3 || env.pub.count("epoch") != 1 {
		t.Fatalf("published %d steps and %d epochs, want 3 and 1", env.pub.count("step"), env.pub.count("epoch"))
	}

	// Конфиг тренера собран из параметров.
	cfg := env.run.cfgs[0]
	if cfg.ExperimentID != "1" || cfg.Workers != 1 || cfg.Init != model.He || cfg.Network.Activation != pb.Activation_ACTIVATION_RELU {
		t.Fatalf("trainer config = %+v", cfg)
	}
}

func TestStartConflicts(t *testing.T) {
	run := &fakeRunner{block: make(chan struct{})}
	env := newTestEnv(t, run, fakeRecognizer{}, 1)
	first, _ := env.m.Create(validParams())
	second, _ := env.m.Create(validParams())

	if err := env.m.Start(first.ID); err != nil {
		t.Fatalf("Start: %v", err)
	}
	if err := env.m.Start(second.ID); !errors.Is(err, ErrConflict) {
		t.Fatalf("second Start err = %v, want ErrConflict", err)
	}
	if err := env.m.Start(first.ID); !errors.Is(err, ErrConflict) {
		t.Fatalf("Start of running err = %v, want ErrConflict", err)
	}
	if err := env.m.Start(42); !errors.Is(err, ErrNotFound) {
		t.Fatalf("Start(42) err = %v, want ErrNotFound", err)
	}

	close(run.block)
	waitStatus(t, env.m, first.ID, StatusFinished)
	if err := env.m.Start(first.ID); !errors.Is(err, ErrConflict) {
		t.Fatalf("Start of finished err = %v, want ErrConflict", err)
	}
	// Первый закончился — второй теперь можно.
	if err := env.m.Start(second.ID); err != nil {
		t.Fatalf("Start second after first finished: %v", err)
	}
}

func TestStartNotEnoughNodes(t *testing.T) {
	env := newTestEnv(t, &fakeRunner{}, fakeRecognizer{}, 1)
	p := validParams()
	p.Workers = 2
	exp, _ := env.m.Create(p)

	if err := env.m.Start(exp.ID); !errors.Is(err, ErrNoNodes) {
		t.Fatalf("err = %v, want ErrNoNodes", err)
	}
	if got, _ := env.m.Get(exp.ID); got.Status != StatusCreated {
		t.Fatalf("status = %s, want created", got.Status)
	}
}

func TestPauseResumeStop(t *testing.T) {
	run := &fakeRunner{steps: 2, block: make(chan struct{})}
	env := newTestEnv(t, run, fakeRecognizer{probs: []float32{0.1, 0.7, 0.2}}, 1)
	exp, _ := env.m.Create(validParams())

	if err := env.m.Pause(exp.ID); !errors.Is(err, ErrConflict) {
		t.Fatalf("Pause of created err = %v, want ErrConflict", err)
	}
	if err := env.m.Start(exp.ID); err != nil {
		t.Fatalf("Start: %v", err)
	}

	if err := env.m.Pause(exp.ID); err != nil {
		t.Fatalf("Pause: %v", err)
	}
	waitStatus(t, env.m, exp.ID, StatusPaused)
	if err := env.m.Pause(exp.ID); !errors.Is(err, ErrConflict) {
		t.Fatalf("second Pause err = %v, want ErrConflict", err)
	}
	if err := env.m.Delete(exp.ID); !errors.Is(err, ErrConflict) {
		t.Fatalf("Delete of paused err = %v, want ErrConflict", err)
	}

	if err := env.m.Resume(exp.ID); err != nil {
		t.Fatalf("Resume: %v", err)
	}
	waitStatus(t, env.m, exp.ID, StatusRunning)
	if err := env.m.Resume(exp.ID); !errors.Is(err, ErrConflict) {
		t.Fatalf("Resume of running err = %v, want ErrConflict", err)
	}

	if err := env.m.Stop(exp.ID); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	waitStatus(t, env.m, exp.ID, StatusStopped)
	if err := env.m.Stop(exp.ID); !errors.Is(err, ErrConflict) {
		t.Fatalf("Stop of stopped err = %v, want ErrConflict", err)
	}

	// После остановки веса есть — распознавание работает.
	digit, probs, err := env.m.Recognize(context.Background(), exp.ID, make([]float32, 784))
	if err != nil {
		t.Fatalf("Recognize: %v", err)
	}
	if digit != 1 || len(probs) != 3 {
		t.Fatalf("digit = %d, probs = %v; want 1 and 3 probabilities", digit, probs)
	}

	if err := env.m.Delete(exp.ID); err != nil {
		t.Fatalf("Delete of stopped: %v", err)
	}
	if _, err := env.m.Get(exp.ID); !errors.Is(err, ErrNotFound) {
		t.Fatalf("Get after Delete err = %v, want ErrNotFound", err)
	}
}

func TestStopWhilePaused(t *testing.T) {
	run := &fakeRunner{block: make(chan struct{})}
	env := newTestEnv(t, run, fakeRecognizer{}, 1)
	exp, _ := env.m.Create(validParams())
	_ = env.m.Start(exp.ID)
	if err := env.m.Pause(exp.ID); err != nil {
		t.Fatalf("Pause: %v", err)
	}

	if err := env.m.Stop(exp.ID); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	waitStatus(t, env.m, exp.ID, StatusStopped)
}

func TestTrainingFailed(t *testing.T) {
	env := newTestEnv(t, &fakeRunner{steps: 1, err: errors.New("worker rejected request")}, fakeRecognizer{}, 1)
	exp, _ := env.m.Create(validParams())

	if err := env.m.Start(exp.ID); err != nil {
		t.Fatalf("Start: %v", err)
	}
	got := waitStatus(t, env.m, exp.ID, StatusFailed)
	if !strings.Contains(got.Error, "rejected") {
		t.Fatalf("error = %q, want the training error", got.Error)
	}
	// Упавший эксперимент не держит слот: можно запускать другой.
	next, _ := env.m.Create(validParams())
	if err := env.m.Start(next.ID); err != nil {
		t.Fatalf("Start after failure: %v", err)
	}
}

func TestRecognizeErrors(t *testing.T) {
	run := &fakeRunner{steps: 1, block: make(chan struct{})}
	env := newTestEnv(t, run, fakeRecognizer{probs: []float32{1}}, 1)
	exp, _ := env.m.Create(validParams())
	ctx := context.Background()

	if _, _, err := env.m.Recognize(ctx, 99, make([]float32, 784)); !errors.Is(err, ErrNotFound) {
		t.Fatalf("unknown id err = %v, want ErrNotFound", err)
	}
	if _, _, err := env.m.Recognize(ctx, exp.ID, make([]float32, 784)); !errors.Is(err, ErrConflict) {
		t.Fatalf("created err = %v, want ErrConflict", err)
	}
	_ = env.m.Start(exp.ID)
	if _, _, err := env.m.Recognize(ctx, exp.ID, make([]float32, 784)); !errors.Is(err, ErrConflict) {
		t.Fatalf("running err = %v, want ErrConflict", err)
	}
	close(run.block)
	waitStatus(t, env.m, exp.ID, StatusFinished)

	if _, _, err := env.m.Recognize(ctx, exp.ID, make([]float32, 10)); !errors.Is(err, ErrInvalidParams) {
		t.Fatalf("wrong pixel count err = %v, want ErrInvalidParams", err)
	}
	env.reg.SetState("a:1", nodes.StateUnavailable)
	if _, _, err := env.m.Recognize(ctx, exp.ID, make([]float32, 784)); !errors.Is(err, ErrNoNodes) {
		t.Fatalf("no nodes err = %v, want ErrNoNodes", err)
	}
}

func TestRecognizeAllNodesFail(t *testing.T) {
	env := newTestEnv(t, &fakeRunner{steps: 1}, fakeRecognizer{err: status.Error(codes.Unavailable, "down")}, 2)
	exp, _ := env.m.Create(validParams())
	_ = env.m.Start(exp.ID)
	waitStatus(t, env.m, exp.ID, StatusFinished)

	if _, _, err := env.m.Recognize(context.Background(), exp.ID, make([]float32, 784)); !errors.Is(err, ErrNoNodes) {
		t.Fatalf("err = %v, want ErrNoNodes", err)
	}
}

func TestStepPublishThrottled(t *testing.T) {
	reg := nodes.NewRegistry()
	reg.Register("a:1")
	pub := &recordingPublisher{}
	settings := testSettings()
	settings.StepPublishEvery = time.Hour
	m, _ := NewManager(&fakeRunner{steps: 50}, fakeRecognizer{}, reg, pub, settings, zap.NewNop())
	t.Cleanup(m.Close)
	exp, _ := m.Create(validParams())

	_ = m.Start(exp.ID)
	waitStatus(t, m, exp.ID, StatusFinished)

	if n := pub.count("step"); n != 1 {
		t.Fatalf("step messages = %d, want 1 (throttled)", n)
	}
	// В историю попадают все шаги, ограничение только на рассылку.
	if metrics, _ := m.Metrics(exp.ID); len(metrics) != 50 {
		t.Fatalf("metrics = %d, want 50", len(metrics))
	}
}

func TestCloseStopsRunningExperiment(t *testing.T) {
	run := &fakeRunner{block: make(chan struct{})}
	env := newTestEnv(t, run, fakeRecognizer{}, 1)
	exp, _ := env.m.Create(validParams())
	_ = env.m.Start(exp.ID)

	env.m.Close()

	if got, _ := env.m.Get(exp.ID); got.Status != StatusStopped {
		t.Fatalf("status after Close = %s, want stopped", got.Status)
	}
}

func TestNewManagerInvalid(t *testing.T) {
	reg := nodes.NewRegistry()
	if _, err := NewManager(nil, fakeRecognizer{}, reg, NopPublisher{}, testSettings(), zap.NewNop()); !errors.Is(err, ErrInvalidManagerConfig) {
		t.Fatalf("nil runner err = %v", err)
	}
	bad := testSettings()
	bad.TrainSize = 0
	if _, err := NewManager(&fakeRunner{}, fakeRecognizer{}, reg, NopPublisher{}, bad, zap.NewNop()); !errors.Is(err, ErrInvalidManagerConfig) {
		t.Fatalf("zero train size err = %v", err)
	}
}

// TestFullCycleWithRealWorkers: менеджер + настоящий тренер + два fake-воркера по gRPC.
func TestFullCycleWithRealWorkers(t *testing.T) {
	reg := nodes.NewRegistry()
	for range 2 {
		reg.Register(startFakeWorker(t))
	}
	pool, err := workerclient.NewPool(time.Second)
	if err != nil {
		t.Fatalf("NewPool: %v", err)
	}
	t.Cleanup(func() { _ = pool.Close() })
	tr, err := trainer.NewTrainer(reg, pool, trainer.Settings{
		CallTimeout: time.Second, EvalTimeout: time.Second, MaxRounds: 3, RetryDelay: 10 * time.Millisecond,
	}, zap.NewNop())
	if err != nil {
		t.Fatalf("NewTrainer: %v", err)
	}
	m, err := NewManager(tr, pool, reg, NopPublisher{}, Settings{TrainSize: 200, RecognizeTimeout: time.Second}, zap.NewNop())
	if err != nil {
		t.Fatalf("NewManager: %v", err)
	}
	t.Cleanup(m.Close)

	p := validParams()
	p.LayerSizes = []int32{784, 16, 10}
	p.BatchSize, p.Epochs, p.Workers = 50, 2, 2
	exp, err := m.Create(p)
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	if err := m.Start(exp.ID); err != nil {
		t.Fatalf("Start: %v", err)
	}
	got := waitStatus(t, m, exp.ID, StatusFinished)
	if got.CurrentEpoch != 2 || got.CurrentStep != 7 {
		t.Fatalf("finished at epoch %d step %d, want 2 and 7", got.CurrentEpoch, got.CurrentStep)
	}
	metrics, _ := m.Metrics(exp.ID)
	if len(metrics) != 8 {
		t.Fatalf("metrics = %d, want 8 (2 epochs x 4 steps)", len(metrics))
	}

	digit, probs, err := m.Recognize(context.Background(), exp.ID, make([]float32, 784))
	if err != nil {
		t.Fatalf("Recognize: %v", err)
	}
	// Fake worker даёт всем 10 классам по 0.1 — argmax берёт первый.
	if digit != 0 || len(probs) != 10 {
		t.Fatalf("digit = %d, probs = %v", digit, probs)
	}
}

func startFakeWorker(t *testing.T) string {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	srv := grpc.NewServer()
	pb.RegisterWorkerServer(srv, fakeworker.NewServer(0))
	go func() { _ = srv.Serve(lis) }()
	t.Cleanup(srv.Stop)
	return lis.Addr().String()
}
