package trainer

import (
	"context"
	"errors"
	"math"
	"net"
	"slices"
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
	"github.com/kirzhq/guap_kurs_training/internal/optimizer"
	"github.com/kirzhq/guap_kurs_training/internal/transport/workerclient"
	"github.com/kirzhq/guap_kurs_training/pb"
)

const (
	addrA = "a:1"
	addrB = "b:1"
)

// workerFunc — поведение одного поддельного узла.
type workerFunc func(ctx context.Context, req *pb.ComputeGradientsRequest) (*pb.ComputeGradientsResponse, error)

// call — запись об одном вызове поддельного узла.
type call struct {
	addr    string
	indices []int32
}

// fakeWorkers отвечает за каждый адрес своей функцией и записывает все вызовы.
type fakeWorkers struct {
	mu        sync.Mutex
	behaviors map[string]workerFunc
	calls     []call
	evalErr   error // что вернёт Evaluate; nil — успешная оценка
	evalCalls int
}

func newFakeWorkers() *fakeWorkers {
	return &fakeWorkers{behaviors: make(map[string]workerFunc)}
}

func (f *fakeWorkers) set(addr string, fn workerFunc) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.behaviors[addr] = fn
}

func (f *fakeWorkers) ComputeGradients(ctx context.Context, addr string, req *pb.ComputeGradientsRequest) (*pb.ComputeGradientsResponse, error) {
	f.mu.Lock()
	f.calls = append(f.calls, call{addr: addr, indices: slices.Clone(req.GetSampleIndices())})
	fn := f.behaviors[addr]
	f.mu.Unlock()
	if fn == nil {
		return nil, status.Error(codes.Unavailable, "no behavior for "+addr)
	}
	return fn(ctx, req)
}

func (f *fakeWorkers) allCalls() []call {
	f.mu.Lock()
	defer f.mu.Unlock()
	return slices.Clone(f.calls)
}

// constGrads — узел, который отвечает градиентами, заполненными числом value, и loss = value.
func constGrads(value float32) workerFunc {
	return func(_ context.Context, req *pb.ComputeGradientsRequest) (*pb.ComputeGradientsResponse, error) {
		grads := make([]*pb.Tensor, 0, len(req.GetWeights()))
		for _, w := range req.GetWeights() {
			data := make([]float32, len(w.GetData()))
			for i := range data {
				data[i] = value
			}
			grads = append(grads, &pb.Tensor{Name: w.GetName(), Shape: slices.Clone(w.GetShape()), Data: data})
		}
		return &pb.ComputeGradientsResponse{
			Gradients:   grads,
			Loss:        value,
			SampleCount: int32(len(req.GetSampleIndices())),
		}, nil
	}
}

// failWith — узел, который всегда отвечает ошибкой.
func failWith(err error) workerFunc {
	return func(context.Context, *pb.ComputeGradientsRequest) (*pb.ComputeGradientsResponse, error) {
		return nil, err
	}
}

// hang — узел, который не отвечает, пока не истечёт ctx.
func hang() workerFunc {
	return func(ctx context.Context, _ *pb.ComputeGradientsRequest) (*pb.ComputeGradientsResponse, error) {
		<-ctx.Done()
		return nil, status.FromContextError(ctx.Err()).Err()
	}
}

// testWeights — маленькие веса: W1 2x3 и b1 из двух, всё нули.
func testWeights() *model.Weights {
	w := model.NewWeights()
	w.Tensors["W1"] = model.Tensor{Name: "W1", Shape: []int{2, 3}, Data: make([]float32, 6)}
	w.Tensors["b1"] = model.Tensor{Name: "b1", Shape: []int{2}, Data: make([]float32, 2)}
	return w
}

func testInput(indices ...int32) StepInput {
	return StepInput{
		ExperimentID: "exp-1",
		Step:         0,
		Config:       &pb.NetworkConfig{LayerSizes: []int32{3, 2}},
		Indices:      indices,
	}
}

// newTestRunner собирает StepRunner с SGD(lr=1): тогда новые веса = -средний градиент.
func newTestRunner(t *testing.T, callTimeout time.Duration, maxRounds int, addrs ...string) (*StepRunner, *nodes.Registry, *fakeWorkers) {
	t.Helper()
	reg := nodes.NewRegistry()
	for _, addr := range addrs {
		reg.Register(addr)
	}
	sgd, err := optimizer.NewSGD(1)
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}
	workers := newFakeWorkers()
	r, err := NewStepRunner(reg, workers, sgd, callTimeout, maxRounds, zap.NewNop())
	if err != nil {
		t.Fatalf("NewStepRunner: %v", err)
	}
	return r, reg, workers
}

func nodeState(t *testing.T, reg *nodes.Registry, addr string) nodes.State {
	t.Helper()
	for _, n := range reg.Snapshot() {
		if n.Address == addr {
			return n.State
		}
	}
	t.Fatalf("node %s not found", addr)
	return ""
}

func assertAllEqual(t *testing.T, w *model.Weights, want float32) {
	t.Helper()
	for name, tensor := range w.Tensors {
		for i, v := range tensor.Data {
			if math.Abs(float64(v-want)) > 1e-6 {
				t.Fatalf("%s[%d] = %v, want %v", name, i, v, want)
			}
		}
	}
}

func coveredIndices(calls []call, onlySuccessfulFrom ...string) []int32 {
	var out []int32
	for _, c := range calls {
		if len(onlySuccessfulFrom) > 0 && !slices.Contains(onlySuccessfulFrom, c.addr) {
			continue
		}
		out = append(out, c.indices...)
	}
	slices.Sort(out)
	return out
}

func TestNewStepRunnerInvalidConfig(t *testing.T) {
	reg := nodes.NewRegistry()
	workers := newFakeWorkers()
	sgd, _ := optimizer.NewSGD(0.1)
	log := zap.NewNop()

	tests := []struct {
		name      string
		reg       *nodes.Registry
		workers   GradientComputer
		opt       optimizer.Optimizer
		timeout   time.Duration
		maxRounds int
		log       *zap.Logger
	}{
		{"nil registry", nil, workers, sgd, time.Second, 3, log},
		{"nil workers", reg, nil, sgd, time.Second, 3, log},
		{"nil optimizer", reg, workers, nil, time.Second, 3, log},
		{"nil logger", reg, workers, sgd, time.Second, 3, nil},
		{"zero timeout", reg, workers, sgd, 0, 3, log},
		{"zero rounds", reg, workers, sgd, time.Second, 0, log},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r, err := NewStepRunner(tt.reg, tt.workers, tt.opt, tt.timeout, tt.maxRounds, tt.log)
			if !errors.Is(err, ErrInvalidStepConfig) {
				t.Fatalf("err = %v, want ErrInvalidStepConfig", err)
			}
			if r != nil {
				t.Fatal("runner must be nil on error")
			}
		})
	}
}

func TestStepWeightedAverage(t *testing.T) {
	r, reg, workers := newTestRunner(t, time.Second, 3, addrA, addrB)
	// 3 примера на 2 узла: первому 2, второму 1.
	workers.set(addrA, constGrads(1))
	workers.set(addrB, constGrads(4))
	w := testWeights()

	res, err := r.Step(context.Background(), testInput(10, 11, 12), w)
	if err != nil {
		t.Fatalf("Step: %v", err)
	}

	// Среднее с весом по примерам: (2*1 + 1*4) / 3 = 2. SGD(lr=1) от нулей даёт -2.
	assertAllEqual(t, w, -2)
	if math.Abs(float64(res.Loss-2)) > 1e-6 {
		t.Fatalf("loss = %v, want 2", res.Loss)
	}
	if res.SampleCount != 3 || res.Workers != 2 || res.Reassigned != 0 {
		t.Fatalf("result = %+v, want 3 samples, 2 workers, 0 reassigned", res)
	}
	if got := coveredIndices(workers.allCalls()); !slices.Equal(got, []int32{10, 11, 12}) {
		t.Fatalf("indices sent = %v, want each of [10 11 12] once", got)
	}
	for _, addr := range []string{addrA, addrB} {
		if s := nodeState(t, reg, addr); s != nodes.StateIdle {
			t.Fatalf("%s state = %s, want idle", addr, s)
		}
	}
}

func TestStepMarksNodeBusyDuringCall(t *testing.T) {
	r, reg, workers := newTestRunner(t, time.Second, 3, addrA)
	var stateDuringCall nodes.State
	workers.set(addrA, func(ctx context.Context, req *pb.ComputeGradientsRequest) (*pb.ComputeGradientsResponse, error) {
		// t.Fatal нельзя звать из чужой горутины, поэтому ищем без хелпера.
		for _, n := range reg.Snapshot() {
			if n.Address == addrA {
				stateDuringCall = n.State
			}
		}
		return constGrads(0)(ctx, req)
	})

	if _, err := r.Step(context.Background(), testInput(1, 2), testWeights()); err != nil {
		t.Fatalf("Step: %v", err)
	}
	if stateDuringCall != nodes.StateBusy {
		t.Fatalf("state during call = %s, want busy", stateDuringCall)
	}
	if s := nodeState(t, reg, addrA); s != nodes.StateIdle {
		t.Fatalf("state after call = %s, want idle", s)
	}
}

func TestStepRecordsSpeed(t *testing.T) {
	r, reg, workers := newTestRunner(t, time.Second, 3, addrA)
	workers.set(addrA, func(ctx context.Context, req *pb.ComputeGradientsRequest) (*pb.ComputeGradientsResponse, error) {
		time.Sleep(10 * time.Millisecond)
		return constGrads(0)(ctx, req)
	})

	if _, err := r.Step(context.Background(), testInput(1, 2, 3, 4), testWeights()); err != nil {
		t.Fatalf("Step: %v", err)
	}
	for _, n := range reg.Snapshot() {
		if n.SamplesPerSec <= 0 {
			t.Fatalf("SamplesPerSec = %v, want > 0", n.SamplesPerSec)
		}
	}
}

func TestStepReassignsFailedChunk(t *testing.T) {
	tests := []struct {
		name string
		fn   workerFunc
	}{
		{"unavailable error", failWith(status.Error(codes.Unavailable, "connection refused"))},
		{"timeout", hang()},
		{"wrong sample count", func(ctx context.Context, req *pb.ComputeGradientsRequest) (*pb.ComputeGradientsResponse, error) {
			resp, _ := constGrads(1)(ctx, req)
			resp.SampleCount++
			return resp, nil
		}},
		{"missing gradient", func(ctx context.Context, req *pb.ComputeGradientsRequest) (*pb.ComputeGradientsResponse, error) {
			resp, _ := constGrads(1)(ctx, req)
			resp.Gradients = resp.Gradients[:1]
			return resp, nil
		}},
		{"wrong shape", func(ctx context.Context, req *pb.ComputeGradientsRequest) (*pb.ComputeGradientsResponse, error) {
			resp, _ := constGrads(1)(ctx, req)
			resp.Gradients[0].Shape = []int32{6}
			return resp, nil
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r, reg, workers := newTestRunner(t, 50*time.Millisecond, 3, addrA, addrB)
			workers.set(addrA, tt.fn)
			workers.set(addrB, constGrads(3))
			w := testWeights()

			res, err := r.Step(context.Background(), testInput(1, 2, 3, 4), w)
			if err != nil {
				t.Fatalf("Step: %v", err)
			}
			// Всё посчитал B: средний градиент 3, веса -3.
			assertAllEqual(t, w, -3)
			if res.SampleCount != 4 || res.Workers != 1 || res.Reassigned != 2 {
				t.Fatalf("result = %+v, want 4 samples, 1 worker, 2 reassigned", res)
			}
			if s := nodeState(t, reg, addrA); s != nodes.StateUnavailable {
				t.Fatalf("failed node state = %s, want unavailable", s)
			}
			if got := coveredIndices(workers.allCalls(), addrB); !slices.Equal(got, []int32{1, 2, 3, 4}) {
				t.Fatalf("indices computed by B = %v, want [1 2 3 4]", got)
			}
		})
	}
}

func TestStepAllNodesFail(t *testing.T) {
	r, _, workers := newTestRunner(t, time.Second, 3, addrA, addrB)
	workers.set(addrA, failWith(status.Error(codes.Unavailable, "down")))
	workers.set(addrB, failWith(status.Error(codes.Unavailable, "down")))
	w := testWeights()

	_, err := r.Step(context.Background(), testInput(1, 2), w)

	// После первого раунда оба Unavailable, во втором раздавать некому.
	if !errors.Is(err, ErrNoAvailableWorkers) {
		t.Fatalf("err = %v, want ErrNoAvailableWorkers", err)
	}
	assertAllEqual(t, w, 0)
}

func TestStepMaxRoundsExceeded(t *testing.T) {
	r, _, workers := newTestRunner(t, time.Second, 1, addrA, addrB)
	workers.set(addrA, failWith(status.Error(codes.Unavailable, "down")))
	workers.set(addrB, constGrads(1))
	w := testWeights()

	_, err := r.Step(context.Background(), testInput(1, 2), w)

	if !errors.Is(err, ErrStepFailed) {
		t.Fatalf("err = %v, want ErrStepFailed", err)
	}
	// Половина батча посчитана, но шаг не применён: веса прежние.
	assertAllEqual(t, w, 0)
}

func TestStepRejectedRequest(t *testing.T) {
	r, reg, workers := newTestRunner(t, time.Second, 3, addrA, addrB)
	workers.set(addrA, failWith(status.Error(codes.InvalidArgument, "bad config")))
	workers.set(addrB, constGrads(1))
	w := testWeights()

	_, err := r.Step(context.Background(), testInput(1, 2), w)

	if !errors.Is(err, ErrRejected) {
		t.Fatalf("err = %v, want ErrRejected", err)
	}
	if status.Code(err) != codes.InvalidArgument {
		t.Fatalf("gRPC code lost in %v", err)
	}
	// Узел ответил, значит жив: он не должен выпасть из работы.
	if s := nodeState(t, reg, addrA); s != nodes.StateIdle {
		t.Fatalf("rejecting node state = %s, want idle", s)
	}
	assertAllEqual(t, w, 0)
}

func TestStepCanceledDuringCall(t *testing.T) {
	r, reg, workers := newTestRunner(t, 5*time.Second, 3, addrA)
	ctx, cancel := context.WithCancel(context.Background())
	workers.set(addrA, func(callCtx context.Context, _ *pb.ComputeGradientsRequest) (*pb.ComputeGradientsResponse, error) {
		cancel()
		<-callCtx.Done()
		return nil, status.FromContextError(callCtx.Err()).Err()
	})
	w := testWeights()

	_, err := r.Step(ctx, testInput(1, 2), w)

	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	// Отмену сделали мы, узел не виноват.
	if s := nodeState(t, reg, addrA); s != nodes.StateIdle {
		t.Fatalf("state = %s, want idle", s)
	}
	assertAllEqual(t, w, 0)
}

func TestStepCanceledBeforeStart(t *testing.T) {
	r, _, workers := newTestRunner(t, time.Second, 3, addrA)
	workers.set(addrA, constGrads(1))
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	_, err := r.Step(ctx, testInput(1), testWeights())

	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	if n := len(workers.allCalls()); n != 0 {
		t.Fatalf("calls = %d, want 0", n)
	}
}

func TestStepInvalidInput(t *testing.T) {
	r, _, _ := newTestRunner(t, time.Second, 3, addrA)

	if _, err := r.Step(context.Background(), testInput(), testWeights()); !errors.Is(err, ErrEmptyBatch) {
		t.Fatalf("empty batch: err = %v, want ErrEmptyBatch", err)
	}
	if _, err := r.Step(context.Background(), testInput(1), nil); err == nil {
		t.Fatal("nil weights: want error")
	}
}

func TestStepNoNodes(t *testing.T) {
	r, _, _ := newTestRunner(t, time.Second, 3)

	_, err := r.Step(context.Background(), testInput(1, 2), testWeights())

	if !errors.Is(err, ErrNoAvailableWorkers) {
		t.Fatalf("err = %v, want ErrNoAvailableWorkers", err)
	}
}

// TestStepWithRealWorkers проходит весь путь по-настоящему:
// пул -> gRPC -> два fake-воркера -> ответы -> оптимизатор.
func TestStepWithRealWorkers(t *testing.T) {
	reg := nodes.NewRegistry()
	for range 2 {
		reg.Register(startFakeWorker(t))
	}
	pool, err := workerclient.NewPool(time.Second)
	if err != nil {
		t.Fatalf("NewPool: %v", err)
	}
	t.Cleanup(func() { _ = pool.Close() })
	sgd, _ := optimizer.NewSGD(0.1)
	r, err := NewStepRunner(reg, pool, sgd, 2*time.Second, 3, zap.NewNop())
	if err != nil {
		t.Fatalf("NewStepRunner: %v", err)
	}

	config := &pb.NetworkConfig{LayerSizes: []int32{4, 3, 2}}
	w, err := model.Initialize(config, model.He, 1)
	if err != nil {
		t.Fatalf("Initialize: %v", err)
	}
	before := w.Tensors["W1"].Clone()

	in := StepInput{ExperimentID: "exp", Step: 3, Config: config, Indices: []int32{0, 1, 2, 3, 4}}
	res, err := r.Step(context.Background(), in, &w)
	if err != nil {
		t.Fatalf("Step: %v", err)
	}

	// Fake worker отдаёт нулевые градиенты и loss = 1/(step+1).
	if res.SampleCount != 5 || res.Workers != 2 {
		t.Fatalf("result = %+v, want 5 samples on 2 workers", res)
	}
	if math.Abs(float64(res.Loss-0.25)) > 1e-6 {
		t.Fatalf("loss = %v, want 0.25", res.Loss)
	}
	if !slices.Equal(before.Data, w.Tensors["W1"].Data) {
		t.Fatal("zero gradients must not change weights")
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

func TestStepCanceledAfterAllAnswers(t *testing.T) {
	r, _, workers := newTestRunner(t, time.Second, 3, addrA)
	ctx, cancel := context.WithCancel(context.Background())
	// Узел успел ответить, но эксперимент остановили до применения шага.
	workers.set(addrA, func(callCtx context.Context, req *pb.ComputeGradientsRequest) (*pb.ComputeGradientsResponse, error) {
		resp, err := constGrads(1)(callCtx, req)
		cancel()
		return resp, err
	})
	w := testWeights()

	_, err := r.Step(ctx, testInput(1, 2), w)

	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	assertAllEqual(t, w, 0)
}

func TestStepUsesOnlyRequestedWorkers(t *testing.T) {
	r, _, workers := newTestRunner(t, time.Second, 3, addrA, addrB, "c:1")
	for _, addr := range []string{addrA, addrB, "c:1"} {
		workers.set(addr, constGrads(1))
	}
	in := testInput(1, 2, 3, 4, 5, 6)
	in.Workers = 2

	res, err := r.Step(context.Background(), in, testWeights())
	if err != nil {
		t.Fatalf("Step: %v", err)
	}
	if res.Workers != 2 {
		t.Fatalf("workers used = %d, want 2", res.Workers)
	}
	for _, c := range workers.allCalls() {
		if c.addr == "c:1" {
			t.Fatal("third node was used although Workers = 2")
		}
	}
}
