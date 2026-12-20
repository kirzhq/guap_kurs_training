package trainer

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
	"time"

	"go.uber.org/zap"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	"github.com/kirzhq/guap_kurs_training/internal/model"
	"github.com/kirzhq/guap_kurs_training/internal/nodes"
	"github.com/kirzhq/guap_kurs_training/internal/optimizer"
	"github.com/kirzhq/guap_kurs_training/pb"
)

// GradientComputer — то, через что тренер просит узел посчитать градиенты.
type GradientComputer interface {
	ComputeGradients(ctx context.Context, addr string, req *pb.ComputeGradientsRequest) (*pb.ComputeGradientsResponse, error)
}

var (
	// ErrInvalidStepConfig возвращается из NewStepRunner при неверных аргументах.
	ErrInvalidStepConfig = errors.New("invalid step runner config")
	// ErrEmptyBatch — шаг вызван без примеров.
	ErrEmptyBatch = errors.New("batch must not be empty")
	// ErrStepFailed — часть батча так и не посчиталась за maxRounds раундов.
	ErrStepFailed = errors.New("step failed")
	// ErrRejected — узел отклонил запрос как неверный (InvalidArgument).
	// Повторять на другом узле бессмысленно: ошибка в самом запросе.
	ErrRejected = errors.New("worker rejected request")
)

// StepRunner выполняет один шаг обучения:
// делит батч между свободными узлами, параллельно собирает градиенты,
// усредняет их с весом по числу примеров и обновляет веса оптимизатором.
//
// Узел, который не ответил за callTimeout или вернул ошибку, помечается Unavailable
// (health-чекер вернёт его, когда он снова ответит на пинг),
// а его часть батча в следующем раунде делится между оставшимися узлами.
//
// Один StepRunner — на один эксперимент: оптимизатор хранит своё состояние (Momentum, Adam),
// а узлы на время шага помечаются Busy. Вызывать Step из нескольких горутин одновременно нельзя.
type StepRunner struct {
	reg         *nodes.Registry
	workers     GradientComputer
	opt         optimizer.Optimizer
	callTimeout time.Duration
	maxRounds   int
	log         *zap.Logger
}

// NewStepRunner создаёт StepRunner.
// callTimeout — сколько ждать ответа одного узла;
// maxRounds — сколько раз раздавать батч, считая первый раз (1 = без переотдачи).
func NewStepRunner(reg *nodes.Registry, workers GradientComputer, opt optimizer.Optimizer, callTimeout time.Duration, maxRounds int, log *zap.Logger) (*StepRunner, error) {
	switch {
	case reg == nil:
		return nil, fmt.Errorf("registry is nil: %w", ErrInvalidStepConfig)
	case workers == nil:
		return nil, fmt.Errorf("workers is nil: %w", ErrInvalidStepConfig)
	case opt == nil:
		return nil, fmt.Errorf("optimizer is nil: %w", ErrInvalidStepConfig)
	case log == nil:
		return nil, fmt.Errorf("logger is nil: %w", ErrInvalidStepConfig)
	case callTimeout <= 0:
		return nil, fmt.Errorf("call timeout must be positive, got %s: %w", callTimeout, ErrInvalidStepConfig)
	case maxRounds < 1:
		return nil, fmt.Errorf("max rounds must be at least 1, got %d: %w", maxRounds, ErrInvalidStepConfig)
	}
	return &StepRunner{
		reg:         reg,
		workers:     workers,
		opt:         opt,
		callTimeout: callTimeout,
		maxRounds:   maxRounds,
		log:         log,
	}, nil
}

// StepInput — что нужно для одного шага.
type StepInput struct {
	ExperimentID string
	Step         int32
	Config       *pb.NetworkConfig
	Indices      []int32
	Workers      int // сколько узлов использовать; 0 — все свободные
}

// StepResult — итог шага.
type StepResult struct {
	Loss        float32
	SampleCount int
	Workers     int           // сколько разных узлов участвовало
	Reassigned  int           // сколько примеров пришлось переотдать другим узлам
	Duration    time.Duration // время шага целиком
}

// chunkResult — ответ одного узла на одну часть батча.
type chunkResult struct {
	grads   []model.Tensor
	loss    float32
	samples int
	err     error
}

// Step выполняет один шаг и обновляет weights на месте.
// Если шаг не удался (нет узлов, ctx отменён, узлы не ответили), weights не меняются.
func (r *StepRunner) Step(ctx context.Context, in StepInput, weights *model.Weights) (StepResult, error) {
	started := time.Now()
	if len(in.Indices) == 0 {
		return StepResult{}, ErrEmptyBatch
	}
	if weights == nil || len(weights.Tensors) == 0 {
		return StepResult{}, errors.New("weights must not be empty")
	}

	weightsPB := model.WeightsToProto(weights)
	acc := newGradAccumulator(weights)
	used := make(map[string]struct{})
	reassigned := 0

	pending := in.Indices
	for round := 1; len(pending) > 0; round++ {
		if round > r.maxRounds {
			return StepResult{}, fmt.Errorf("%w: %d of %d samples not computed after %d rounds",
				ErrStepFailed, len(pending), len(in.Indices), r.maxRounds)
		}
		if err := ctx.Err(); err != nil {
			return StepResult{}, err
		}

		chunks, err := SplitBatch(pending, limitWorkers(r.reg.Available(), in.Workers))
		if err != nil {
			return StepResult{}, fmt.Errorf("round %d: %w", round, err)
		}
		results := r.dispatch(ctx, in, weightsPB, weights, chunks)

		pending = nil
		for i, res := range results {
			if errors.Is(res.err, ErrRejected) {
				return StepResult{}, res.err
			}
			if res.err != nil {
				pending = append(pending, chunks[i].Indices...)
				continue
			}
			acc.add(res)
			used[chunks[i].Address] = struct{}{}
		}
		reassigned += len(pending)
	}

	// Отмена могла прийти, когда все ответы уже собраны: тогда шаг всё равно не применяем.
	if err := ctx.Err(); err != nil {
		return StepResult{}, err
	}

	grads, loss := acc.mean()
	if err := r.opt.Step(weights, grads); err != nil {
		return StepResult{}, fmt.Errorf("optimizer step: %w", err)
	}

	return StepResult{
		Loss:        loss,
		SampleCount: acc.total,
		Workers:     len(used),
		Reassigned:  reassigned,
		Duration:    time.Since(started),
	}, nil
}

// limitWorkers оставляет не больше n первых узлов (они уже отсортированы по порядку регистрации).
// n <= 0 — без ограничения.
func limitWorkers(available []nodes.Node, n int) []nodes.Node {
	if n > 0 && len(available) > n {
		return available[:n]
	}
	return available
}

// dispatch параллельно отправляет каждую часть своему узлу и ждёт всех.
// Каждая горутина пишет только в свою ячейку results
func (r *StepRunner) dispatch(ctx context.Context, in StepInput, weightsPB []*pb.Tensor, weights *model.Weights, chunks []BatchChunk) []chunkResult {
	results := make([]chunkResult, len(chunks))
	var wg sync.WaitGroup
	for i, chunk := range chunks {
		wg.Go(func() {
			results[i] = r.runChunk(ctx, in, weightsPB, weights, chunk)
		})
	}
	wg.Wait()
	return results
}

// runChunk считает одну часть батча на одном узле.
// На время вызова узел Busy; после — Idle при успехе, Unavailable при сбое узла.
func (r *StepRunner) runChunk(ctx context.Context, in StepInput, weightsPB []*pb.Tensor, weights *model.Weights, chunk BatchChunk) chunkResult {
	if err := r.reg.SetState(chunk.Address, nodes.StateBusy); err != nil {
		return chunkResult{err: err}
	}

	callCtx, cancel := context.WithTimeout(ctx, r.callTimeout)
	defer cancel()

	callStarted := time.Now()
	resp, err := r.workers.ComputeGradients(callCtx, chunk.Address, &pb.ComputeGradientsRequest{
		ExperimentId:  in.ExperimentID,
		Step:          in.Step,
		NetworkConfig: in.Config,
		Weights:       weightsPB,
		SampleIndices: chunk.Indices,
	})
	elapsed := time.Since(callStarted)

	var grads []model.Tensor
	if err == nil {
		grads, err = parseResponse(resp, weights, len(chunk.Indices))
	}
	if err != nil {
		return r.chunkFailed(ctx, chunk, err)
	}

	// Ошибки SetState и SetSpeed здесь возможны только если узел пропал из реестра,
	// а удаления узлов нет. Градиенты уже получены, поэтому шаг не ломаем.
	_ = r.reg.SetState(chunk.Address, nodes.StateIdle)
	if seconds := elapsed.Seconds(); seconds > 0 {
		_ = r.reg.SetSpeed(chunk.Address, float64(len(chunk.Indices))/seconds)
	}
	return chunkResult{grads: grads, loss: resp.GetLoss(), samples: len(chunk.Indices)}
}

// chunkFailed решает, что делать с узлом после неудачного вызова, и возвращает ошибку части.
func (r *StepRunner) chunkFailed(ctx context.Context, chunk BatchChunk, err error) chunkResult {
	// Шаг отменили сверху (остановка эксперимента) — узел не виноват.
	if ctx.Err() != nil {
		_ = r.reg.SetState(chunk.Address, nodes.StateIdle)
		return chunkResult{err: ctx.Err()}
	}
	// Узел жив и ответил, что запрос неверный — виноват запрос, а не узел.
	if status.Code(err) == codes.InvalidArgument {
		_ = r.reg.SetState(chunk.Address, nodes.StateIdle)
		r.log.Error("worker rejected compute gradients request",
			zap.String("address", chunk.Address),
			zap.Error(err))
		return chunkResult{err: fmt.Errorf("%w: %s: %w", ErrRejected, chunk.Address, err)}
	}
	// Таймаут, обрыв связи или кривой ответ: убираем узел из работы до следующего удачного пинга.
	_ = r.reg.SetState(chunk.Address, nodes.StateUnavailable)
	r.log.Warn("compute gradients failed, chunk will be reassigned",
		zap.String("address", chunk.Address),
		zap.Int("samples", len(chunk.Indices)),
		zap.Error(err))
	return chunkResult{err: err}
}

// parseResponse переводит ответ узла в тензоры и проверяет,
// что градиенты совпадают с весами по именам и формам, а примеров посчитано столько, сколько отправили.
func parseResponse(resp *pb.ComputeGradientsResponse, weights *model.Weights, wantSamples int) ([]model.Tensor, error) {
	if resp == nil {
		return nil, errors.New("empty response")
	}
	if int(resp.GetSampleCount()) != wantSamples {
		return nil, fmt.Errorf("sample count %d, sent %d", resp.GetSampleCount(), wantSamples)
	}
	grads, err := model.TensorsFromProto(resp.GetGradients())
	if err != nil {
		return nil, fmt.Errorf("bad gradients: %w", err)
	}
	if err := optimizer.ValidateStepInput(weights, grads); err != nil {
		return nil, fmt.Errorf("gradients do not match weights: %w", err)
	}
	return grads, nil
}

// gradAccumulator копит взвешенную сумму градиентов и loss.
// Узел возвращает средний градиент по своим примерам, поэтому вклад узла
// умножается на число его примеров, а в конце всё делится на общее число:
// так получается среднее по всему батчу, как если бы его считал один узел.
type gradAccumulator struct {
	shapes  map[string][]int
	sums    map[string][]float64
	lossSum float64
	total   int
}

func newGradAccumulator(weights *model.Weights) *gradAccumulator {
	acc := &gradAccumulator{
		shapes: make(map[string][]int, len(weights.Tensors)),
		sums:   make(map[string][]float64, len(weights.Tensors)),
	}
	for name, w := range weights.Tensors {
		acc.shapes[name] = slices.Clone(w.Shape)
		acc.sums[name] = make([]float64, len(w.Data))
	}
	return acc
}

// add добавляет ответ одного узла. Формы уже проверены в parseResponse.
func (a *gradAccumulator) add(res chunkResult) {
	weight := float64(res.samples)
	for _, g := range res.grads {
		sum := a.sums[g.Name]
		for i, v := range g.Data {
			sum[i] += float64(v) * weight
		}
	}
	a.lossSum += float64(res.loss) * weight
	a.total += res.samples
}

// mean возвращает средние градиенты (в порядке имён) и средний loss.
func (a *gradAccumulator) mean() ([]model.Tensor, float32) {
	names := make([]string, 0, len(a.sums))
	for name := range a.sums {
		names = append(names, name)
	}
	slices.Sort(names)

	total := float64(a.total)
	grads := make([]model.Tensor, 0, len(names))
	for _, name := range names {
		sum := a.sums[name]
		data := make([]float32, len(sum))
		for i, v := range sum {
			data[i] = float32(v / total)
		}
		grads = append(grads, model.Tensor{Name: name, Shape: slices.Clone(a.shapes[name]), Data: data})
	}
	return grads, float32(a.lossSum / total)
}
