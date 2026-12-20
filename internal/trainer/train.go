package trainer

import (
	"context"
	"errors"
	"fmt"
	"math/rand/v2"
	"time"

	"go.uber.org/zap"

	"github.com/kirzhq/guap_kurs_training/internal/model"
	"github.com/kirzhq/guap_kurs_training/internal/nodes"
	"github.com/kirzhq/guap_kurs_training/pb"
)

// MNISTTrainSize — число примеров в обучающей выборке MNIST.
const MNISTTrainSize = 60000

// Workers — всё, что тренер просит у узлов: градиенты и оценку на тестовой выборке.
// В координаторе это *workerclient.Pool.
type Workers interface {
	GradientComputer
	Evaluate(ctx context.Context, addr string, req *pb.EvaluateRequest) (*pb.EvaluateResponse, error)
}

// Config — параметры одного эксперимента.
type Config struct {
	ExperimentID string
	Network      *pb.NetworkConfig
	Optimizer    OptimizerConfig
	Init         model.InitMethod
	Seed         int64 // от него зависят начальные веса и порядок примеров: один seed — один и тот же прогон
	TrainSize    int   // сколько примеров в обучающей выборке (у MNIST 60000)
	BatchSize    int
	Epochs       int
	Workers      int // сколько узлов использовать в шаге; 0 — все свободные
}

// ErrInvalidConfig возвращается, если параметры эксперимента неверны.
var ErrInvalidConfig = errors.New("invalid experiment config")

// Validate проверяет параметры эксперимента.
func (c Config) Validate() error {
	if err := model.ValidateConfig(c.Network); err != nil {
		return fmt.Errorf("network: %w: %w", err, ErrInvalidConfig)
	}
	if _, err := NewOptimizer(c.Optimizer); err != nil {
		return fmt.Errorf("optimizer: %w: %w", err, ErrInvalidConfig)
	}
	switch {
	case c.ExperimentID == "":
		return fmt.Errorf("experiment id is empty: %w", ErrInvalidConfig)
	case c.Init != model.He && c.Init != model.Xavier:
		return fmt.Errorf("init method %q, want He or Xavier: %w", c.Init, ErrInvalidConfig)
	case c.TrainSize <= 0:
		return fmt.Errorf("train size must be positive, got %d: %w", c.TrainSize, ErrInvalidConfig)
	case c.BatchSize <= 0:
		return fmt.Errorf("batch size must be positive, got %d: %w", c.BatchSize, ErrInvalidConfig)
	case c.BatchSize > c.TrainSize:
		return fmt.Errorf("batch size %d is larger than train size %d: %w", c.BatchSize, c.TrainSize, ErrInvalidConfig)
	case c.Epochs <= 0:
		return fmt.Errorf("epochs must be positive, got %d: %w", c.Epochs, ErrInvalidConfig)
	case c.Workers < 0:
		return fmt.Errorf("workers must not be negative, got %d: %w", c.Workers, ErrInvalidConfig)
	}
	return nil
}

// StepsPerEpoch — сколько шагов в одной эпохе (последний батч может быть меньше).
func (c Config) StepsPerEpoch() int {
	return (c.TrainSize + c.BatchSize - 1) / c.BatchSize
}

// StepMetric — метрика одного шага, уходит в панель управления.
type StepMetric struct {
	Epoch      int           `json:"epoch"`
	Step       int           `json:"step"` // сквозной номер шага с начала обучения
	Loss       float32       `json:"loss"`
	Samples    int           `json:"samples"`
	Workers    int           `json:"workers"`
	Reassigned int           `json:"reassigned"`
	Duration   time.Duration `json:"duration_ns"`
}

// EvalMetric — оценка на тестовой выборке после эпохи.
type EvalMetric struct {
	Epoch    int     `json:"epoch"`
	Loss     float32 `json:"loss"`
	Accuracy float32 `json:"accuracy"`
	Samples  int     `json:"samples"`
}

// Hooks — куда тренер сообщает о ходе обучения. Любое поле может быть nil.
// Вызываются из горутины обучения, поэтому должны быстро возвращаться.
type Hooks struct {
	OnStep    func(StepMetric)
	OnEval    func(EvalMetric)
	OnWeights func(*model.Weights) // копия весов после каждой эпохи; её можно хранить и читать
	Pause     *Gate                // если не nil, перед каждым шагом Run ждёт, пока пауза не снята
}

// Settings — как тренер работает с узлами.
type Settings struct {
	CallTimeout time.Duration // сколько ждать ComputeGradients от одного узла
	EvalTimeout time.Duration // сколько ждать Evaluate
	MaxRounds   int           // сколько раз раздавать батч в одном шаге
	RetryDelay  time.Duration // пауза перед повтором шага, если узлов нет или все упали
}

// DefaultSettings — значения, с которыми работает координатор, если не задано другое.
func DefaultSettings() Settings {
	return Settings{
		CallTimeout: 10 * time.Second,
		EvalTimeout: 60 * time.Second,
		MaxRounds:   3,
		RetryDelay:  time.Second,
	}
}

// Trainer проводит эксперимент целиком: эпохи, шаги, оценку после эпох.
type Trainer struct {
	reg      *nodes.Registry
	workers  Workers
	settings Settings
	log      *zap.Logger
}

// NewTrainer создаёт Trainer. Один Trainer может провести много экспериментов,
// но по одному за раз: узлы на время шага помечаются Busy.
func NewTrainer(reg *nodes.Registry, workers Workers, settings Settings, log *zap.Logger) (*Trainer, error) {
	switch {
	case reg == nil:
		return nil, fmt.Errorf("registry is nil: %w", ErrInvalidStepConfig)
	case workers == nil:
		return nil, fmt.Errorf("workers is nil: %w", ErrInvalidStepConfig)
	case log == nil:
		return nil, fmt.Errorf("logger is nil: %w", ErrInvalidStepConfig)
	case settings.EvalTimeout <= 0:
		return nil, fmt.Errorf("eval timeout must be positive: %w", ErrInvalidStepConfig)
	case settings.RetryDelay <= 0:
		return nil, fmt.Errorf("retry delay must be positive: %w", ErrInvalidStepConfig)
	}
	// CallTimeout и MaxRounds проверит NewStepRunner в Run.
	return &Trainer{reg: reg, workers: workers, settings: settings, log: log}, nil
}

// Run обучает сеть по cfg и возвращает итоговые веса.
//
// Если узлов нет или шаг не удался из-за узлов, Run ждёт RetryDelay и повторяет тот же батч:
// обучение встаёт на паузу, пока не появится живой узел, и продолжается с того же места.
// Если ctx отменён, Run возвращает веса на момент остановки и ctx.Err().
// Если узел отклонил запрос (ErrRejected), Run возвращает ошибку: повтор не поможет.
func (t *Trainer) Run(ctx context.Context, cfg Config, hooks Hooks) (*model.Weights, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	opt, err := NewOptimizer(cfg.Optimizer)
	if err != nil {
		return nil, err
	}
	runner, err := NewStepRunner(t.reg, t.workers, opt, t.settings.CallTimeout, t.settings.MaxRounds, t.log)
	if err != nil {
		return nil, err
	}
	initial, err := model.Initialize(cfg.Network, cfg.Init, cfg.Seed)
	if err != nil {
		return nil, fmt.Errorf("initialize weights: %w", err)
	}
	weights := &initial
	rng := rand.New(rand.NewPCG(uint64(cfg.Seed), 0))

	log := t.log.With(zap.String("experiment", cfg.ExperimentID))
	log.Info("training started",
		zap.Int("epochs", cfg.Epochs),
		zap.Int("batch_size", cfg.BatchSize),
		zap.Int("steps_per_epoch", cfg.StepsPerEpoch()),
		zap.String("optimizer", string(cfg.Optimizer.Kind)))

	step := 0
	for epoch := 1; epoch <= cfg.Epochs; epoch++ {
		order := shuffledIndices(rng, cfg.TrainSize)
		for start := 0; start < len(order); start += cfg.BatchSize {
			end := min(start+cfg.BatchSize, len(order))
			if hooks.Pause != nil {
				if err := hooks.Pause.Wait(ctx); err != nil {
					return weights, err
				}
			}
			in := StepInput{
				ExperimentID: cfg.ExperimentID,
				Step:         int32(step),
				Config:       cfg.Network,
				Indices:      order[start:end],
				Workers:      cfg.Workers,
			}
			res, err := t.stepWithRetry(ctx, runner, in, weights, log)
			if err != nil {
				return weights, err
			}
			if hooks.OnStep != nil {
				hooks.OnStep(StepMetric{
					Epoch:      epoch,
					Step:       step,
					Loss:       res.Loss,
					Samples:    res.SampleCount,
					Workers:    res.Workers,
					Reassigned: res.Reassigned,
					Duration:   res.Duration,
				})
			}
			step++
		}

		if hooks.OnWeights != nil {
			hooks.OnWeights(weights.Clone())
		}
		eval, err := t.evaluate(ctx, cfg.Network, weights)
		if err != nil {
			if ctx.Err() != nil {
				return weights, ctx.Err()
			}
			// Без оценки обучение продолжается: это метрика, а не часть обучения.
			log.Warn("evaluation skipped", zap.Int("epoch", epoch), zap.Error(err))
			continue
		}
		eval.Epoch = epoch
		log.Info("epoch finished",
			zap.Int("epoch", epoch),
			zap.Float32("test_loss", eval.Loss),
			zap.Float32("test_accuracy", eval.Accuracy))
		if hooks.OnEval != nil {
			hooks.OnEval(eval)
		}
	}
	log.Info("training finished", zap.Int("steps", step))
	return weights, nil
}

// stepWithRetry повторяет шаг, пока он не пройдёт, ctx не отменят или узел не отклонит запрос.
func (t *Trainer) stepWithRetry(ctx context.Context, runner *StepRunner, in StepInput, weights *model.Weights, log *zap.Logger) (StepResult, error) {
	waiting := false
	for {
		res, err := runner.Step(ctx, in, weights)
		if err == nil {
			if waiting {
				log.Info("training resumed", zap.Int32("step", in.Step))
			}
			return res, nil
		}
		if ctx.Err() != nil {
			return StepResult{}, ctx.Err()
		}
		if !errors.Is(err, ErrNoAvailableWorkers) && !errors.Is(err, ErrStepFailed) {
			return StepResult{}, fmt.Errorf("step %d: %w", in.Step, err)
		}
		// Пишем один раз на всю паузу, а не на каждую попытку.
		if !waiting {
			log.Warn("training paused: no workers to compute step, waiting",
				zap.Int32("step", in.Step), zap.Error(err))
			waiting = true
		}
		select {
		case <-ctx.Done():
			return StepResult{}, ctx.Err()
		case <-time.After(t.settings.RetryDelay):
		}
	}
}

// evaluate просит один из свободных узлов оценить веса на тестовой выборке.
// Пробует узлы по очереди, пока кто-нибудь не ответит.
func (t *Trainer) evaluate(ctx context.Context, network *pb.NetworkConfig, weights *model.Weights) (EvalMetric, error) {
	available := t.reg.Available()
	if len(available) == 0 {
		return EvalMetric{}, ErrNoAvailableWorkers
	}
	req := &pb.EvaluateRequest{NetworkConfig: network, Weights: model.WeightsToProto(weights)}
	var errs []error
	for _, node := range available {
		callCtx, cancel := context.WithTimeout(ctx, t.settings.EvalTimeout)
		resp, err := t.workers.Evaluate(callCtx, node.Address, req)
		cancel()
		if err == nil {
			return EvalMetric{Loss: resp.GetLoss(), Accuracy: resp.GetAccuracy(), Samples: int(resp.GetSampleCount())}, nil
		}
		if ctx.Err() != nil {
			return EvalMetric{}, ctx.Err()
		}
		errs = append(errs, err)
	}
	return EvalMetric{}, errors.Join(errs...)
}

// shuffledIndices возвращает номера 0..n-1 в случайном порядке.
func shuffledIndices(rng *rand.Rand, n int) []int32 {
	out := make([]int32, n)
	for i, v := range rng.Perm(n) {
		out[i] = int32(v)
	}
	return out
}
