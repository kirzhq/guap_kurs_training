package experiment

import (
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/kirzhq/guap_kurs_training/internal/model"
	"github.com/kirzhq/guap_kurs_training/internal/trainer"
	"github.com/kirzhq/guap_kurs_training/pb"
)

// Размеры MNIST: картинка 28x28 на входе, 10 цифр на выходе.
const (
	MNISTInputs  = 784
	MNISTClasses = 10
)

// Ошибки менеджера. HTTP-слой переводит их в коды ответа.
var (
	ErrInvalidParams = errors.New("invalid params")       // 400
	ErrNotFound      = errors.New("experiment not found") // 404
	ErrConflict      = errors.New("conflict")             // 409: действие недопустимо в текущем статусе
	ErrNoNodes       = errors.New("not enough nodes")     // 503
)

// Status — состояние эксперимента:
// created → running ⇄ paused → stopped / finished / failed.
type Status string

const (
	StatusCreated  Status = "created"
	StatusRunning  Status = "running"
	StatusPaused   Status = "paused"
	StatusStopped  Status = "stopped"  // остановлен пользователем, веса сохранены
	StatusFinished Status = "finished" // пройдены все эпохи
	StatusFailed   Status = "failed"   // обучение прервалось с ошибкой
)

// Params — параметры эксперимента, как их присылает панель управления.
type Params struct {
	Name         string  `json:"name"`
	LayerSizes   []int32 `json:"layer_sizes"`
	Activation   string  `json:"activation"`
	Optimizer    string  `json:"optimizer"`
	LearningRate float32 `json:"learning_rate"`
	BatchSize    int     `json:"batch_size"`
	Epochs       int     `json:"epochs"`
	Workers      int     `json:"workers"`
}

var activations = map[string]pb.Activation{
	"relu":    pb.Activation_ACTIVATION_RELU,
	"sigmoid": pb.Activation_ACTIVATION_SIGMOID,
	"tanh":    pb.Activation_ACTIVATION_TANH,
}

// Validate проверяет то, что относится к MNIST и к API.
// Остальное  проверит trainer.Config.Validate.
func (p Params) Validate() error {
	switch {
	case strings.TrimSpace(p.Name) == "":
		return fmt.Errorf("%w: name must not be empty", ErrInvalidParams)
	case len(p.LayerSizes) < 2:
		return fmt.Errorf("%w: layer_sizes must have at least 2 layers", ErrInvalidParams)
	case p.LayerSizes[0] != MNISTInputs:
		return fmt.Errorf("%w: first layer must be %d (28x28 pixels), got %d", ErrInvalidParams, MNISTInputs, p.LayerSizes[0])
	case p.LayerSizes[len(p.LayerSizes)-1] != MNISTClasses:
		return fmt.Errorf("%w: last layer must be %d (digits), got %d", ErrInvalidParams, MNISTClasses, p.LayerSizes[len(p.LayerSizes)-1])
	case p.Workers <= 0:
		return fmt.Errorf("%w: workers must be positive, got %d", ErrInvalidParams, p.Workers)
	}
	for _, size := range p.LayerSizes {
		if size <= 0 {
			return fmt.Errorf("%w: layer sizes must be positive, got %v", ErrInvalidParams, p.LayerSizes)
		}
	}
	if _, ok := activations[p.Activation]; !ok {
		return fmt.Errorf("%w: activation must be relu, sigmoid or tanh, got %q", ErrInvalidParams, p.Activation)
	}
	return nil
}

// trainerConfig переводит параметры в конфиг тренера.
// Для ReLU веса инициализируются по He, для sigmoid и tanh — по Xavier.
// Seed = id эксперимента: прогон воспроизводим, а разные эксперименты стартуют по-разному.
func (p Params) trainerConfig(id int64, trainSize int) trainer.Config {
	init := model.Xavier
	if p.Activation == "relu" {
		init = model.He
	}
	return trainer.Config{
		ExperimentID: fmt.Sprint(id),
		Network: &pb.NetworkConfig{
			LayerSizes: append([]int32(nil), p.LayerSizes...),
			Activation: activations[p.Activation],
		},
		Optimizer: trainer.OptimizerConfig{
			Kind:         trainer.OptimizerKind(p.Optimizer),
			LearningRate: p.LearningRate,
		},
		Init:      init,
		Seed:      id,
		TrainSize: trainSize,
		BatchSize: p.BatchSize,
		Epochs:    p.Epochs,
		Workers:   p.Workers,
	}
}

// Experiment — эксперимент, как его видит панель управления.
type Experiment struct {
	ID int64 `json:"id"`
	Params
	Status       Status     `json:"status"`
	CurrentEpoch int        `json:"current_epoch"`
	CurrentStep  int        `json:"current_step"`
	Error        string     `json:"error,omitempty"` // причина, если status = failed
	CreatedAt    time.Time  `json:"created_at"`
	StartedAt    *time.Time `json:"started_at"`
	FinishedAt   *time.Time `json:"finished_at"`
}

// MetricPoint — одна точка истории метрик.
// TestLoss и TestAccuracy заполнены только у последнего шага эпохи.
type MetricPoint struct {
	Epoch         int       `json:"epoch"`
	Step          int       `json:"step"`
	Loss          float32   `json:"loss"`
	SamplesPerSec float64   `json:"samples_per_sec"`
	TestLoss      *float32  `json:"test_loss"`
	TestAccuracy  *float32  `json:"test_accuracy"`
	Time          time.Time `json:"time"`
}
