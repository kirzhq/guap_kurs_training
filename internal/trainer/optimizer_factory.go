package trainer

import (
	"fmt"

	"github.com/kirzhq/guap_kurs_training/internal/optimizer"
)

// OptimizerKind — какой оптимизатор использовать в эксперименте.
type OptimizerKind string

const (
	OptimizerSGD      OptimizerKind = "sgd"
	OptimizerMomentum OptimizerKind = "momentum"
	OptimizerAdam     OptimizerKind = "adam"
)

// Значения по умолчанию, если поле в OptimizerConfig не задано (равно нулю).
const (
	DefaultMomentum = 0.9
	DefaultBeta1    = 0.9
	DefaultBeta2    = 0.999
	DefaultEpsilon  = 1e-8
)

// OptimizerConfig — параметры оптимизатора. Поля, которые не нужны выбранному Kind, игнорируются.
type OptimizerConfig struct {
	Kind         OptimizerKind `json:"kind"`
	LearningRate float32       `json:"learning_rate"`
	Momentum     float32       `json:"momentum,omitempty"`
	Beta1        float32       `json:"beta1,omitempty"`
	Beta2        float32       `json:"beta2,omitempty"`
	Epsilon      float32       `json:"epsilon,omitempty"`
}

// NewOptimizer создаёт новый оптимизатор по конфигу.
// Каждый вызов даёт оптимизатор с чистым состоянием: на каждый эксперимент — свой.
func NewOptimizer(cfg OptimizerConfig) (optimizer.Optimizer, error) {
	switch cfg.Kind {
	case OptimizerSGD:
		return optimizer.NewSGD(cfg.LearningRate)
	case OptimizerMomentum:
		return optimizer.NewMomentum(cfg.LearningRate, orDefault(cfg.Momentum, DefaultMomentum))
	case OptimizerAdam:
		return optimizer.NewAdam(cfg.LearningRate,
			orDefault(cfg.Beta1, DefaultBeta1),
			orDefault(cfg.Beta2, DefaultBeta2),
			orDefault(cfg.Epsilon, DefaultEpsilon))
	default:
		return nil, fmt.Errorf("unknown optimizer %q, want sgd, momentum or adam", cfg.Kind)
	}
}

func orDefault(v, def float32) float32 {
	if v == 0 {
		return def
	}
	return v
}
