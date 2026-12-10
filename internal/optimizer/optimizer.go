package optimizer

import "github.com/kirzhq/guap_kurs_training/internal/model"

// Optimizer - общий интерфейс для алгоритмов оптимизации
type Optimizer interface {
	Step(weights *model.Weights, gradients []model.Tensor) error
}
