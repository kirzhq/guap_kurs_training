package optimizer

import (
	"fmt"
	"slices"

	"github.com/kirzhq/guap_kurs_training/internal/model"
)

// Optimizer - общий интерфейс для алгоритмов оптимизации
type Optimizer interface {
	Step(weights *model.Weights, gradients []model.Tensor) error
}

func ValidateStepInput(weights *model.Weights, gradients []model.Tensor) error {
	if weights == nil {
		return fmt.Errorf("weight must not be  nil ")
	}
	if len(gradients) == 0 {
		return fmt.Errorf("gradients must not be empty")
	}
	seen := make(map[string]struct{}, len(gradients))
	if len(weights.Tensors) == 0 {
		return fmt.Errorf("weights must not be empty")
	}
	for _, grad := range gradients {
		if _, ok := seen[grad.Name]; ok {
			return fmt.Errorf("duplicate gradient for tensor %q", grad.Name)
		}
		seen[grad.Name] = struct{}{}

		if err := grad.Validate(); err != nil {
			return err
		}
		weight, ok := weights.Tensors[grad.Name]
		if !ok {
			return fmt.Errorf("unknown weight tensor %q", grad.Name)
		}
		if err := weight.Validate(); err != nil {
			return fmt.Errorf("invalid weight %q: %w", grad.Name, err)
		}
		if !slices.Equal(weight.Shape, grad.Shape) {
			return fmt.Errorf("shape mismatch for %q: weight %v, grad %v", grad.Name, weight.Shape, grad.Shape)
		}
		if len(weight.Data) != len(grad.Data) {
			return fmt.Errorf("data length mismatch for %q: weight %d, grad %d", grad.Name, len(weight.Data), len(grad.Data))
		}
	}
	if len(seen) != len(weights.Tensors) {
		return fmt.Errorf("gradient count %d not match weight count %d", len(seen), len(weights.Tensors))
	}
	return nil
}
