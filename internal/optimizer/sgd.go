package optimizer

import (
	"fmt"
	"math"
	"slices"

	"github.com/kirzhq/guap_kurs_training/internal/model"
)

type SGD struct {
	learningRate float32
}

func NewSGD(learningRate float32) (*SGD, error) {
	if (learningRate <= 0) ||
		math.IsInf(float64(learningRate), 0) ||
		math.IsNaN(float64(learningRate)) {
		return nil, fmt.Errorf("learning rate must be a positive finite number, got %v", learningRate)
	}
	sgd := SGD{
		learningRate: learningRate,
	}
	return &sgd, nil
}

func (s *SGD) Step(weights *model.Weights, gradients []model.Tensor) error {
	if s == nil {
		return fmt.Errorf("optimizer must not be nil")
	}
	if weights == nil {
		return fmt.Errorf("weight must not be  nil ")
	}
	if len(gradients) == 0 {
		return fmt.Errorf("gradients must not be empty")
	}
	seen := make(map[string]struct{}, len(gradients))
	if len(weights.Tensors) == 0 {
		return fmt.Errorf("weight must not be empty")
	}
	for _, grad := range gradients {
		if _, dup := seen[grad.Name]; dup {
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
		return fmt.Errorf("gradient count does not match weight count")
	}
	for _, grad := range gradients {
		weight := weights.Tensors[grad.Name]
		for v := range weight.Data {
			weight.Data[v] -= s.learningRate * grad.Data[v]
		}
		weights.Tensors[grad.Name] = weight
	}
	return nil
}
