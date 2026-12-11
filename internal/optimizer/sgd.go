package optimizer

import (
	"fmt"
	"math"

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
	if err := ValidateStepInput(weights, gradients); err != nil {
		return err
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
