package optimizer

import (
	"math"
	"slices"
	"testing"

	"github.com/kirzhq/guap_kurs_training/internal/model"
)

func TestNewSGD(t *testing.T) {
	sgd, err := NewSGD(0.01)
	if err != nil {
		t.Fatalf("NewSGD returned unexpected error: %v", err)
	}
	if sgd == nil {
		t.Fatal("NewSGD returned nil optimizer")
	}
	if sgd.learningRate != 0.01 {
		t.Errorf("expected learning rate 0.01, got %v", sgd.learningRate)
	}
}
func TestNewSGDInvalidLearningRate(t *testing.T) {
	tests := []struct {
		name         string
		learningRate float32
	}{
		{
			name:         "zero",
			learningRate: 0.0,
		},
		{
			name:         "negative",
			learningRate: -0.01,
		},
		{
			name:         "positive infinity",
			learningRate: float32(math.Inf(1)),
		},
		{
			name:         "negative infinity",
			learningRate: float32(math.Inf(-1)),
		},
		{
			name:         "NaN",
			learningRate: float32(math.NaN()),
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			sgd, err := NewSGD(tt.learningRate)
			if err == nil {
				t.Fatal("expected error, got nil")
			}
			if sgd != nil {
				t.Fatal("expected nil SGD, got non-nil")
			}
		})
	}
}

func TestSGDStep(t *testing.T) {
	sgd, err := NewSGD(0.1)
	if err != nil {
		t.Fatalf("NewSGD returned unexpected error: %v", err)
	}
	weights := &model.Weights{
		Tensors: map[string]model.Tensor{
			"W1": {
				Name:  "W1",
				Shape: []int{2},
				Data:  []float32{1.0, 2.0},
			},
		},
	}
	gradients := []model.Tensor{
		{
			Name:  "W1",
			Shape: []int{2},
			Data:  []float32{0.5, 1.0},
		},
	}
	err = sgd.Step(weights, gradients)
	if err != nil {
		t.Fatalf("Step returned unexpected error: %v", err)
	}

	got := weights.Tensors["W1"].Data

	want := []float32{0.95, 1.9}
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 0.0001 {
			t.Errorf("weight[%d]: expected %v, got %v", i, want[i], got[i])
		}
	}
}

func TestSGDStepInvalidInput(t *testing.T) {
	sgd, err := NewSGD(0.1)
	if err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name      string
		weights   *model.Weights
		gradients []model.Tensor
	}{
		{
			name:      "nil weights",
			weights:   nil,
			gradients: []model.Tensor{},
		},
		{
			name: "empty gradients",
			weights: &model.Weights{
				Tensors: map[string]model.Tensor{
					"W1": {
						Name:  "W1",
						Shape: []int{2},
						Data:  []float32{1, 2},
					},
				},
			},
			gradients: []model.Tensor{},
		},
		{
			name: "unknown gradient",
			weights: &model.Weights{
				Tensors: map[string]model.Tensor{
					"W1": {
						Name:  "W1",
						Shape: []int{2},
						Data:  []float32{1, 2},
					},
				},
			},
			gradients: []model.Tensor{
				{
					Name:  "W2",
					Shape: []int{2},
					Data:  []float32{0.5, 1},
				},
			},
		},
		{
			name: "shape mismatch",
			weights: &model.Weights{
				Tensors: map[string]model.Tensor{
					"W1": {
						Name:  "W1",
						Shape: []int{2},
						Data:  []float32{1, 2},
					},
				},
			},
			gradients: []model.Tensor{
				{
					Name:  "W1",
					Shape: []int{1, 2},
					Data:  []float32{0.5, 1},
				},
			},
		},
		{
			name: "missing gradient",
			weights: &model.Weights{
				Tensors: map[string]model.Tensor{
					"W1": {
						Name:  "W1",
						Shape: []int{2},
						Data:  []float32{1, 2},
					},
					"b1": {
						Name:  "b1",
						Shape: []int{1},
						Data:  []float32{0},
					},
				},
			},
			gradients: []model.Tensor{
				{
					Name:  "W1",
					Shape: []int{2},
					Data:  []float32{0.5, 1},
				},
			},
		},
		{
			name: "duplicate gradient",
			weights: &model.Weights{
				Tensors: map[string]model.Tensor{
					"W1": {
						Name:  "W1",
						Shape: []int{2},
						Data:  []float32{1, 2},
					},
				},
			},
			gradients: []model.Tensor{
				{
					Name:  "W1",
					Shape: []int{2},
					Data:  []float32{0.5, 1},
				},
				{
					Name:  "W1",
					Shape: []int{2},
					Data:  []float32{0.5, 1},
				},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := sgd.Step(tt.weights, tt.gradients)

			if err == nil {
				t.Fatal("expected error, got nil")
			}
		})
	}
}

func TestSGDStepDoesNotModifyWeightsOnError(t *testing.T) {
	sgd, err := NewSGD(0.1)
	if err != nil {
		t.Fatal(err)
	}

	weights := &model.Weights{
		Tensors: map[string]model.Tensor{
			"W1": {
				Name:  "W1",
				Shape: []int{2},
				Data:  []float32{1, 2},
			},
			"b1": {
				Name:  "b1",
				Shape: []int{1},
				Data:  []float32{3},
			},
		},
	}

	gradients := []model.Tensor{
		{
			Name:  "W1",
			Shape: []int{2},
			Data:  []float32{0.5, 1},
		},
		{
			Name:  "b1",
			Shape: []int{2}, // Ошибка: размерность не совпадает.
			Data:  []float32{0.5, 1},
		},
	}

	err = sgd.Step(weights, gradients)
	if err == nil {
		t.Fatal("expected error, got nil")
	}

	if got := weights.Tensors["W1"].Data; !slices.Equal(got, []float32{1, 2}) {
		t.Errorf("W1 was modified: got %v, want [1 2]", got)
	}

	if got := weights.Tensors["b1"].Data; !slices.Equal(got, []float32{3}) {
		t.Errorf("b1 was modified: got %v, want [3]", got)
	}
}
