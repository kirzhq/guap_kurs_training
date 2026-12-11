package optimizer

import (
	"math"
	"slices"
	"testing"

	"github.com/kirzhq/guap_kurs_training/internal/model"
)

func TestNewAdam(t *testing.T) {
	tests := []struct {
		name         string
		learningRate float32
		beta1        float32
		beta2        float32
		epsilon      float32
	}{
		{
			name:         "standard values",
			learningRate: 0.001,
			beta1:        0.9,
			beta2:        0.999,
			epsilon:      1e-8,
		},
		{
			name:         "zero betas boundary",
			learningRate: 0.01,
			beta1:        0.0,
			beta2:        0.0,
			epsilon:      1e-7,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			a, err := NewAdam(tt.learningRate, tt.beta1, tt.beta2, tt.epsilon)
			if err != nil {
				t.Fatalf("NewAdam returned unexpected error: %v", err)
			}
			if a == nil {
				t.Fatal("NewAdam returned nil optimizer")
			}
			if a.learningRate != tt.learningRate {
				t.Errorf("expected learningRate %v, got %v", tt.learningRate, a.learningRate)
			}
			if a.beta1 != tt.beta1 {
				t.Errorf("expected beta1 %v, got %v", tt.beta1, a.beta1)
			}
			if a.beta2 != tt.beta2 {
				t.Errorf("expected beta2 %v, got %v", tt.beta2, a.beta2)
			}
			if a.epsilon != tt.epsilon {
				t.Errorf("expected epsilon %v, got %v", tt.epsilon, a.epsilon)
			}
			if a.firstMoment == nil || a.secondMoment == nil {
				t.Error("expected firstmoment and secondmoment maps to be initialized")
			}
			if a.step != 0 {
				t.Errorf("expected initial step 0, got %d", a.step)
			}
		})
	}
}

func TestNewAdamInvalidParams(t *testing.T) {
	tests := []struct {
		name         string
		learningRate float32
		beta1        float32
		beta2        float32
		epsilon      float32
	}{
		{
			name:         "zero learning rate",
			learningRate: 0.0,
			beta1:        0.9,
			beta2:        0.999,
			epsilon:      1e-8,
		},
		{
			name:         "negative learning rate",
			learningRate: -0.001,
			beta1:        0.9,
			beta2:        0.999,
			epsilon:      1e-8,
		},
		{
			name:         "NaN learning rate",
			learningRate: float32(math.NaN()),
			beta1:        0.9,
			beta2:        0.999,
			epsilon:      1e-8,
		},
		{
			name:         "negative beta1",
			learningRate: 0.001,
			beta1:        -0.1,
			beta2:        0.999,
			epsilon:      1e-8,
		},
		{
			name:         "beta1 equal to one",
			learningRate: 0.001,
			beta1:        1.0,
			beta2:        0.999,
			epsilon:      1e-8,
		},
		{
			name:         "Inf beta1",
			learningRate: 0.001,
			beta1:        float32(math.Inf(1)),
			beta2:        0.999,
			epsilon:      1e-8,
		},
		{
			name:         "negative beta2",
			learningRate: 0.001,
			beta1:        0.9,
			beta2:        -0.5,
			epsilon:      1e-8,
		},
		{
			name:         "beta2 equal to one",
			learningRate: 0.001,
			beta1:        0.9,
			beta2:        1.0,
			epsilon:      1e-8,
		},
		{
			name:         "NaN beta2",
			learningRate: 0.001,
			beta1:        0.9,
			beta2:        float32(math.NaN()),
			epsilon:      1e-8,
		},
		{
			name:         "zero epsilon",
			learningRate: 0.001,
			beta1:        0.9,
			beta2:        0.999,
			epsilon:      0.0,
		},
		{
			name:         "negative epsilon",
			learningRate: 0.001,
			beta1:        0.9,
			beta2:        0.999,
			epsilon:      -1e-8,
		},
		{
			name:         "Inf epsilon",
			learningRate: 0.001,
			beta1:        0.9,
			beta2:        0.999,
			epsilon:      float32(math.Inf(1)),
		},
		{
			name:         "NaN epsilon",
			learningRate: 0.001,
			beta1:        0.9,
			beta2:        0.999,
			epsilon:      float32(math.NaN()),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			a, err := NewAdam(tt.learningRate, tt.beta1, tt.beta2, tt.epsilon)
			if err == nil {
				t.Fatal("expected error, got nil")
			}
			if a != nil {
				t.Fatal("expected nil Adam, got non-nil")
			}
		})
	}
}

func TestAdamStepAndBiasCorrection(t *testing.T) {
	a, err := NewAdam(0.1, 0.9, 0.999, 1e-8)
	if err != nil {
		t.Fatalf("NewAdam returned unexpected error: %v", err)
	}

	weights := &model.Weights{
		Tensors: map[string]model.Tensor{
			"W1": {
				Name:  "W1",
				Shape: []int{1},
				Data:  []float32{1.0},
			},
		},
	}

	grad := []model.Tensor{
		{
			Name:  "W1",
			Shape: []int{1},
			Data:  []float32{2.0},
		},
	}

	// Шаг 1:
	// firstslice = 0.9*0 + 0.1*2.0 = 0.2
	// secslice = 0.999*0 + 0.001*4.0 = 0.004
	// firstCorrect = 0.2 / (1 - 0.9^1) = 2.0
	// SecondCorrect = 0.004 / (1 - 0.999^1) = 4.0
	// w1 = 1.0 - 0.1 * (2.0 / (sqrt(4.0) + 1e-8)) = 1.0 - 0.1 * (2.0 / 2.0) = 0.9
	if err := a.Step(weights, grad); err != nil {
		t.Fatalf("step 1 returned unexpected error: %v", err)
	}
	if a.step != 1 {
		t.Fatalf("expected step 1, got %d", a.step)
	}
	if math.Abs(float64(weights.Tensors["W1"].Data[0]-0.9)) > 1e-5 {
		t.Fatalf("step 1 weight: want 0.9, got %v", weights.Tensors["W1"].Data[0])
	}

	// Шаг 2 (тот же градиент g = 2.0):
	// m2 = 0.9*0.2 + 0.1*2.0 = 0.38
	// v2 = 0.999*0.004 + 0.001*4.0 = 0.007996
	// firstCorrect = 0.38 / (1 - 0.9^2) = 0.38 / 0.19 = 2.0
	// SecondCorrect = 0.007996 / (1 - 0.999^2) = 0.007996 / 0.001999 = 4.0
	// w2 = 0.9 - 0.1 * (2.0 / (sqrt(4.0) + 1e-8)) = 0.8
	if err := a.Step(weights, grad); err != nil {
		t.Fatalf("step 2 returned unexpected error: %v", err)
	}
	if a.step != 2 {
		t.Fatalf("expected step 2, got %d", a.step)
	}
	if math.Abs(float64(weights.Tensors["W1"].Data[0]-0.8)) > 1e-5 {
		t.Errorf("step 2 weight: want 0.8, got %v", weights.Tensors["W1"].Data[0])
	}
	grad[0].Data[0] = 1.0

	if err := a.Step(weights, grad); err != nil {
		t.Fatalf("step 3 returned unexpected error: %v", err)
	}

	if a.step != 3 {
		t.Fatalf("expected step 3, got %d", a.step)
	}

	// m3 = 0.9*0.38 + 0.1*1.0 = 0.442
	// v3 = 0.999*0.007996 + 0.001*1.0 = 0.008988004
	if math.Abs(float64(a.firstMoment["W1"][0]-0.442)) > 1e-5 {
		t.Errorf("first moment: want 0.442, got %v", a.firstMoment["W1"][0])
	}

	if math.Abs(float64(a.secondMoment["W1"][0]-0.008988004)) > 1e-6 {
		t.Errorf("second moment: want 0.008988004, got %v", a.secondMoment["W1"][0])
	}
}

func TestAdamStepErrorsAndAtomicity(t *testing.T) {
	t.Run("nil receiver", func(t *testing.T) {
		var a *Adam
		weights := &model.Weights{
			Tensors: map[string]model.Tensor{
				"W1": {Name: "W1", Shape: []int{1}, Data: []float32{1.0}},
			},
		}
		grads := []model.Tensor{{Name: "W1", Shape: []int{1}, Data: []float32{0.5}}}

		if err := a.Step(weights, grads); err == nil {
			t.Fatal("expected error for nil receiver, got nil")
		}
	})

	t.Run("second moment length mismatch does not modify state", func(t *testing.T) {
		a, err := NewAdam(0.001, 0.9, 0.999, 1e-8)
		if err != nil {
			t.Fatal(err)
		}
		a.step = 1
		a.firstMoment["W1"] = []float32{0.1, 0.2}
		a.secondMoment["W1"] = []float32{0.01}

		weights := &model.Weights{
			Tensors: map[string]model.Tensor{
				"W1": {Name: "W1", Shape: []int{2}, Data: []float32{1.0, 2.0}},
			},
		}
		grads := []model.Tensor{
			{Name: "W1", Shape: []int{2}, Data: []float32{0.5, 0.5}},
		}

		if err := a.Step(weights, grads); err == nil {
			t.Fatal("expected error for second moment length mismatch, got nil")
		}

		if a.step != 1 {
			t.Errorf("step changed on error: got %d, want 1", a.step)
		}
		if got := weights.Tensors["W1"].Data; !slices.Equal(got, []float32{1.0, 2.0}) {
			t.Errorf("weights changed on error: got %v, want [1 2]", got)
		}
		if got := a.firstMoment["W1"]; !slices.Equal(got, []float32{0.1, 0.2}) {
			t.Errorf("first moment changed on error: got %v, want [0.1 0.2]", got)
		}
		if got := a.secondMoment["W1"]; !slices.Equal(got, []float32{0.01}) {
			t.Errorf("second moment changed on error: got %v, want [0.01]", got)
		}
	})
}
