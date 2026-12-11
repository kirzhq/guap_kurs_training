package optimizer

import (
	"math"
	"slices"
	"testing"

	"github.com/kirzhq/guap_kurs_training/internal/model"
)

func TestNewMomentum(t *testing.T) {
	tests := []struct {
		name          string
		learningRate1 float32
		momentum      float32
	}{
		{
			name:          "standart values",
			learningRate1: 0.01,
			momentum:      0.9,
		},
		{
			name:          "zero momentum",
			learningRate1: 0.05,
			momentum:      0.0,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m, err := NewMomentum(tt.learningRate1, tt.momentum)
			if err != nil {
				t.Fatalf("NewMomentum returned unexpected error: %v", err)
			}
			if m == nil {
				t.Fatal("NewMomentum returned nil optimizer")
			}
			if m.momentum != tt.momentum {
				t.Errorf("expected momentum %v, got %v", tt.momentum, m.momentum)
			}
			if m.velocities == nil {
				t.Error("expected velocities map to be initialized")
			}
		})
	}
}

func TestNewMomentumInvalidParams(t *testing.T) {
	tests := []struct {
		name         string
		learningRate float32
		momentum     float32
	}{
		{
			name:         "zero learning rate",
			learningRate: 0.0,
			momentum:     0.9,
		},
		{
			name:         "negative learning rate",
			learningRate: -0.9,
			momentum:     0.9,
		},
		{
			name:         "positive inf learning rate",
			learningRate: float32(math.Inf(1)),
			momentum:     0.9,
		},
		{
			name:         "negative inf learning rate",
			learningRate: float32(math.Inf(-1)),
			momentum:     0.9,
		},
		{
			name:         "NaN learning rate",
			learningRate: float32(math.NaN()),
			momentum:     0.9,
		},
		{
			name:         "negative momentum",
			learningRate: 0.01,
			momentum:     -0.1,
		},
		{
			name:         "momentum equal to one",
			learningRate: 0.01,
			momentum:     1.0,
		},
		{
			name:         "momentum greater than one",
			learningRate: 0.01,
			momentum:     1.5,
		},
		{
			name:         "positive inf momentum",
			learningRate: 0.01,
			momentum:     float32(math.Inf(1)),
		},
		{
			name:         "negative inf momentum",
			learningRate: 0.01,
			momentum:     float32(math.Inf(-1)),
		},
		{
			name:         "NaN momentum",
			learningRate: 0.01,
			momentum:     float32(math.NaN()),
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m, err := NewMomentum(tt.learningRate, tt.momentum)
			if err == nil {
				t.Fatal("expected error, got nil")
			}
			if m != nil {
				t.Fatal("expected nil Momentum, got non-nil")
			}
		})
	}
}
func TestMomentumStepAccumulation(t *testing.T) {
	m, err := NewMomentum(0.1, 0.9)
	if err != nil {
		t.Fatalf("NewMomentum returned unexpected error: %v", err)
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
	gradientsStep1 := []model.Tensor{
		{
			Name:  "W1",
			Shape: []int{2},
			Data:  []float32{0.5, 1.0},
		},
	}

	if err := m.Step(weights, gradientsStep1); err != nil {
		t.Fatalf("step 1 returned unexpected error: %v", err)
	}

	// Step 1:
	// v1 = 0.9 * 0 + g1 = [0.5, 1.0]
	// w1 = w0 - 0.1 * v1 = [1.0 - 0.05, 2.0 - 0.1] = [0.95, 1.9]
	wantStep1 := []float32{0.95, 1.9}
	gotStep1 := weights.Tensors["W1"].Data
	for i := range wantStep1 {
		if math.Abs(float64(gotStep1[i]-wantStep1[i])) > 1e-5 {
			t.Fatalf("step 1 weight[%d]: want %v, got %v", i, wantStep1[i], gotStep1[i])
		}
	}

	gradientsStep2 := []model.Tensor{
		{
			Name:  "W1",
			Shape: []int{2},
			Data:  []float32{0.5, 1.0},
		},
	}

	if err := m.Step(weights, gradientsStep2); err != nil {
		t.Fatalf("step 2 returned unexpected error: %v", err)
	}

	// Step 2:
	// v2 = 0.9 * [0.5, 1.0] + [0.5, 1.0] = [0.95, 1.9]
	// w2 = [0.95, 1.9] - 0.1 * [0.95, 1.9] = [0.855, 1.71]
	wantStep2 := []float32{0.855, 1.71}
	gotStep2 := weights.Tensors["W1"].Data
	for i := range wantStep2 {
		if math.Abs(float64(gotStep2[i]-wantStep2[i])) > 1e-5 {
			t.Errorf("step 2 weight[%d]: want %v, got %v", i, wantStep2[i], gotStep2[i])
		}
	}
}

func TestMomentumStepErrorsAndAtomicity(t *testing.T) {
	t.Run("nil receiver", func(t *testing.T) {
		var m *Momentum
		weights := &model.Weights{
			Tensors: map[string]model.Tensor{
				"W1": {Name: "W1", Shape: []int{1}, Data: []float32{1}},
			},
		}
		grads := []model.Tensor{{Name: "W1", Shape: []int{1}, Data: []float32{0.1}}}

		if err := m.Step(weights, grads); err == nil {
			t.Fatal("expected error for nil receiver, got nil")
		}
	})

	t.Run("velocity length mismatch does not modify state", func(t *testing.T) {
		m, err := NewMomentum(0.1, 0.9)
		if err != nil {
			t.Fatal(err)
		}

		// Инициализируем скорость длиной 2.
		m.velocities["W1"] = []float32{0.2, 0.4}

		weights := &model.Weights{
			Tensors: map[string]model.Tensor{
				"W1": {Name: "W1", Shape: []int{3}, Data: []float32{1, 2, 3}},
			},
		}
		grads := []model.Tensor{
			{Name: "W1", Shape: []int{3}, Data: []float32{0.1, 0.2, 0.3}},
		}

		if err := m.Step(weights, grads); err == nil {
			t.Fatal("expected error for velocity length mismatch, got nil")
		}

		if got := weights.Tensors["W1"].Data; !slices.Equal(got, []float32{1, 2, 3}) {
			t.Errorf("weights were modified on error: got %v, want [1 2 3]", got)
		}
		if got := m.velocities["W1"]; !slices.Equal(got, []float32{0.2, 0.4}) {
			t.Errorf("velocities were modified on error: got %v, want [0.2 0.4]", got)
		}
	})
}
