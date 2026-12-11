package optimizer

import (
	"fmt"
	"math"

	"github.com/kirzhq/guap_kurs_training/internal/model"
)

// Momentum реализует алгоритм градиентного спуска с использованием момента.
type Momentum struct {
	learningRate float32
	momentum     float32              // momentum коэффициент влияния предыдущих обновлений
	velocities   map[string][]float32 // velocities накопленные скорости обновления для каждого тензора
}

// NewMomentum создаёт оптимизатор Momentum с заданной скоростью обучения
// и коэффициентом момента.
func NewMomentum(learningRate, momentum float32) (*Momentum, error) {
	if (learningRate <= 0) ||
		math.IsInf(float64(learningRate), 0) ||
		math.IsNaN(float64(learningRate)) {
		return nil, fmt.Errorf("learning rate must be a positive finite number, got %v", learningRate)
	}
	if momentum < 0 || momentum >= 1 ||
		math.IsInf(float64(momentum), 0) ||
		math.IsNaN(float64(momentum)) {
		return nil, fmt.Errorf("momentum must be in [0, 1), got %v", momentum)
	}
	return &Momentum{
		learningRate: learningRate,
		momentum:     momentum,
		velocities:   make(map[string][]float32),
	}, nil

}

// Step обновляет веса модели на основе градиентов и накопленных скоростей.
func (m *Momentum) Step(weights *model.Weights, gradients []model.Tensor) error {
	if m == nil {
		return fmt.Errorf("momentum must not be nil")
	}
	if err := ValidateStepInput(weights, gradients); err != nil {
		return err
	}
	if m.velocities == nil {
		m.velocities = make(map[string][]float32, len(gradients))
	}
	for _, grad := range gradients {
		if vel, exists := m.velocities[grad.Name]; exists && len(vel) != len(grad.Data) {
			return fmt.Errorf("velocity length mismatch for %q: velocity %d, grad %d", grad.Name, len(vel), len(grad.Data))
		}
	}
	for _, grad := range gradients {
		vel, ok := m.velocities[grad.Name]
		if !ok {
			vel = make([]float32, len(grad.Data))
			m.velocities[grad.Name] = vel
		}
		weight := weights.Tensors[grad.Name]
		for i := range weight.Data {
			vel[i] = m.momentum*vel[i] + grad.Data[i]
			weight.Data[i] -= m.learningRate * vel[i]
		}
		weights.Tensors[grad.Name] = weight
	}
	return nil
}
