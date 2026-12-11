package optimizer

import (
	"fmt"
	"math"

	"github.com/kirzhq/guap_kurs_training/internal/model"
)

type Adam struct {
	learningRate float32
	beta1        float32
	beta2        float32
	epsilon      float32
	step         int
	firstMoment  map[string][]float32
	secondMoment map[string][]float32
}

func NewAdam(learningRate, beta1, beta2, epsilon float32) (*Adam, error) {
	if learningRate <= 0 ||
		math.IsInf(float64(learningRate), 0) ||
		math.IsNaN(float64(learningRate)) {
		return nil, fmt.Errorf("learning rate must be a positive finite number, got %v", learningRate)
	}
	if beta1 < 0 ||
		beta1 >= 1 ||
		math.IsInf(float64(beta1), 0) ||
		math.IsNaN(float64(beta1)) {
		return nil, fmt.Errorf("beta1 must be in [0, 1), got %v", beta1)
	}
	if beta2 < 0 ||
		beta2 >= 1 ||
		math.IsInf(float64(beta2), 0) ||
		math.IsNaN(float64(beta2)) {
		return nil, fmt.Errorf("beta2 must be in [0, 1), got %v", beta2)
	}
	if epsilon <= 0 ||
		math.IsInf(float64(epsilon), 0) ||
		math.IsNaN(float64(epsilon)) {
		return nil, fmt.Errorf("epsilon must be a positive finite number, got %v", epsilon)
	}

	return &Adam{
		learningRate: learningRate,
		beta1:        beta1,
		beta2:        beta2,
		epsilon:      epsilon,
		firstMoment:  make(map[string][]float32),
		secondMoment: make(map[string][]float32),
	}, nil
}

func (a *Adam) Step(weights *model.Weights, gradients []model.Tensor) error {
	if a == nil {
		return fmt.Errorf("adam must not be nil")
	}
	if err := ValidateStepInput(weights, gradients); err != nil {
		return err
	}
	if a.firstMoment == nil {
		a.firstMoment = make(map[string][]float32, len(gradients))
	}
	if a.secondMoment == nil {
		a.secondMoment = make(map[string][]float32, len(gradients))
	}
	for _, grad := range gradients {
		if mSlice, exists := a.firstMoment[grad.Name]; exists && len(mSlice) != len(grad.Data) {
			return fmt.Errorf("first moment length mismatch for %q: got %d, want %d", grad.Name, len(mSlice), len(grad.Data))
		}
		if vSlice, exists := a.secondMoment[grad.Name]; exists && len(vSlice) != len(grad.Data) {
			return fmt.Errorf("second moment length mismatch for %q: got %d, want %d", grad.Name, len(vSlice), len(grad.Data))
		}
	}
	a.step++
	biasCorr1 := float32(1.0 - math.Pow(float64(a.beta1), float64(a.step)))
	biasCorr2 := float32(1.0 - math.Pow(float64(a.beta2), float64(a.step)))
	invBeta1 := float32(1.0) - a.beta1
	invBeta2 := float32(1.0) - a.beta2

	for _, grad := range gradients {
		firtslice, ok := a.firstMoment[grad.Name]
		if !ok {
			firtslice = make([]float32, len(grad.Data))
			a.firstMoment[grad.Name] = firtslice
		}

		seclice, ok := a.secondMoment[grad.Name]
		if !ok {
			seclice = make([]float32, len(grad.Data))
			a.secondMoment[grad.Name] = seclice
		}
		weight := weights.Tensors[grad.Name]

		for i := range weight.Data {
			g := grad.Data[i]
			firtslice[i] = a.beta1*firtslice[i] + invBeta1*g
			seclice[i] = a.beta2*seclice[i] + invBeta2*g*g

			firstCorrect := firtslice[i] / biasCorr1
			secondCorrect := seclice[i] / biasCorr2

			denom := float32(math.Sqrt(float64(secondCorrect))) + a.epsilon
			weight.Data[i] -= a.learningRate * (firstCorrect / denom)
		}
		weights.Tensors[grad.Name] = weight
	}
	return nil
}
