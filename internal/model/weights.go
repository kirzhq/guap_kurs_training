package model

import (
	"fmt"
	"math"
	"math/rand"

	"github.com/kirzhq/guap_kurs_training/pb"
)

type InitMethod string

const (
	He     InitMethod = "He"
	Xavier InitMethod = "Xavier"
)

type Weights struct {
	Tensors map[string]Tensor
}

func NewWeights() *Weights {
	return &Weights{
		Tensors: make(map[string]Tensor),
	}
}

// CalculateStdDev - рассчитывает параметры генерации весов
func CalculateStdDev(fanIn, fanOut int, method InitMethod) (float64, error) {
	if fanIn <= 0 {
		return 0, fmt.Errorf("fanIn must be positive %v", fanIn)
	}
	if fanOut <= 0 {
		return 0, fmt.Errorf("fanOut must be positive  %v", fanOut)
	}
	switch method {
	case He:
		result := math.Sqrt(2.0 / float64(fanIn))
		return result, nil
	case Xavier:
		result := math.Sqrt(2.0 / float64(fanIn+fanOut))
		return result, nil
	default:
		return 0, fmt.Errorf("unknown init method: %q", method)
	}
}

// Initialize - создание параметров слоев и смещений
func Initialize(config *pb.NetworkConfig, method InitMethod, seed int64) (Weights, error) {
	if err := ValidateConfig(config); err != nil {
		return Weights{}, err
	}
	rng := rand.New(rand.NewSource(seed))
	w := NewWeights()
	for i := 0; i < len(config.LayerSizes)-1; i++ {
		fanIn := int(config.LayerSizes[i])
		fanOut := int(config.LayerSizes[i+1])

		stdDev, err := CalculateStdDev(fanIn, fanOut, method)
		if err != nil {
			return Weights{}, err
		}

		data := make([]float32, fanIn*fanOut)
		for j := range data {
			data[j] = float32(rng.NormFloat64() * stdDev)
		}
		wName := fmt.Sprintf("W%d", i+1)
		tensor, err := NewTensor(
			wName,
			[]int{fanOut, fanIn},
			data,
		)
		if err != nil {
			return Weights{}, err
		}
		w.Tensors[wName] = tensor

		bName := fmt.Sprintf("b%d", i+1)
		biasData := make([]float32, fanOut)
		biasTensor, err := NewTensor(
			bName,
			[]int{fanOut},
			biasData,
		)
		if err != nil {
			return Weights{}, err
		}
		w.Tensors[bName] = biasTensor
	}

	return *w, nil

}

// Clone возвращает глубокую копию весов: правка копии не меняет оригинал.
// Нужна, чтобы отдать веса наружу, пока обучение продолжает их менять.
func (w *Weights) Clone() *Weights {
	out := NewWeights()
	if w == nil {
		return out
	}
	for name, t := range w.Tensors {
		out.Tensors[name] = t.Clone()
	}
	return out
}
