package model

import (
	"errors"
	"fmt"
	"math"
	"strings"
)

const (
	TensorW1 = "W1"
	TensorB1 = "b1"
	TensorW2 = "W2"
	TensorB2 = "b2"
)

var (
	ErrEmptyName       = errors.New("tensor name must not be empty")
	ErrEmptyShape      = errors.New("tensor shape must not be empty")
	ErrInvalidDim      = errors.New("tensor shape dimensions must be positive")
	ErrDataLenMismatch = errors.New("tensor data length does not match shape product")
	ErrNilData         = errors.New("tensor data must not be nil")
)

type Tensor struct {
	Name  string
	Shape []int
	Data  []float32
}

func ShapeNumel(shape []int) (int, error) {
	if len(shape) == 0 {
		return 0, ErrEmptyShape
	}
	total := 1
	maxInt := math.MaxInt
	for _, dim := range shape {
		if dim <= 0 {
			return 0, ErrInvalidDim
		}
		if total > maxInt/dim {
			return 0, fmt.Errorf("shape product overflow for %v", shape)
		}
		total *= dim
	}
	return total, nil
}

func validateTensor(name string, shape []int, data []float32) error {
	if strings.TrimSpace(name) == "" {
		return ErrEmptyName
	}
	if data == nil {
		return ErrNilData
	}
	exp, err := ShapeNumel(shape)
	if err != nil {
		return err
	}
	if exp != len(data) {
		return ErrDataLenMismatch
	}
	return nil
}
func NewTensor(name string, shape []int, data []float32) (Tensor, error) {
	if err := validateTensor(name, shape, data); err != nil {
		return Tensor{}, err
	}
	newdata := make([]float32, len(data))
	copy(newdata, data)
	newshape := make([]int, len(shape))
	copy(newshape, shape)
	tensor := Tensor{
		Name:  strings.TrimSpace(name),
		Shape: newshape,
		Data:  newdata,
	}
	return tensor, nil
}

func (t Tensor) Validate() error {
	if err := validateTensor(t.Name, t.Shape, t.Data); err != nil {
		return err
	}
	return nil
}

func (t Tensor) Clone() Tensor {
	shapeCopy := make([]int, len(t.Shape))
	copy(shapeCopy, t.Shape)
	dataCopy := make([]float32, len(t.Data))
	copy(dataCopy, t.Data)
	tensor := Tensor{
		Name:  t.Name,
		Shape: shapeCopy,
		Data:  dataCopy,
	}
	return tensor
}
