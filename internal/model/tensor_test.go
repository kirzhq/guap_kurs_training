package model

import (
	"errors"
	"math"
	"testing"
)

func TestShapeNumel(t *testing.T) {
	shape := []int{2, 3}
	res, err := ShapeNumel(shape)
	if err != nil {
		t.Fatalf("ShapeNumel returned unexpected error: %v", err)
	}
	if res != 6 {
		t.Fatalf("expected 6, got %d", res)
	}
	shape1 := []int{784, 128}
	res1, err := ShapeNumel(shape1)
	if err != nil {
		t.Fatalf("ShapeNumel returned unexpected error: %v", err)
	}
	if res1 != 100352 {
		t.Fatalf("expected 100352, got %d", res1)
	}
	shape2 := []int{}
	_, errs := ShapeNumel(shape2)
	if !errors.Is(errs, ErrEmptyShape) {
		t.Fatalf("expected ErrEmptyShape, got %v", errs)
	}
	shape3 := []int{2, 0}
	_, err = ShapeNumel(shape3)
	if !errors.Is(err, ErrInvalidDim) {
		t.Fatalf("expected ErrInvalidDim, got %v", err)
	}
	shape4 := []int{2, -3}
	_, err = ShapeNumel(shape4)
	if !errors.Is(err, ErrInvalidDim) {
		t.Fatalf("expected ErrInvalidDim, got %v", err)
	}
	shapeOverflow := []int{math.MaxInt, 2}
	_, err = ShapeNumel(shapeOverflow)
	if err == nil {
		t.Fatal("expected overflow error, got nil")
	}
}

func TestNewTensor(t *testing.T) {
	t.Run("valid tensor", func(t *testing.T) {
		shape := []int{2, 3}
		data := []float32{1, 2, 3, 4, 5, 6}

		got, err := NewTensor("W1", shape, data)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		if got.Name != "W1" {
			t.Errorf("expected name W1, got %s", got.Name)
		}

		if len(got.Shape) != len(shape) {
			t.Fatalf("expected shape length %d, got %d", len(shape), len(got.Shape))
		}

		for i := range shape {
			if got.Shape[i] != shape[i] {
				t.Errorf("expected shape[%d] = %d, got %d", i, shape[i], got.Shape[i])
			}
		}

		if len(got.Data) != len(data) {
			t.Fatalf("expected data length %d, got %d", len(data), len(got.Data))
		}

		for i := range data {
			if got.Data[i] != data[i] {
				t.Errorf("expected data[%d] = %f, got %f", i, data[i], got.Data[i])
			}
		}
	})

	t.Run("empty name", func(t *testing.T) {
		_, err := NewTensor("", []int{2}, []float32{1, 2})
		if !errors.Is(err, ErrEmptyName) {
			t.Fatalf("expected ErrEmptyName, got %v", err)
		}
	})

	t.Run("whitespace name", func(t *testing.T) {
		_, err := NewTensor("   ", []int{2}, []float32{1, 2})
		if !errors.Is(err, ErrEmptyName) {
			t.Fatalf("expected ErrEmptyName, got %v", err)
		}
	})

	t.Run("empty shape", func(t *testing.T) {
		_, err := NewTensor("W1", []int{}, []float32{})
		if !errors.Is(err, ErrEmptyShape) {
			t.Fatalf("expected ErrEmptyShape, got %v", err)
		}
	})

	t.Run("nil data", func(t *testing.T) {
		_, err := NewTensor("W1", []int{2}, nil)
		if !errors.Is(err, ErrNilData) {
			t.Fatalf("expected ErrNilData, got %v", err)
		}
	})

	t.Run("data length mismatch", func(t *testing.T) {
		_, err := NewTensor("W1", []int{2, 3}, []float32{1, 2, 3})
		if !errors.Is(err, ErrDataLenMismatch) {
			t.Fatalf("expected ErrDataLenMismatch, got %v", err)
		}
	})

	t.Run("input data independence", func(t *testing.T) {
		shape := []int{2}
		data := []float32{1, 2}

		got, err := NewTensor("W1", shape, data)
		if err != nil {
			t.Fatal(err)
		}

		shape[0] = 10
		data[0] = 99

		if got.Shape[0] != 2 {
			t.Errorf("tensor shape changed after modifying input")
		}

		if got.Data[0] != 1 {
			t.Errorf("tensor data changed after modifying input")
		}
	})
}

func TestTensorValidate(t *testing.T) {
	t.Run("valid tensor", func(t *testing.T) {
		tensor := Tensor{
			Name:  "W1",
			Shape: []int{2, 2},
			Data:  []float32{1, 2, 3, 4},
		}

		if err := tensor.Validate(); err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
	})

	t.Run("invalid tensor", func(t *testing.T) {
		tensor := Tensor{
			Name:  "W1",
			Shape: []int{2, 2},
			Data:  []float32{1, 2},
		}

		if !errors.Is(tensor.Validate(), ErrDataLenMismatch) {
			t.Fatal("expected ErrDataLenMismatch")
		}
	})

	t.Run("empty name", func(t *testing.T) {
		tensor := Tensor{
			Name:  "",
			Shape: []int{2},
			Data:  []float32{1, 2},
		}

		if !errors.Is(tensor.Validate(), ErrEmptyName) {
			t.Fatal("expected ErrEmptyName")
		}
	})
}

func TestTensorClone(t *testing.T) {
	original := Tensor{
		Name:  "W1",
		Shape: []int{2, 2},
		Data:  []float32{1, 2, 3, 4},
	}

	cloned := original.Clone()

	if cloned.Name != original.Name {
		t.Errorf("expected name %s, got %s", original.Name, cloned.Name)
	}

	if len(cloned.Shape) != len(original.Shape) {
		t.Fatal("cloned shape has incorrect length")
	}

	if len(cloned.Data) != len(original.Data) {
		t.Fatal("cloned data has incorrect length")
	}

	cloned.Shape[0] = 100
	cloned.Data[0] = 999

	if original.Shape[0] != 2 {
		t.Error("original shape changed after modifying clone")
	}

	if original.Data[0] != 1 {
		t.Error("original data changed after modifying clone")
	}
}
