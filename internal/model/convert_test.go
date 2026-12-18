package model

import (
	"errors"
	"slices"
	"testing"

	"github.com/kirzhq/guap_kurs_training/pb"
)

func TestTensorToProto(t *testing.T) {
	src := Tensor{Name: "W1", Shape: []int{2, 3}, Data: []float32{1, 2, 3, 4, 5, 6}}

	got := TensorToProto(src)

	if got.GetName() != "W1" {
		t.Fatalf("name = %q, want W1", got.GetName())
	}
	if !slices.Equal(got.GetShape(), []int32{2, 3}) {
		t.Fatalf("shape = %v, want [2 3]", got.GetShape())
	}
	if !slices.Equal(got.GetData(), src.Data) {
		t.Fatalf("data = %v, want %v", got.GetData(), src.Data)
	}

	// Данные скопированы: правка исходника не меняет сообщение.
	src.Data[0] = 100
	if got.GetData()[0] != 1 {
		t.Fatal("proto shares data with source tensor")
	}
}

func TestTensorFromProto(t *testing.T) {
	src := &pb.Tensor{Name: "b1", Shape: []int32{3}, Data: []float32{0.1, 0.2, 0.3}}

	got, err := TensorFromProto(src)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got.Name != "b1" || !slices.Equal(got.Shape, []int{3}) || !slices.Equal(got.Data, src.Data) {
		t.Fatalf("got %+v", got)
	}

	src.Data[0] = 100
	if got.Data[0] != 0.1 {
		t.Fatal("tensor shares data with proto")
	}
}

func TestTensorFromProtoInvalid(t *testing.T) {
	tests := []struct {
		name string
		in   *pb.Tensor
		want error
	}{
		{"nil", nil, ErrNilTensor},
		{"empty name", &pb.Tensor{Name: " ", Shape: []int32{1}, Data: []float32{1}}, ErrEmptyName},
		{"empty shape", &pb.Tensor{Name: "W1", Data: []float32{1}}, ErrEmptyShape},
		{"zero dim", &pb.Tensor{Name: "W1", Shape: []int32{0}, Data: []float32{}}, ErrInvalidDim},
		{"negative dim", &pb.Tensor{Name: "W1", Shape: []int32{-1}, Data: []float32{1}}, ErrInvalidDim},
		{"nil data", &pb.Tensor{Name: "W1", Shape: []int32{1}}, ErrNilData},
		{"length mismatch", &pb.Tensor{Name: "W1", Shape: []int32{2, 2}, Data: []float32{1, 2, 3}}, ErrDataLenMismatch},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := TensorFromProto(tt.in)
			if !errors.Is(err, tt.want) {
				t.Fatalf("err = %v, want %v", err, tt.want)
			}
		})
	}
}

func TestTensorsFromProto(t *testing.T) {
	list := []*pb.Tensor{
		{Name: "W1", Shape: []int32{1, 2}, Data: []float32{1, 2}},
		{Name: "b1", Shape: []int32{1}, Data: []float32{3}},
	}
	got, err := TensorsFromProto(list)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(got) != 2 || got[0].Name != "W1" || got[1].Name != "b1" {
		t.Fatalf("got %+v", got)
	}

	list = append(list, nil)
	if _, err := TensorsFromProto(list); !errors.Is(err, ErrNilTensor) {
		t.Fatalf("err = %v, want ErrNilTensor", err)
	}
}

func TestWeightsToProtoSortedAndRoundTrip(t *testing.T) {
	config := &pb.NetworkConfig{LayerSizes: []int32{4, 3, 2}}
	w, err := Initialize(config, He, 42)
	if err != nil {
		t.Fatalf("Initialize: %v", err)
	}

	list := WeightsToProto(&w)

	names := make([]string, 0, len(list))
	for _, p := range list {
		names = append(names, p.GetName())
	}
	if !slices.Equal(names, []string{"W1", "W2", "b1", "b2"}) {
		t.Fatalf("names = %v, want sorted [W1 W2 b1 b2]", names)
	}

	back, err := TensorsFromProto(list)
	if err != nil {
		t.Fatalf("TensorsFromProto: %v", err)
	}
	for _, tensor := range back {
		orig := w.Tensors[tensor.Name]
		if !slices.Equal(orig.Shape, tensor.Shape) || !slices.Equal(orig.Data, tensor.Data) {
			t.Fatalf("tensor %s changed after round trip", tensor.Name)
		}
	}
}

func TestWeightsToProtoNil(t *testing.T) {
	if got := WeightsToProto(nil); got != nil {
		t.Fatalf("got %v, want nil", got)
	}
}

func TestWeightsClone(t *testing.T) {
	w, err := Initialize(&pb.NetworkConfig{LayerSizes: []int32{3, 2}}, He, 7)
	if err != nil {
		t.Fatalf("Initialize: %v", err)
	}
	c := w.Clone()
	if len(c.Tensors) != len(w.Tensors) {
		t.Fatalf("tensors = %d, want %d", len(c.Tensors), len(w.Tensors))
	}
	c.Tensors["W1"].Data[0] = 100
	if w.Tensors["W1"].Data[0] == 100 {
		t.Fatal("clone shares data with original")
	}
	var nilWeights *Weights
	if got := nilWeights.Clone(); got == nil || len(got.Tensors) != 0 {
		t.Fatal("Clone of nil must return empty weights")
	}
}
