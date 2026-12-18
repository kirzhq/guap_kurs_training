package model

import (
	"errors"
	"fmt"
	"slices"

	"github.com/kirzhq/guap_kurs_training/pb"
)

// ErrNilTensor возвращается, если вместо тензора пришёл nil.
var ErrNilTensor = errors.New("tensor must not be nil")

// TensorToProto переводит тензор в сообщение protobuf.
// Форма и данные копируются, исходный тензор можно менять дальше.
func TensorToProto(t Tensor) *pb.Tensor {
	shapeproto := make([]int32, len(t.Shape))
	for i, v := range t.Shape {
		shapeproto[i] = int32(v)
	}
	dataproto := make([]float32, len(t.Data))
	copy(dataproto, t.Data)
	return &pb.Tensor{
		Name:  t.Name,
		Shape: shapeproto,
		Data:  dataproto,
	}
}

// TensorFromProto переводит сообщение protobuf в тензор и проверяет его:
// непустое имя, положительные размерности, длина данных равна произведению формы.
func TensorFromProto(p *pb.Tensor) (Tensor, error) {
	if p == nil {
		return Tensor{}, ErrNilTensor
	}
	shape := make([]int, len(p.Shape))
	for i, v := range p.Shape {
		shape[i] = int(v)
	}
	tensor, err := NewTensor(p.Name, shape, p.Data)
	if err != nil {
		return Tensor{}, err
	}
	return tensor, nil
}

// TensorsFromProto переводит список тензоров. В ошибке указан номер плохого тензора.
func TensorsFromProto(list []*pb.Tensor) ([]Tensor, error) {
	out := make([]Tensor, 0, len(list))
	for i, p := range list {
		tens, err := TensorFromProto(p)
		if err != nil {
			return nil, fmt.Errorf("tensor %d: %w", i, err)
		}
		out = append(out, tens)
	}
	return out, nil
}

// WeightsToProto переводит все тензоры весов в protobuf.
func WeightsToProto(w *Weights) []*pb.Tensor {
	if w == nil {
		return nil
	}
	names := make([]string, 0, len(w.Tensors))
	for name := range w.Tensors {
		names = append(names, name)
	}
	slices.Sort(names)
	out := make([]*pb.Tensor, 0, len(names))
	for _, name := range names {
		out = append(out, TensorToProto(w.Tensors[name]))
	}
	return out
}
