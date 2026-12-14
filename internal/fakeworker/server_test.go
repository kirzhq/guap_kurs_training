package fakeworker

import (
	"context"
	"fmt"
	"math"
	"slices"
	"testing"
	"time"

	"github.com/kirzhq/guap_kurs_training/pb"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

// lossTolerance — допуск при сравнении loss: это float32, точного равенства ждать нельзя.
const lossTolerance = 1e-6

// validRequest возвращает корректный запрос для сети 2 → 4.
// Каждый вызов создаёт новый запрос, поэтому тесты могут портить его поля, не мешая друг другу.
func validRequest() *pb.ComputeGradientsRequest {
	return &pb.ComputeGradientsRequest{
		NetworkConfig: &pb.NetworkConfig{
			LayerSizes: []int32{2, 4},
			Activation: pb.Activation_ACTIVATION_RELU,
		},
		Step:          1,
		SampleIndices: []int32{10, 20, 30},
		Weights: []*pb.Tensor{
			{
				Name:  "W1",
				Shape: []int32{4, 2},
				Data:  []float32{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8},
			},
			{
				Name:  "b1",
				Shape: []int32{4},
				Data:  []float32{0.1, 0.2, 0.3, 0.4},
			},
		},
	}
}

func TestComputeGradients(t *testing.T) {
	server := NewServer(0)
	req := validRequest()
	res, err := server.ComputeGradients(t.Context(), req)
	if err != nil {
		t.Fatalf("ComputeGradients returned error: %v", err)
	}
	if len(req.Weights) != len(res.Gradients) {
		t.Fatalf("got %d gradients, want %d", len(res.Gradients), len(req.Weights))
	}
	if int(res.SampleCount) != len(req.SampleIndices) {
		t.Fatalf("SampleCount = %d, want %d", res.SampleCount, len(req.SampleIndices))
	}
	for i, grad := range res.Gradients {
		if grad.Name != req.Weights[i].Name {
			t.Fatalf("gradient %d: name = %q, want %q", i, grad.Name, req.Weights[i].Name)
		}
		if !slices.Equal(grad.Shape, req.Weights[i].Shape) {
			t.Fatalf("gradient %q: shape = %v, want %v", grad.Name, grad.Shape, req.Weights[i].Shape)
		}
		for j, val := range grad.Data {
			if val != 0 {
				t.Fatalf("gradient %q: Data[%d] = %v, want 0", grad.Name, j, val)
			}
		}
	}
	// Шаг 1: loss = 1 / (1 + 1) = 0.5.
	if math.Abs(float64(res.Loss-0.5)) > lossTolerance {
		t.Errorf("Loss = %v, want 0.5", res.Loss)
	}
}

// TestComputeGradientsLoss проверяет формулу loss = 1 / (step + 1) на нескольких шагах.
func TestComputeGradientsLoss(t *testing.T) {
	tests := []struct {
		step int32
		want float32
	}{
		{step: 0, want: 1},
		{step: 1, want: 0.5},
		{step: 3, want: 0.25},
		{step: 9, want: 0.1},
	}
	server := NewServer(0)
	for _, tt := range tests {
		t.Run(fmt.Sprintf("step %d", tt.step), func(t *testing.T) {
			req := validRequest()
			req.Step = tt.step
			res, err := server.ComputeGradients(t.Context(), req)
			if err != nil {
				t.Fatalf("ComputeGradients returned error: %v", err)
			}
			if math.Abs(float64(res.Loss-tt.want)) > lossTolerance {
				t.Errorf("Loss = %v, want %v", res.Loss, tt.want)
			}
		})
	}
}

// TestComputeGradientsInvalidInput проверяет, что на неверный запрос узел
// отвечает кодом InvalidArgument и не возвращает ответ.
func TestComputeGradientsInvalidInput(t *testing.T) {
	tests := []struct {
		name string
		req  func() *pb.ComputeGradientsRequest
	}{
		{
			name: "nil request",
			req:  func() *pb.ComputeGradientsRequest { return nil },
		},
		{
			name: "empty sample indices",
			req: func() *pb.ComputeGradientsRequest {
				r := validRequest()
				r.SampleIndices = nil
				return r
			},
		},
		{
			name: "empty weights",
			req: func() *pb.ComputeGradientsRequest {
				r := validRequest()
				r.Weights = nil
				return r
			},
		},
		{
			name: "nil network config",
			req: func() *pb.ComputeGradientsRequest {
				r := validRequest()
				r.NetworkConfig = nil
				return r
			},
		},
		{
			name: "too few layers",
			req: func() *pb.ComputeGradientsRequest {
				r := validRequest()
				r.NetworkConfig.LayerSizes = []int32{4}
				return r
			},
		},
		{
			name: "negative step",
			req: func() *pb.ComputeGradientsRequest {
				r := validRequest()
				r.Step = -1
				return r
			},
		},
	}
	server := NewServer(0)
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			res, err := server.ComputeGradients(t.Context(), tt.req())
			if got := status.Code(err); got != codes.InvalidArgument {
				t.Errorf("code = %v, want %v (err: %v)", got, codes.InvalidArgument, err)
			}
			if res != nil {
				t.Errorf("got response %v, want nil", res)
			}
		})
	}
}

// TestComputeGradientsCanceledContext: контекст отменён ещё до вызова.
func TestComputeGradientsCanceledContext(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()

	_, err := NewServer(0).ComputeGradients(ctx, validRequest())
	if got := status.Code(err); got != codes.Canceled {
		t.Errorf("code = %v, want %v (err: %v)", got, codes.Canceled, err)
	}
}

// TestComputeGradientsDeadlineDuringDelay: узел «завис» (задержка час),
// а координатор ждёт 50 мс. Узел должен бросить вызов сразу после дедлайна.
func TestComputeGradientsDeadlineDuringDelay(t *testing.T) {
	server := NewServer(time.Hour)
	ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
	defer cancel()

	start := time.Now()
	_, err := server.ComputeGradients(ctx, validRequest())
	elapsed := time.Since(start)

	if got := status.Code(err); got != codes.DeadlineExceeded {
		t.Errorf("code = %v, want %v (err: %v)", got, codes.DeadlineExceeded, err)
	}
	if elapsed > time.Second {
		t.Errorf("returned after %v, want right after the 50ms deadline", elapsed)
	}
}

// TestComputeGradientsCopiesShape: форма градиента — копия, а не общий массив с весом.
func TestComputeGradientsCopiesShape(t *testing.T) {
	req := validRequest()
	res, err := NewServer(0).ComputeGradients(t.Context(), req)
	if err != nil {
		t.Fatalf("ComputeGradients returned error: %v", err)
	}
	if len(res.Gradients) == 0 {
		t.Fatal("got no gradients")
	}

	res.Gradients[0].Shape[0] = 99
	if got := req.Weights[0].Shape[0]; got != 4 {
		t.Errorf("weight shape changed to %v after editing gradient shape, want first dim 4", req.Weights[0].Shape)
	}
}

func TestPing(t *testing.T) {
	res, err := NewServer(0).Ping(t.Context(), &pb.PingRequest{})
	if err != nil {
		t.Fatalf("Ping returned error: %v", err)
	}
	if res == nil {
		t.Fatal("Ping returned nil response")
	}
}
