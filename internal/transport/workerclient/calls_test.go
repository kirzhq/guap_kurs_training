package workerclient

import (
	"context"
	"testing"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	"github.com/kirzhq/guap_kurs_training/pb"
)

func validComputeRequest() *pb.ComputeGradientsRequest {
	return &pb.ComputeGradientsRequest{
		ExperimentId:  "exp",
		Step:          1,
		NetworkConfig: &pb.NetworkConfig{LayerSizes: []int32{2, 1}},
		Weights: []*pb.Tensor{
			{Name: "W1", Shape: []int32{1, 2}, Data: []float32{0.5, -0.5}},
			{Name: "b1", Shape: []int32{1}, Data: []float32{0}},
		},
		SampleIndices: []int32{4, 5, 6},
	}
}

func TestComputeGradients(t *testing.T) {
	p := newTestPool(t)
	addr := startWorker(t)

	resp, err := p.ComputeGradients(context.Background(), addr, validComputeRequest())
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if resp.GetSampleCount() != 3 {
		t.Fatalf("sample count = %d, want 3", resp.GetSampleCount())
	}
	if len(resp.GetGradients()) != 2 {
		t.Fatalf("gradients = %d, want 2", len(resp.GetGradients()))
	}
}

func TestComputeGradientsKeepsGRPCCode(t *testing.T) {
	p := newTestPool(t)
	addr := startWorker(t)
	req := validComputeRequest()
	req.SampleIndices = nil

	_, err := p.ComputeGradients(context.Background(), addr, req)

	// Ошибка обёрнута адресом, но тренер должен видеть исходный код.
	if code := status.Code(err); code != codes.InvalidArgument {
		t.Fatalf("code = %s, want InvalidArgument (err: %v)", code, err)
	}
}

func TestComputeGradientsNoWorker(t *testing.T) {
	p := newTestPool(t)

	_, err := p.ComputeGradients(context.Background(), unusedAddr(t), validComputeRequest())

	if code := status.Code(err); code != codes.Unavailable {
		t.Fatalf("code = %s, want Unavailable (err: %v)", code, err)
	}
}
