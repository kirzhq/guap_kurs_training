package fakeworker

import (
	"context"
	"math"
	"testing"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	"github.com/kirzhq/guap_kurs_training/pb"
)

func validEvaluateRequest() *pb.EvaluateRequest {
	req := validRequest()
	return &pb.EvaluateRequest{NetworkConfig: req.NetworkConfig, Weights: req.Weights}
}

// validRecognizeRequest — сеть 2 -> 4, значит 2 пикселя и 4 класса.
func validRecognizeRequest() *pb.RecognizeRequest {
	req := validRequest()
	return &pb.RecognizeRequest{NetworkConfig: req.NetworkConfig, Weights: req.Weights, Pixels: []float32{0, 1}}
}

func TestEvaluate(t *testing.T) {
	s := NewServer(0)

	resp, err := s.Evaluate(context.Background(), validEvaluateRequest())
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if math.Abs(float64(resp.GetLoss())-math.Log(10)) > lossTolerance {
		t.Fatalf("loss = %v, want ln 10", resp.GetLoss())
	}
	if resp.GetAccuracy() != FakeEvalAccuracy || resp.GetSampleCount() != FakeEvalSampleCount {
		t.Fatalf("got %+v", resp)
	}
}

func TestEvaluateInvalidInput(t *testing.T) {
	tests := []struct {
		name string
		req  func() *pb.EvaluateRequest
	}{
		{"nil request", func() *pb.EvaluateRequest { return nil }},
		{"nil config", func() *pb.EvaluateRequest { r := validEvaluateRequest(); r.NetworkConfig = nil; return r }},
		{"empty weights", func() *pb.EvaluateRequest { r := validEvaluateRequest(); r.Weights = nil; return r }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := NewServer(0).Evaluate(context.Background(), tt.req())
			if status.Code(err) != codes.InvalidArgument {
				t.Fatalf("code = %s, want InvalidArgument", status.Code(err))
			}
		})
	}
}

func TestRecognize(t *testing.T) {
	resp, err := NewServer(0).Recognize(context.Background(), validRecognizeRequest())
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	probs := resp.GetProbabilities()
	if len(probs) != 4 {
		t.Fatalf("probabilities = %d, want 4", len(probs))
	}
	var sum float32
	for _, p := range probs {
		sum += p
	}
	if math.Abs(float64(sum-1)) > lossTolerance {
		t.Fatalf("sum of probabilities = %v, want 1", sum)
	}
}

func TestRecognizeInvalidInput(t *testing.T) {
	tests := []struct {
		name string
		req  func() *pb.RecognizeRequest
	}{
		{"nil request", func() *pb.RecognizeRequest { return nil }},
		{"nil config", func() *pb.RecognizeRequest { r := validRecognizeRequest(); r.NetworkConfig = nil; return r }},
		{"empty weights", func() *pb.RecognizeRequest { r := validRecognizeRequest(); r.Weights = nil; return r }},
		{"wrong pixel count", func() *pb.RecognizeRequest { r := validRecognizeRequest(); r.Pixels = []float32{1}; return r }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := NewServer(0).Recognize(context.Background(), tt.req())
			if status.Code(err) != codes.InvalidArgument {
				t.Fatalf("code = %s, want InvalidArgument", status.Code(err))
			}
		})
	}
}

func TestEvaluateCanceledContext(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := NewServer(0).Evaluate(ctx, validEvaluateRequest())
	if status.Code(err) != codes.Canceled {
		t.Fatalf("code = %s, want Canceled", status.Code(err))
	}
}
