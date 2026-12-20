package fakeworker

import (
	"context"
	"fmt"
	"math"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	"github.com/kirzhq/guap_kurs_training/internal/model"
	"github.com/kirzhq/guap_kurs_training/pb"
)

// Значения, которые отдаёт Evaluate фейкового узла: так выглядела бы
// необученная сеть на 10 классах (loss = ln 10, угадывание наугад).
const (
	FakeEvalAccuracy    = 0.1
	FakeEvalSampleCount = 10000 // размер тестовой выборки MNIST
)

// FakeEvalLoss = ln(10) — loss сети, которая всем 10 классам даёт вероятность 0.1.
var FakeEvalLoss = float32(math.Log(10))

// Evaluate проверяет запрос и возвращает постоянные loss и accuracy необученной сети.
// Настоящий узел здесь прогоняет веса на тестовой выборке.
func (s *Server) Evaluate(ctx context.Context, req *pb.EvaluateRequest) (*pb.EvaluateResponse, error) {
	if req == nil {
		return nil, status.Error(codes.InvalidArgument, "request must not be nil")
	}
	if err := ctx.Err(); err != nil {
		return nil, status.FromContextError(err).Err()
	}
	if err := model.ValidateConfig(req.GetNetworkConfig()); err != nil {
		return nil, status.Error(codes.InvalidArgument, err.Error())
	}
	if len(req.GetWeights()) == 0 {
		return nil, status.Error(codes.InvalidArgument, "weights must not be empty")
	}
	return &pb.EvaluateResponse{
		Loss:        FakeEvalLoss,
		Accuracy:    FakeEvalAccuracy,
		SampleCount: FakeEvalSampleCount,
	}, nil
}

// Recognize проверяет, что пикселей столько, сколько входов у сети,
// и возвращает одинаковую вероятность для каждого класса.
func (s *Server) Recognize(ctx context.Context, req *pb.RecognizeRequest) (*pb.RecognizeResponse, error) {
	if req == nil {
		return nil, status.Error(codes.InvalidArgument, "request must not be nil")
	}
	if err := ctx.Err(); err != nil {
		return nil, status.FromContextError(err).Err()
	}
	config := req.GetNetworkConfig()
	if err := model.ValidateConfig(config); err != nil {
		return nil, status.Error(codes.InvalidArgument, err.Error())
	}
	if len(req.GetWeights()) == 0 {
		return nil, status.Error(codes.InvalidArgument, "weights must not be empty")
	}
	inputs := int(config.GetLayerSizes()[0])
	if len(req.GetPixels()) != inputs {
		return nil, status.Error(codes.InvalidArgument,
			fmt.Sprintf("pixels: got %d, network expects %d", len(req.GetPixels()), inputs))
	}
	classes := int(config.GetLayerSizes()[len(config.GetLayerSizes())-1])
	probs := make([]float32, classes)
	for i := range probs {
		probs[i] = 1 / float32(classes)
	}
	return &pb.RecognizeResponse{Probabilities: probs}, nil
}
