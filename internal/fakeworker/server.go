package fakeworker

import (
	"context"
	"time"

	"github.com/kirzhq/guap_kurs_training/internal/model"
	"github.com/kirzhq/guap_kurs_training/pb"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

type Server struct {
	pb.UnimplementedWorkerServer
	delay time.Duration
}

func NewServer(delay time.Duration) *Server {
	return &Server{
		delay: time.Duration(delay),
	}
}

var _ pb.WorkerServer = (*Server)(nil)

func (s *Server) Ping(
	_ context.Context,
	_ *pb.PingRequest,
) (*pb.PingResponse, error) {
	return &pb.PingResponse{}, nil
}

func (s *Server) ComputeGradients(
	ctx context.Context,
	req *pb.ComputeGradientsRequest,
) (*pb.ComputeGradientsResponse, error) {
	if req == nil {
		return nil, status.Error(codes.InvalidArgument, "request must not be nil")
	}
	if err := ctx.Err(); err != nil {
		return nil, status.FromContextError(err).Err()
	}
	if len(req.SampleIndices) == 0 {
		return nil, status.Error(codes.InvalidArgument, "sample_indices must not be empty")
	}
	if len(req.Weights) == 0 {
		return nil, status.Error(codes.InvalidArgument, "weights must not be empty")
	}
	if err := model.ValidateConfig(req.NetworkConfig); err != nil {
		return nil, status.Error(codes.InvalidArgument, err.Error())
	}
	if req.Step < 0 {
		return nil, status.Error(codes.InvalidArgument, "Step must be non-negative")
	}

	weights := req.Weights

	select {
	case <-ctx.Done():
		return nil, status.FromContextError(ctx.Err()).Err()
	case <-time.After(s.delay):

	}
	grads := make([]*pb.Tensor, 0, len(weights))
	for _, v := range weights {
		newShape := make([]int32, len(v.Shape))
		copy(newShape, v.Shape)
		newData := make([]float32, len(v.Data))
		tensor := &pb.Tensor{
			Name:  v.Name,
			Shape: newShape,
			Data:  newData,
		}
		grads = append(grads, tensor)
	}
	loss := 1 / (float32(req.Step) + 1)
	return &pb.ComputeGradientsResponse{
		Gradients:   grads,
		Loss:        loss,
		SampleCount: int32(len(req.SampleIndices)),
	}, nil
}
