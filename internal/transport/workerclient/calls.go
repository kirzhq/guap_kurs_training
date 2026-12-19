package workerclient

import (
	"context"
	"fmt"

	"github.com/kirzhq/guap_kurs_training/pb"
)

// ComputeGradients просит узел addr посчитать градиенты на своей части батча.
func (p *Pool) ComputeGradients(ctx context.Context, addr string, req *pb.ComputeGradientsRequest) (*pb.ComputeGradientsResponse, error) {
	conn, err := p.conn(addr)
	if err != nil {
		return nil, err
	}
	comp, err := pb.NewWorkerClient(conn).ComputeGradients(ctx, req)
	if err != nil {
		return nil, fmt.Errorf("compute gradients on %s: %w", addr, err)
	}
	return comp, nil

}

// Evaluate просит узел addr посчитать loss и accuracy на тестовой выборке.
func (p *Pool) Evaluate(ctx context.Context, addr string, req *pb.EvaluateRequest) (*pb.EvaluateResponse, error) {
	connect, err := p.conn(addr)
	if err != nil {
		return nil, err
	}
	resp, err := pb.NewWorkerClient(connect).Evaluate(ctx, req)
	if err != nil {
		return nil, fmt.Errorf("evaluate on %s: %w", addr, err)
	}
	return resp, nil
}

// Recognize просит узел addr распознать цифру по пикселям картинки 28x28.
func (p *Pool) Recognize(ctx context.Context, addr string, req *pb.RecognizeRequest) (*pb.RecognizeResponse, error) {
	connect, err := p.conn(addr)
	if err != nil {
		return nil, err
	}
	resp, err := pb.NewWorkerClient(connect).Recognize(ctx, req)
	if err != nil {
		return nil, fmt.Errorf("recognize on %s: %w", addr, err)
	}
	return resp, nil
}
