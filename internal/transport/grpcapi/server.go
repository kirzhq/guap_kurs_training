package grpcapi

import (
	"context"
	"errors"
	"strings"

	"github.com/kirzhq/guap_kurs_training/internal/nodes"
	"github.com/kirzhq/guap_kurs_training/pb"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

// Server обрабатывает gRPC-вызовы сервиса Coordinator.
// Сам состояние не хранит: все узлы лежат в реестре, переданном в NewServer.
type Server struct {
	pb.UnimplementedCoordinatorServer
	reg *nodes.Registry
}

// ErrNilRegistry возвращается из NewServer, если реестр не передан.
var ErrNilRegistry = errors.New("registry must not be nil")

// NewServer создаёт обработчик, который регистрирует узлы в reg.
// Реестр создаётся снаружи, чтобы им пользовались и другие части координатора.
// Возвращает ErrNilRegistry, если reg равен nil.
func NewServer(reg *nodes.Registry) (*Server, error) {
	if reg == nil {
		return nil, ErrNilRegistry
	}
	return &Server{
		reg: reg,
	}, nil
}

var _ pb.CoordinatorServer = (*Server)(nil)

// RegisterNode регистрирует узел по адресу из запроса и возвращает его идентификатор.
// Пробелы по краям адреса обрезаются. Повторная регистрация того же адреса
// возвращает прежний идентификатор и снова делает узел свободным.
// Возвращает InvalidArgument, если запрос nil или адрес пустой.
func (s *Server) RegisterNode(ctx context.Context, req *pb.RegisterNodeRequest) (*pb.RegisterNodeResponse, error) {
	if req == nil {
		return nil, status.Error(codes.InvalidArgument, "request must not be nil")
	}
	addr := strings.TrimSpace(req.Address)
	if addr == "" {
		return nil, status.Error(codes.InvalidArgument, "addrees must not be empty")
	}
	node := s.reg.Register(addr)
	return &pb.RegisterNodeResponse{
		NodeId: node.ID,
	}, nil
}
