package grpcapi

import (
	"errors"
	"testing"

	"github.com/kirzhq/guap_kurs_training/internal/nodes"
	"github.com/kirzhq/guap_kurs_training/pb"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

func newTestServer(t *testing.T) (*Server, *nodes.Registry) {
	t.Helper()
	reg := nodes.NewRegistry()
	serv, err := NewServer(reg)
	if err != nil {
		t.Fatalf("NewServer returned error = %v", err)
	}
	return serv, reg
}

func TestNewServerNilRegistry(t *testing.T) {
	serv, err := NewServer(nil)
	if !errors.Is(err, ErrNilRegistry) {
		t.Fatalf("err = %v, want = %v", err, ErrNilRegistry)
	}
	if serv != nil {
		t.Fatalf("server = %v, want nil", serv)
	}
}

func TestRegisterNode(t *testing.T) {
	serv, reg := newTestServer(t)
	resp, err := serv.RegisterNode(t.Context(), &pb.RegisterNodeRequest{
		Address: "   worker1:50051   ",
	})
	if err != nil {
		t.Fatalf("RegisterNode returned error: %v", err)
	}
	if resp.NodeId == "" {
		t.Fatal("NodeId is empty")
	}
	snap := reg.Snapshot()
	if len(snap) != 1 {
		t.Fatalf("got %d nodes, want 1", len(snap))
	}
	node := snap[0]
	if node.ID != resp.NodeId {
		t.Errorf("node ID = %q, want %q", node.ID, resp.NodeId)
	}
	if node.Address != "worker1:50051" {
		t.Errorf("node address = %q, want %q", node.Address, "worker1:50051")
	}
}

// TestRegisterNodeSameAddress: повторная регистрация того же адреса
//
//	возвращает прежний ID и не создаёт второй узел
func TestRegisterNodeSameAddress(t *testing.T) {
	serv, reg := newTestServer(t)

	first, err := serv.RegisterNode(t.Context(), &pb.RegisterNodeRequest{Address: "worker1:50051"})
	if err != nil {
		t.Fatalf("first RegisterNode returned error: %v", err)
	}
	second, err := serv.RegisterNode(t.Context(), &pb.RegisterNodeRequest{Address: "  worker1:50051 "})
	if err != nil {
		t.Fatalf("second RegisterNode returned error: %v", err)
	}

	if second.NodeId != first.NodeId {
		t.Errorf("second NodeId = %q, want %q (same as first)", second.NodeId, first.NodeId)
	}
	if snap := reg.Snapshot(); len(snap) != 1 {
		t.Errorf("got %d nodes, want 1", len(snap))
	}
}

// TestRegisterNodeDifferentAddresses: разные адреса — разные узлы с разными ID
func TestRegisterNodeDifferentAddresses(t *testing.T) {
	serv, reg := newTestServer(t)

	first, err := serv.RegisterNode(t.Context(), &pb.RegisterNodeRequest{Address: "worker1:50051"})
	if err != nil {
		t.Fatalf("first RegisterNode returned error: %v", err)
	}
	second, err := serv.RegisterNode(t.Context(), &pb.RegisterNodeRequest{Address: "worker2:50051"})
	if err != nil {
		t.Fatalf("second RegisterNode returned error: %v", err)
	}

	if first.NodeId == second.NodeId {
		t.Errorf("both nodes got NodeId %q, want different IDs", first.NodeId)
	}
	if snap := reg.Snapshot(); len(snap) != 2 {
		t.Errorf("got %d nodes, want 2", len(snap))
	}
}

// TestRegisterNodeInvalidInput: неверный запрос даёт InvalidArgument,
// и в реестр ничего не попадает
func TestRegisterNodeInvalidInput(t *testing.T) {
	tests := []struct {
		name string
		req  *pb.RegisterNodeRequest
	}{
		{name: "nil request", req: nil},
		{name: "empty address", req: &pb.RegisterNodeRequest{Address: ""}},
		{name: "spaces only", req: &pb.RegisterNodeRequest{Address: "   "}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			serv, reg := newTestServer(t)

			resp, err := serv.RegisterNode(t.Context(), tt.req)
			if got := status.Code(err); got != codes.InvalidArgument {
				t.Errorf("code = %v, want %v (err: %v)", got, codes.InvalidArgument, err)
			}
			if resp != nil {
				t.Errorf("got response %v, want nil", resp)
			}
			if snap := reg.Snapshot(); len(snap) != 0 {
				t.Errorf("registry has %d nodes, want 0", len(snap))
			}
		})
	}
}
