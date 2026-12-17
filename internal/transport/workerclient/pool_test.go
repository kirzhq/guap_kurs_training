package workerclient

import (
	"errors"
	"net"
	"testing"
	"time"

	"github.com/kirzhq/guap_kurs_training/internal/fakeworker"
	"github.com/kirzhq/guap_kurs_training/pb"
	"google.golang.org/grpc"
)

// startWorker поднимает настоящий gRPC-сервер с фейковым узлом
// на свободном порту и возвращает его адрес. Сервер останавливается в конце теста.
func startWorker(t *testing.T) string {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	srv := grpc.NewServer()
	pb.RegisterWorkerServer(srv, fakeworker.NewServer(0))
	go func() {
		_ = srv.Serve(lis)
	}()
	t.Cleanup(srv.Stop)
	return lis.Addr().String()
}

// unusedAddr возвращает адрес, на котором никто не слушает:
// занимает свободный порт и сразу его освобождает.
func unusedAddr(t *testing.T) string {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	addr := lis.Addr().String()
	if err := lis.Close(); err != nil {
		t.Fatalf("close listener: %v", err)
	}
	return addr
}

// newTestPool создаёт пул с таймаутом в секунду и закрывает его в конце теста.
func newTestPool(t *testing.T) *Pool {
	t.Helper()
	p, err := NewPool(time.Second)
	if err != nil {
		t.Fatalf("NewPool returned error: %v", err)
	}
	t.Cleanup(func() {
		if err := p.Close(); err != nil {
			t.Errorf("Close returned error: %v", err)
		}
	})
	return p
}
func TestNewPoolInvalidTimeout(t *testing.T) {
	for _, timeout := range []time.Duration{0, -time.Second} {
		p, err := NewPool(timeout)
		if !errors.Is(err, ErrInvalidTimeout) {
			t.Errorf("NewPool(%v): err = %v, want %v", timeout, err, ErrInvalidTimeout)
		}
		if p != nil {
			t.Errorf("NewPool(%v) returned a pool, want nil", timeout)
		}
	}
}

func TestPingAliveWorker(t *testing.T) {
	addr := startWorker(t)
	p := newTestPool(t)

	if err := p.Ping(t.Context(), addr); err != nil {
		t.Fatalf("Ping(%s) returned error: %v", addr, err)
	}
}

func TestPingNoWorker(t *testing.T) {
	addr := unusedAddr(t)
	p := newTestPool(t)

	if err := p.Ping(t.Context(), addr); err == nil {
		t.Fatalf("Ping(%s) returned nil, want error: nobody listens there", addr)
	}
}

// TestPingReusesConnection: два пинга одного адреса — одно соединение в пуле.
func TestPingReusesConnection(t *testing.T) {
	addr := startWorker(t)
	p := newTestPool(t)

	for i := range 2 {
		if err := p.Ping(t.Context(), addr); err != nil {
			t.Fatalf("Ping #%d returned error: %v", i+1, err)
		}
	}

	p.mu.Lock()
	n := len(p.conns)
	p.mu.Unlock()
	if n != 1 {
		t.Errorf("pool has %d connections, want 1", n)
	}
}

// TestClose: Close закрывает соединения и очищает пул.
func TestClose(t *testing.T) {
	addr := startWorker(t)
	p := newTestPool(t)

	if err := p.Ping(t.Context(), addr); err != nil {
		t.Fatalf("Ping returned error: %v", err)
	}
	if err := p.Close(); err != nil {
		t.Fatalf("Close returned error: %v", err)
	}

	p.mu.Lock()
	n := len(p.conns)
	p.mu.Unlock()
	if n != 0 {
		t.Errorf("pool has %d connections after Close, want 0", n)
	}
}
