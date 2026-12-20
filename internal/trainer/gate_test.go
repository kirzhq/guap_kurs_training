package trainer

import (
	"context"
	"errors"
	"testing"
	"time"
)

func TestGateNotPausedDoesNotBlock(t *testing.T) {
	g := NewGate()
	if err := g.Wait(context.Background()); err != nil {
		t.Fatalf("Wait: %v", err)
	}
}

func TestGatePauseResume(t *testing.T) {
	g := NewGate()
	g.Pause()
	g.Pause() // повторная пауза ничего не ломает
	if !g.Paused() {
		t.Fatal("Paused() = false after Pause")
	}

	done := make(chan error, 1)
	go func() { done <- g.Wait(context.Background()) }()

	select {
	case <-done:
		t.Fatal("Wait returned while paused")
	case <-time.After(30 * time.Millisecond):
	}

	g.Resume()
	g.Resume() // повторный Resume не паникует на закрытом канале
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("Wait: %v", err)
		}
	case <-time.After(time.Second):
		t.Fatal("Wait did not return after Resume")
	}
	if g.Paused() {
		t.Fatal("Paused() = true after Resume")
	}
}

func TestGateWaitCanceled(t *testing.T) {
	g := NewGate()
	g.Pause()
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := g.Wait(ctx); !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
}
