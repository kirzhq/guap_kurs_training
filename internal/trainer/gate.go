package trainer

import (
	"context"
	"sync"
)

// Gate ставит обучение на паузу между шагами.
// Pause и Resume можно вызывать из любой горутины,
// Wait вызывает горутина обучения перед каждым шагом.
type Gate struct {
	mu     sync.Mutex
	paused bool
	resume chan struct{} // закрывается в Resume; пока пауза, Wait ждёт на нём
}

// NewGate создаёт Gate без паузы.
func NewGate() *Gate {
	return &Gate{}
}

// Pause ставит паузу. Текущий шаг доделается, следующий не начнётся.
func (g *Gate) Pause() {
	g.mu.Lock()
	defer g.mu.Unlock()
	if !g.paused {
		g.paused = true
		g.resume = make(chan struct{})
	}
}

// Resume снимает паузу и будит Wait.
func (g *Gate) Resume() {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.paused {
		g.paused = false
		close(g.resume)
	}
}

// Paused сообщает, стоит ли пауза.
func (g *Gate) Paused() bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.paused
}

// Wait сразу возвращает nil, если паузы нет.
// Иначе ждёт Resume или отмены ctx; при отмене возвращает ctx.Err().
func (g *Gate) Wait(ctx context.Context) error {
	g.mu.Lock()
	if !g.paused {
		g.mu.Unlock()
		return nil
	}
	resume := g.resume
	g.mu.Unlock()

	select {
	case <-resume:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}
