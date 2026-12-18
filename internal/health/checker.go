package health

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"

	"go.uber.org/zap"

	"github.com/kirzhq/guap_kurs_training/internal/nodes"
)

// Pinger проверяет, отвечает ли воркер по адресу.
type Pinger interface {
	Ping(ctx context.Context, addr string) error
}

// ErrInvalidConfig возвращается из NewChecker при неверных аргументах.
var ErrInvalidConfig = errors.New("invalid checker config")

// Checker раз в interval пингует все узлы реестра.
// Ответивший узел получает свежий LastSeen,
// а узел, который молчит дольше maxSilence, переводится в StateUnavailable.
type Checker struct {
	reg        *nodes.Registry
	pinger     Pinger
	interval   time.Duration
	maxSilence time.Duration
	log        *zap.Logger
}

// NewChecker создаёт Checker.
// maxSilence должен быть больше interval, иначе живой узел
// будет помечаться недоступным между двумя проверками.
func NewChecker(reg *nodes.Registry, pinger Pinger, interval, maxSilence time.Duration, log *zap.Logger) (*Checker, error) {
	switch {
	case reg == nil:
		return nil, fmt.Errorf("registry is nil: %w", ErrInvalidConfig)
	case pinger == nil:
		return nil, fmt.Errorf("pinger is nil: %w", ErrInvalidConfig)
	case log == nil:
		return nil, fmt.Errorf("logger is nil: %w", ErrInvalidConfig)
	case interval <= 0:
		return nil, fmt.Errorf("interval must be positive, got %s: %w", interval, ErrInvalidConfig)
	case maxSilence <= interval:
		return nil, fmt.Errorf("maxSilence %s must be greater than interval %s: %w", maxSilence, interval, ErrInvalidConfig)
	}
	return &Checker{
		reg:        reg,
		pinger:     pinger,
		interval:   interval,
		maxSilence: maxSilence,
		log:        log,
	}, nil
}

// Run делает первую проверку сразу, дальше раз в interval.
// Блокируется до отмены ctx и возвращает ctx.Err().
func (c *Checker) Run(ctx context.Context) error {
	ticker := time.NewTicker(c.interval)
	defer ticker.Stop()

	c.checkOnce(ctx)
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-ticker.C:
			c.checkOnce(ctx)
		}
	}
}

// checkOnce параллельно пингует все узлы, обновляет LastSeen ответившим,
// затем помечает молчащих недоступными и логирует смену состояний.
func (c *Checker) checkOnce(ctx context.Context) {
	before := c.reg.Snapshot()

	var wg sync.WaitGroup
	for _, node := range before {
		wg.Go(func() {
			if err := c.pinger.Ping(ctx, node.Address); err != nil {
				return
			}
			if err := c.reg.Touch(node.Address); err != nil {
				c.log.Warn("touch node failed",
					zap.String("address", node.Address),
					zap.Error(err))
			}
		})
	}
	wg.Wait()
	c.reg.MarkStale(c.maxSilence)

	c.logTransitions(before, c.reg.Snapshot())
}

// logTransitions логирует только переходы в Unavailable и обратно.
// Узлы, которых не было в before (зарегистрировались во время проверки), пропускаются.
func (c *Checker) logTransitions(before, after []nodes.Node) {
	prevState := make(map[string]nodes.State, len(before))
	for _, node := range before {
		prevState[node.Address] = node.State
	}

	for _, node := range after {
		prev, ok := prevState[node.Address]
		if !ok || prev == node.State {
			continue
		}
		switch {
		case node.State == nodes.StateUnavailable:
			c.log.Warn("node unavailable",
				zap.String("id", node.ID),
				zap.String("address", node.Address),
				zap.String("previous_state", string(prev)),
				zap.Duration("silence", time.Since(node.LastSeen)))
		case prev == nodes.StateUnavailable:
			c.log.Info("node is back",
				zap.String("id", node.ID),
				zap.String("address", node.Address))
		}
	}
}
