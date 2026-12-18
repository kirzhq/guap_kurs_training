package health

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/kirzhq/guap_kurs_training/internal/nodes"
)

// Интервалы для тестов checkOnce: interval в них не используется,
// а maxSilence достаточно большой, чтобы Touch -> MarkStale
// не успел его превысить даже на медленной машине с -race.
const (
	testInterval   = 10 * time.Millisecond
	testMaxSilence = 50 * time.Millisecond
	// staleWait — сколько ждать, чтобы LastSeen гарантированно устарел.
	staleWait = 2 * testMaxSilence
)

var errPingFailed = errors.New("ping failed")

// fakePinger отвечает успехом всем адресам, кроме помеченных как dead,
// и считает вызовы. Ping вызывается из нескольких горутин, поэтому мьютекс.
type fakePinger struct {
	mu    sync.Mutex
	dead  map[string]bool
	calls map[string]int
}

func newFakePinger() *fakePinger {
	return &fakePinger{
		dead:  make(map[string]bool),
		calls: make(map[string]int),
	}
}

func (p *fakePinger) Ping(_ context.Context, addr string) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.calls[addr]++
	if p.dead[addr] {
		return errPingFailed
	}
	return nil
}

func (p *fakePinger) setDead(addr string, dead bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.dead[addr] = dead
}

func (p *fakePinger) callCount(addr string) int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.calls[addr]
}

func (p *fakePinger) totalCalls() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	total := 0
	for _, n := range p.calls {
		total += n
	}
	return total
}

// newTestChecker собирает Checker с пустым реестром, fakePinger
// и логгером, который складывает записи в память для проверки.
func newTestChecker(t *testing.T, interval, maxSilence time.Duration) (*Checker, *nodes.Registry, *fakePinger, *observer.ObservedLogs) {
	t.Helper()
	core, logs := observer.New(zapcore.DebugLevel)
	reg := nodes.NewRegistry()
	pinger := newFakePinger()
	c, err := NewChecker(reg, pinger, interval, maxSilence, zap.New(core))
	if err != nil {
		t.Fatalf("NewChecker: %v", err)
	}
	return c, reg, pinger, logs
}

// findNode возвращает узел по адресу из снимка реестра.
func findNode(t *testing.T, reg *nodes.Registry, addr string) nodes.Node {
	t.Helper()
	for _, node := range reg.Snapshot() {
		if node.Address == addr {
			return node
		}
	}
	t.Fatalf("node %s not found in registry", addr)
	return nodes.Node{}
}

func TestNewCheckerInvalidConfig(t *testing.T) {
	reg := nodes.NewRegistry()
	pinger := newFakePinger()
	log := zap.NewNop()

	tests := []struct {
		name       string
		reg        *nodes.Registry
		pinger     Pinger
		interval   time.Duration
		maxSilence time.Duration
		log        *zap.Logger
	}{
		{"nil registry", nil, pinger, time.Second, 3 * time.Second, log},
		{"nil pinger", reg, nil, time.Second, 3 * time.Second, log},
		{"nil logger", reg, pinger, time.Second, 3 * time.Second, nil},
		{"zero interval", reg, pinger, 0, 3 * time.Second, log},
		{"negative interval", reg, pinger, -time.Second, 3 * time.Second, log},
		{"maxSilence equal interval", reg, pinger, time.Second, time.Second, log},
		{"maxSilence less than interval", reg, pinger, 2 * time.Second, time.Second, log},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c, err := NewChecker(tt.reg, tt.pinger, tt.interval, tt.maxSilence, tt.log)
			if !errors.Is(err, ErrInvalidConfig) {
				t.Fatalf("err = %v, want ErrInvalidConfig", err)
			}
			if c != nil {
				t.Fatalf("checker = %v, want nil", c)
			}
		})
	}
}

func TestNewCheckerValid(t *testing.T) {
	c, err := NewChecker(nodes.NewRegistry(), newFakePinger(), 2*time.Second, 6*time.Second, zap.NewNop())
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if c == nil {
		t.Fatal("checker is nil")
	}
}

func TestCheckOnceEmptyRegistry(t *testing.T) {
	c, _, pinger, logs := newTestChecker(t, testInterval, testMaxSilence)

	c.checkOnce(context.Background())

	if n := pinger.totalCalls(); n != 0 {
		t.Fatalf("ping calls = %d, want 0", n)
	}
	if n := logs.Len(); n != 0 {
		t.Fatalf("log entries = %d, want 0", n)
	}
}

func TestCheckOncePingsEveryNode(t *testing.T) {
	c, reg, pinger, _ := newTestChecker(t, testInterval, testMaxSilence)
	addrs := []string{"w1:50051", "w2:50051", "w3:50051"}
	for _, addr := range addrs {
		reg.Register(addr)
	}

	c.checkOnce(context.Background())

	for _, addr := range addrs {
		if n := pinger.callCount(addr); n != 1 {
			t.Fatalf("ping calls for %s = %d, want 1", addr, n)
		}
	}
}

func TestCheckOnceAliveNodeTouched(t *testing.T) {
	c, reg, _, logs := newTestChecker(t, testInterval, testMaxSilence)
	reg.Register("w1:50051")
	old := findNode(t, reg, "w1:50051").LastSeen

	// Без Touch узел за это время стал бы устаревшим.
	time.Sleep(staleWait)
	c.checkOnce(context.Background())

	node := findNode(t, reg, "w1:50051")
	if node.State != nodes.StateIdle {
		t.Fatalf("state = %s, want %s", node.State, nodes.StateIdle)
	}
	if !node.LastSeen.After(old) {
		t.Fatalf("LastSeen was not updated: old %v, new %v", old, node.LastSeen)
	}
	if n := logs.Len(); n != 0 {
		t.Fatalf("log entries = %d, want 0", n)
	}
}

func TestCheckOnceDeadNodeWithinMaxSilence(t *testing.T) {
	c, reg, pinger, logs := newTestChecker(t, testInterval, testMaxSilence)
	reg.Register("w1:50051")
	pinger.setDead("w1:50051", true)

	// Один неудачный пинг сразу после регистрации — ещё не повод
	// считать узел недоступным.
	c.checkOnce(context.Background())

	if state := findNode(t, reg, "w1:50051").State; state != nodes.StateIdle {
		t.Fatalf("state = %s, want %s", state, nodes.StateIdle)
	}
	if n := logs.Len(); n != 0 {
		t.Fatalf("log entries = %d, want 0", n)
	}
}

func TestCheckOnceDeadNodeMarkedUnavailable(t *testing.T) {
	tests := []struct {
		name      string
		prevState nodes.State
	}{
		{"idle", nodes.StateIdle},
		{"busy", nodes.StateBusy},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c, reg, pinger, logs := newTestChecker(t, testInterval, testMaxSilence)
			reg.Register("w1:50051")
			if err := reg.SetState("w1:50051", tt.prevState); err != nil {
				t.Fatalf("SetState: %v", err)
			}
			pinger.setDead("w1:50051", true)

			time.Sleep(staleWait)
			c.checkOnce(context.Background())

			if state := findNode(t, reg, "w1:50051").State; state != nodes.StateUnavailable {
				t.Fatalf("state = %s, want %s", state, nodes.StateUnavailable)
			}
			warns := logs.FilterMessage("node unavailable").All()
			if len(warns) != 1 {
				t.Fatalf("'node unavailable' entries = %d, want 1", len(warns))
			}
			entry := warns[0]
			if entry.Level != zapcore.WarnLevel {
				t.Fatalf("level = %s, want warn", entry.Level)
			}
			fields := entry.ContextMap()
			if fields["address"] != "w1:50051" {
				t.Fatalf("address field = %v, want w1:50051", fields["address"])
			}
			if fields["previous_state"] != string(tt.prevState) {
				t.Fatalf("previous_state field = %v, want %s", fields["previous_state"], tt.prevState)
			}
		})
	}
}

func TestCheckOnceNodeComesBack(t *testing.T) {
	c, reg, pinger, logs := newTestChecker(t, testInterval, testMaxSilence)
	reg.Register("w1:50051")

	pinger.setDead("w1:50051", true)
	time.Sleep(staleWait)
	c.checkOnce(context.Background())
	if state := findNode(t, reg, "w1:50051").State; state != nodes.StateUnavailable {
		t.Fatalf("precondition: state = %s, want %s", state, nodes.StateUnavailable)
	}

	pinger.setDead("w1:50051", false)
	c.checkOnce(context.Background())

	if state := findNode(t, reg, "w1:50051").State; state != nodes.StateIdle {
		t.Fatalf("state = %s, want %s", state, nodes.StateIdle)
	}
	backs := logs.FilterMessage("node is back").All()
	if len(backs) != 1 {
		t.Fatalf("'node is back' entries = %d, want 1", len(backs))
	}
	if backs[0].Level != zapcore.InfoLevel {
		t.Fatalf("level = %s, want info", backs[0].Level)
	}
	// Всего две записи: упал и вернулся. Повторных Warn быть не должно.
	if n := logs.Len(); n != 2 {
		t.Fatalf("log entries = %d, want 2", n)
	}
}

func TestCheckOnceUnavailableNodeLoggedOnce(t *testing.T) {
	c, reg, pinger, logs := newTestChecker(t, testInterval, testMaxSilence)
	reg.Register("w1:50051")
	pinger.setDead("w1:50051", true)

	time.Sleep(staleWait)
	c.checkOnce(context.Background())
	c.checkOnce(context.Background())
	c.checkOnce(context.Background())

	if n := logs.FilterMessage("node unavailable").Len(); n != 1 {
		t.Fatalf("'node unavailable' entries = %d, want 1", n)
	}
}

func TestCheckOnceBusyAliveNodeStaysBusy(t *testing.T) {
	c, reg, _, logs := newTestChecker(t, testInterval, testMaxSilence)
	reg.Register("w1:50051")
	if err := reg.SetState("w1:50051", nodes.StateBusy); err != nil {
		t.Fatalf("SetState: %v", err)
	}

	time.Sleep(staleWait)
	c.checkOnce(context.Background())

	if state := findNode(t, reg, "w1:50051").State; state != nodes.StateBusy {
		t.Fatalf("state = %s, want %s", state, nodes.StateBusy)
	}
	if n := logs.Len(); n != 0 {
		t.Fatalf("log entries = %d, want 0", n)
	}
}

func TestLogTransitions(t *testing.T) {
	node := func(state nodes.State) nodes.Node {
		return nodes.Node{ID: "1", Address: "w1:50051", State: state, LastSeen: time.Now()}
	}

	tests := []struct {
		name      string
		before    []nodes.Node
		after     []nodes.Node
		wantMsg   string // пусто — записей быть не должно
		wantLevel zapcore.Level
	}{
		{"idle to unavailable", []nodes.Node{node(nodes.StateIdle)}, []nodes.Node{node(nodes.StateUnavailable)}, "node unavailable", zapcore.WarnLevel},
		{"busy to unavailable", []nodes.Node{node(nodes.StateBusy)}, []nodes.Node{node(nodes.StateUnavailable)}, "node unavailable", zapcore.WarnLevel},
		{"unavailable to idle", []nodes.Node{node(nodes.StateUnavailable)}, []nodes.Node{node(nodes.StateIdle)}, "node is back", zapcore.InfoLevel},
		{"idle to busy", []nodes.Node{node(nodes.StateIdle)}, []nodes.Node{node(nodes.StateBusy)}, "", 0},
		{"busy to idle", []nodes.Node{node(nodes.StateBusy)}, []nodes.Node{node(nodes.StateIdle)}, "", 0},
		{"unchanged", []nodes.Node{node(nodes.StateIdle)}, []nodes.Node{node(nodes.StateIdle)}, "", 0},
		{"new node", nil, []nodes.Node{node(nodes.StateIdle)}, "", 0},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c, _, _, logs := newTestChecker(t, testInterval, testMaxSilence)

			c.logTransitions(tt.before, tt.after)

			entries := logs.All()
			if tt.wantMsg == "" {
				if len(entries) != 0 {
					t.Fatalf("log entries = %d, want 0 (first: %q)", len(entries), entries[0].Message)
				}
				return
			}
			if len(entries) != 1 {
				t.Fatalf("log entries = %d, want 1", len(entries))
			}
			if entries[0].Message != tt.wantMsg {
				t.Fatalf("message = %q, want %q", entries[0].Message, tt.wantMsg)
			}
			if entries[0].Level != tt.wantLevel {
				t.Fatalf("level = %s, want %s", entries[0].Level, tt.wantLevel)
			}
		})
	}
}

func TestRunChecksImmediatelyAndStopsOnCancel(t *testing.T) {
	// Интервал час: если пинг случится, то только от первой проверки до цикла.
	c, reg, pinger, _ := newTestChecker(t, time.Hour, 2*time.Hour)
	reg.Register("w1:50051")

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- c.Run(ctx) }()

	deadline := time.Now().Add(time.Second)
	for pinger.callCount("w1:50051") == 0 {
		if time.Now().After(deadline) {
			t.Fatal("Run did not check nodes before the first tick")
		}
		time.Sleep(time.Millisecond)
	}

	cancel()
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("Run returned %v, want context.Canceled", err)
		}
	case <-time.After(time.Second):
		t.Fatal("Run did not return after cancel")
	}
}

func TestRunChecksOnEveryTick(t *testing.T) {
	c, reg, pinger, _ := newTestChecker(t, testInterval, testMaxSilence)
	reg.Register("w1:50051")

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- c.Run(ctx) }()

	// Первая проверка + минимум две по тикеру.
	deadline := time.Now().Add(time.Second)
	for pinger.callCount("w1:50051") < 3 {
		if time.Now().After(deadline) {
			t.Fatalf("ping calls = %d after 1s, want at least 3", pinger.callCount("w1:50051"))
		}
		time.Sleep(time.Millisecond)
	}

	cancel()
	if err := <-done; !errors.Is(err, context.Canceled) {
		t.Fatalf("Run returned %v, want context.Canceled", err)
	}
}
