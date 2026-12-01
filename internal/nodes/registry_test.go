package nodes

import (
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"
)

func TestRegister(t *testing.T) {
	reg := NewRegistry()

	n1 := reg.Register("10.0.0.1:8080")
	if n1.ID != "1" || n1.Address != "10.0.0.1:8080" || n1.State != StateIdle || n1.LastSeen.IsZero() {
		t.Fatalf("unexpected first node: %+v", n1)
	}

	n2 := reg.Register("10.0.0.2:8080")
	if n2.ID != "2" {
		t.Fatalf("expected second node ID \"2\", got %q", n2.ID)
	}

	if err := reg.SetSpeed("10.0.0.1:8080", 340.5); err != nil {
		t.Fatalf("SetSpeed failed: %v", err)
	}
	if err := reg.SetState("10.0.0.1:8080", StateBusy); err != nil {
		t.Fatalf("SetState failed: %v", err)
	}

	time.Sleep(5 * time.Millisecond)

	re1 := reg.Register("10.0.0.1:8080")
	if re1.ID != n1.ID {
		t.Fatalf("expected ID %q on re-register, got %q", n1.ID, re1.ID)
	}
	if re1.State != StateIdle {
		t.Fatalf("expected state %q after re-register, got %q", StateIdle, re1.State)
	}
	if !re1.LastSeen.After(n1.LastSeen) {
		t.Fatalf("expected LastSeen to advance: initial=%v, after=%v", n1.LastSeen, re1.LastSeen)
	}
	if re1.SamplesPerSec != 340.5 {
		t.Fatalf("expected SamplesPerSec 340.5 to remain, got %v", re1.SamplesPerSec)
	}

	snap := reg.Snapshot()
	if len(snap) != 2 || snap[0].Address != "10.0.0.1:8080" || snap[1].Address != "10.0.0.2:8080" {
		t.Fatalf("unexpected snapshot order after re-register: %+v", snap)
	}
}

func TestSnapshotEmptyAndImmutability(t *testing.T) {
	reg := NewRegistry()

	if snap := reg.Snapshot(); len(snap) != 0 {
		t.Fatalf("expected empty snapshot on empty registry, got %d", len(snap))
	}

	reg.Register("n1")
	reg.Register("n2")

	snap := reg.Snapshot()
	snap[0].State = StateUnavailable
	snap[0].SamplesPerSec = 9999

	again := reg.Snapshot()
	if again[0].State != StateIdle || again[0].SamplesPerSec != 0 {
		t.Fatalf("mutating snapshot slice affected registry state: %+v", again[0])
	}
}

func TestTouch(t *testing.T) {
	reg := NewRegistry()

	if err := reg.Touch("unknown:8080"); !errors.Is(err, ErrNodeNotFound) {
		t.Fatalf("expected ErrNodeNotFound for unknown node, got %v", err)
	}

	reg.Register("worker-unavail")
	if err := reg.SetState("worker-unavail", StateUnavailable); err != nil {
		t.Fatalf("SetState unavailbale failed, %v", err)
	}

	snapshotafterUnaivable := reg.Snapshot()
	if snapshotafterUnaivable[0].State != StateUnavailable {
		t.Fatalf("expected StateUnavailable after Touch, got %q", snapshotafterUnaivable[0].State)
	}
	prevUnaivableSeen := snapshotafterUnaivable[0].LastSeen

	time.Sleep(5 * time.Millisecond)
	if err := reg.Touch("worker-unavail"); err != nil {
		t.Fatalf("Touch failed for unavailable node: %v", err)
	}

	snapAfterUnaival := reg.Snapshot()
	if snapAfterUnaival[0].State != StateIdle {
		t.Fatalf("expected StateIdle after Touch, got %q", snapAfterUnaival[0].State)
	}
	update := snapAfterUnaival[0].LastSeen.After(prevUnaivableSeen)
	if !update {
		t.Fatalf("expected LastSeen to update after Touch: before=%v, after=%v", prevUnaivableSeen, snapAfterUnaival[0].LastSeen)
	}

	reg.Register("worker-busy")
	if err := reg.SetState("worker-busy", StateBusy); err != nil {
		t.Fatalf("SetState busy failed: %v", err)
	}

	snapBeforeBusy := reg.Snapshot()
	if snapBeforeBusy[1].State != StateBusy {
		t.Fatalf("expected StateBusy before Touch, got %q", snapBeforeBusy[1].State)
	}

	prevBusySeen := snapBeforeBusy[1].LastSeen

	time.Sleep(5 * time.Millisecond)
	if err := reg.Touch("worker-busy"); err != nil {
		t.Fatalf("Touch failed for busy node: %v", err)
	}

	snapAfterBusy := reg.Snapshot()
	if snapAfterBusy[1].State != StateBusy {
		t.Fatalf("expected StateBusy to remain after Touch, got %q", snapAfterBusy[1].State)
	}
	if !snapAfterBusy[1].LastSeen.After(prevBusySeen) {
		t.Fatalf("expected LastSeen to update for busy node: before=%v, after=%v", prevBusySeen, snapAfterBusy[1].LastSeen)
	}
}

func TestSetState(t *testing.T) {
	reg := NewRegistry()

	if err := reg.SetState("unknown", StateBusy); !errors.Is(err, ErrNodeNotFound) {
		t.Fatalf("expected ErrNodeNotFound for unknown node, got %v", err)
	}

	reg.Register("worker-1")

	if err := reg.SetState("worker-1", StateIdle); err != nil {
		t.Fatalf("SetState to StateIdle failed: %v", err)
	}
	snapIdle := reg.Snapshot()
	if snapIdle[0].State != StateIdle {
		t.Fatalf("expected state %q, got %q", StateIdle, snapIdle[0].State)
	}

	if err := reg.SetState("worker-1", StateBusy); err != nil {
		t.Fatalf("SetState to StateBusy failed: %v", err)
	}
	snapBusy := reg.Snapshot()
	if snapBusy[0].State != StateBusy {
		t.Fatalf("expected state %q, got %q", StateBusy, snapBusy[0].State)
	}

	if err := reg.SetState("worker-1", StateUnavailable); err != nil {
		t.Fatalf("SetState to StateUnavailable failed: %v", err)
	}
	snapUnavail := reg.Snapshot()
	if snapUnavail[0].State != StateUnavailable {
		t.Fatalf("expected state %q, got %q", StateUnavailable, snapUnavail[0].State)
	}
}

func TestSetSpeed(t *testing.T) {
	reg := NewRegistry()

	if err := reg.SetSpeed("unknown", 100); !errors.Is(err, ErrNodeNotFound) {
		t.Fatalf("expected ErrNodeNotFound for unknown node, got %v", err)
	}

	reg.Register("w1")
	if err := reg.SetSpeed("w1", 512.75); err != nil {
		t.Fatalf("SetSpeed failed: %v", err)
	}

	node := reg.Snapshot()[0]
	if node.SamplesPerSec != 512.75 {
		t.Fatalf("expected speed 512.75, got %v", node.SamplesPerSec)
	}

	if err := reg.SetSpeed("w1", 120.5); err != nil {
		t.Fatalf("SetSpeed overwrite failed: %v", err)
	}

	updated := reg.Snapshot()[0]
	if updated.SamplesPerSec != 120.5 {
		t.Fatalf("expected updated speed 120.5, got %v", updated.SamplesPerSec)
	}
}

func TestAvailable(t *testing.T) {
	reg := NewRegistry()

	if available := reg.Available(); len(available) != 0 {
		t.Fatalf("expected empty slice, got %d nodes", len(available))
	}

	reg.Register("worker-1")
	reg.Register("worker-2")
	reg.Register("worker-3")

	if err := reg.SetState("worker-2", StateBusy); err != nil {
		t.Fatal(err)
	}

	if err := reg.SetState("worker-3", StateUnavailable); err != nil {
		t.Fatal(err)
	}

	available := reg.Available()

	if len(available) != 1 {
		t.Fatalf("expected 1 available node, got %d", len(available))
	}

	if available[0].Address != "worker-1" {
		t.Fatalf("expected worker-1, got %q", available[0].Address)
	}

	available[0].State = StateBusy

	again := reg.Available()
	if again[0].State != StateIdle {
		t.Fatalf("modifying Available result affected registry")
	}
}

func TestMarkStale(t *testing.T) {
	reg := NewRegistry()

	reg.Register("worker-stale")
	reg.Register("worker-fresh")
	reg.Register("worker-unavailable")

	reg.SetState("worker-fresh", StateBusy)
	reg.SetState("worker-unavailable", StateUnavailable)

	reg.mu.Lock()
	reg.nodes["worker-stale"].LastSeen = time.Now().Add(-time.Hour)
	reg.nodes["worker-unavailable"].LastSeen = time.Now().Add(-2 * time.Hour)
	reg.mu.Unlock()

	reg.MarkStale(30 * time.Minute)

	snapshot := reg.Snapshot()

	if snapshot[0].State != StateUnavailable {
		t.Fatalf("expected stale worker to be unavailable, got %q", snapshot[0].State)
	}

	if snapshot[1].State != StateBusy {
		t.Fatalf("expected fresh worker to remain busy, got %q", snapshot[1].State)
	}

	if snapshot[2].State != StateUnavailable {
		t.Fatalf("expected unavailable worker to remain unavailable, got %q", snapshot[2].State)
	}
}
func TestRegisterConcurrentSomeAddress(t *testing.T) {
	reg := NewRegistry()
	var wg sync.WaitGroup

	const gorutins = 20

	result := make([]Node, gorutins)

	for i := 0; i < gorutins; i++ {
		idx := i
		wg.Go(func() {
			result[idx] = reg.Register("10.0.0.8080")
		})
	}
	wg.Wait()

	wantID := result[0].ID

	if wantID == "" {
		t.Fatalf("expented non-empty id")
	}

	for i, node := range result {
		switch {
		case node.ID != wantID:
			t.Fatalf("results[%d]: expected ID %q, got %q", i, wantID, node.ID)
		case node.State != StateIdle:
			t.Fatalf("results[%d]: expected state %q, got %q", i, StateIdle, node.State)
		case node.LastSeen.IsZero():
			t.Fatalf("results[%d]: expected non-zero LastSeen", i)
		}
	}

	if snap := reg.Snapshot(); len(snap) != 1 {
		t.Fatalf("expected 1 registered node, got %d", len(snap))
	}
}

func TestRegisterConcurrentDifferentAddresses(t *testing.T) {
	reg := NewRegistry()
	var wg sync.WaitGroup

	const goroutines = 20

	result := make([]Node, goroutines)

	for i := 0; i < goroutines; i++ {
		idx := i

		wg.Go(func() {
			address := fmt.Sprintf("10.0.0.%d:8080", idx+1)
			result[idx] = reg.Register(address)
		})
	}

	wg.Wait()

	ids := make(map[string]bool)

	for i, node := range result {
		if node.ID == "" {
			t.Fatalf("result[%d]: expected non-empty ID", i)
		}

		if ids[node.ID] {
			t.Fatalf("duplicate ID: %q", node.ID)
		}

		ids[node.ID] = true

		if node.State != StateIdle {
			t.Fatalf("result[%d]: expected StateIdle, got %q", i, node.State)
		}

		if node.LastSeen.IsZero() {
			t.Fatalf("result[%d]: expected non-zero LastSeen", i)
		}
	}

	if len(reg.Snapshot()) != goroutines {
		t.Fatalf("expected %d registered nodes, got %d", goroutines, len(reg.Snapshot()))
	}
}
