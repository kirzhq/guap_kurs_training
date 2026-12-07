package trainer

import (
	"errors"
	"reflect"
	"testing"

	"github.com/kirzhq/guap_kurs_training/internal/nodes"
)

func TestSplitBatchNoWorkers(t *testing.T) {
	indicies := []int32{1, 2, 3, 4}
	workers := []nodes.Node{}

	_, err := SplitBatch(indicies, workers)
	if err == nil {
		t.Fatalf("expected error, got nil")
	}
	if !errors.Is(err, ErrNoAvailableWorkers) {
		t.Fatalf("expected ErrNoAvailableWorkers, got %v", err)
	}
}

func TestSplitBatchIndependentSlice(t *testing.T) {
	indicies := []int32{10, 20, 30, 40}
	workers := []nodes.Node{
		{ID: "worker1", Address: "127.0.0.1:5001"},
		{ID: "worker2", Address: "127.0.0.1:5002"},
	}
	chunks, err := SplitBatch(indicies, workers)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(chunks) != 2 {
		t.Fatalf("expected 2 chunks, got %d", len(chunks))
	}

	chunks[0].Indices[0] = 999
	if indicies[0] != 10 {
		t.Fatalf("original indices modified at index 0: got %d, want 10", indicies[0])
	}
}

func TestSpitBatchRemainder(t *testing.T) {
	indicies := []int32{1, 2, 3, 4, 5}
	workers := []nodes.Node{
		{ID: "w1", Address: "127.0.0.1:5001"},
		{ID: "w2", Address: "127.0.0.1:5002"},
	}

	chunks, err := SplitBatch(indicies, workers)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	want := []BatchChunk{
		{WorkerID: "w1", Address: "127.0.0.1:5001", Indices: []int32{1, 2, 3}},
		{WorkerID: "w2", Address: "127.0.0.1:5002", Indices: []int32{4, 5}},
	}

	if !reflect.DeepEqual(chunks, want) {
		t.Fatalf("got chunks %+v, want %+v", chunks, want)
	}
}

func TestSplitBatchMoreWorkersThanIndicies(t *testing.T) {
	indicies := []int32{10, 20}

	workers := []nodes.Node{
		{ID: "worker1", Address: "127.0.0.1:5001"},
		{ID: "worker2", Address: "127.0.0.1:5002"},
		{ID: "worker3", Address: "127.0.0.1:5003"},
		{ID: "worker4", Address: "127.0.0.1:5004"},
	}

	chunks, err := SplitBatch(indicies, workers)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(chunks) != 2 {
		t.Fatalf("expected 2 chunks (remaining workers skipped), got %d: %+v", len(chunks), chunks)
	}
	if chunks[0].WorkerID != "worker1" || len(chunks[0].Indices) != 1 || chunks[0].Indices[0] != 10 {
		t.Fatalf("unexpected first chunk: %+v", chunks[0])
	}

	if chunks[1].WorkerID != "worker2" || len(chunks[1].Indices) != 1 || chunks[1].Indices[0] != 20 {
		t.Fatalf("unexpected second chunk: %+v", chunks[1])
	}
}

func TestSplitBatchPreservesAllIndices(t *testing.T) {
	indices := []int32{10, 20, 30, 40, 50, 60, 70}
	workers := []nodes.Node{
		{ID: "w1", Address: "127.0.0.1:5001"},
		{ID: "w2", Address: "127.0.0.1:5002"},
		{ID: "w3", Address: "127.0.0.1:5003"},
	}

	chunks, err := SplitBatch(indices, workers)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	var got []int32
	for _, chunk := range chunks {
		got = append(got, chunk.Indices...)
	}

	if !reflect.DeepEqual(got, indices) {
		t.Fatalf("got indices %v, want %v", got, indices)
	}
}

func TestSplitBatchEmptyIndices(t *testing.T) {
	indices := []int32{}
	workers := []nodes.Node{
		{ID: "w1", Address: "127.0.0.1:5001"},
	}

	chunks, err := SplitBatch(indices, workers)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(chunks) != 0 {
		t.Fatalf("expected empty chunks, got %+v", chunks)
	}
}

func TestSplitBatchEvenDistribution(t *testing.T) {
	indices := []int32{1, 2, 3, 4, 5, 6}
	workers := []nodes.Node{
		{ID: "w1", Address: "127.0.0.1:5001"},
		{ID: "w2", Address: "127.0.0.1:5002"},
		{ID: "w3", Address: "127.0.0.1:5003"},
	}

	chunks, err := SplitBatch(indices, workers)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	want := []BatchChunk{
		{WorkerID: "w1", Address: "127.0.0.1:5001", Indices: []int32{1, 2}},
		{WorkerID: "w2", Address: "127.0.0.1:5002", Indices: []int32{3, 4}},
		{WorkerID: "w3", Address: "127.0.0.1:5003", Indices: []int32{5, 6}},
	}

	if !reflect.DeepEqual(chunks, want) {
		t.Fatalf("got %+v, want %+v", chunks, want)
	}
}

func TestSplitBatch_SingleWorker(t *testing.T) {
	indices := []int32{10, 20, 30, 40}
	workers := []nodes.Node{
		{ID: "w1", Address: "127.0.0.1:5001"},
	}

	chunks, err := SplitBatch(indices, workers)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(chunks) != 1 {
		t.Fatalf("expected 1 chunk, got %d: %+v", len(chunks), chunks)
	}

	want := []int32{10, 20, 30, 40}
	if len(chunks[0].Indices) != len(want) {
		t.Fatalf("expected %d indices, got %d", len(want), len(chunks[0].Indices))
	}
	for i := range want {
		if chunks[0].Indices[i] != want[i] {
			t.Fatalf("at index %d: got %d, want %d", i, chunks[0].Indices[i], want[i])
		}
	}
}
