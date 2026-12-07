package trainer

import (
	"errors"

	"github.com/kirzhq/guap_kurs_training/internal/nodes"
)

type BatchChunk struct {
	WorkerID string
	Address  string
	Indices  []int32
}

var ErrNoAvailableWorkers = errors.New("no available workers")

func SplitBatch(indices []int32, workers []nodes.Node) ([]BatchChunk, error) {
	if len(workers) == 0 {
		return nil, ErrNoAvailableWorkers
	}
	base := len(indices) / len(workers)
	rem := len(indices) % len(workers)
	start := 0
	chunks := make([]BatchChunk, 0, len(workers))

	for i, w := range workers {
		size := base
		if i < rem {
			size++
		}
		if size == 0 {
			continue
		}
		end := start + size
		part := append([]int32(nil), indices[start:end]...)

		chunks = append(chunks, BatchChunk{
			WorkerID: w.ID,
			Address:  w.Address,
			Indices:  part,
		})
		start = end
	}
	return chunks, nil
}
