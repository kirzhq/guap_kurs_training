// Package nodes хранит реестр узлов и их состояние
package nodes

import (
	"errors"
	"strconv"
	"sync"
	"time"
)

// State - описывает текущее состояние в реестре
type State string

const (
	// StateIdle - Узел свободен и не занят расчетом градиентов
	StateIdle State = "idle"
	// StateBusy - Узел занят рассчетом градиентов
	StateBusy State = "busy"
	// StateUnavailable - Узел не отвечает или не выходит на связь
	StateUnavailable State = "unavailable"
)

// Node хранит метаданные и текущие метрики одного воркера
type Node struct {
	ID            string    // ID - выдается при регистрации
	Address       string    // Address -  ключ реестра
	State         State     // State - состояние узла
	LastSeen      time.Time // LastSeen - время последнего ответа узла
	SamplesPerSec float64   // SamplesPerSec - скорость измеряемая в примерах в секунду
	seq           int       // seq неэкспортируемое поле для сортировки узлов
}

// ErrNodeNotFound - нет в реестре адреса воркера
var ErrNodeNotFound = errors.New("node not found")

// Registry - хранение узлов по сетевому адрессу
// безопасен для одновременного использования
type Registry struct {
	mu      sync.RWMutex
	nodes   map[string]*Node
	lastSeq int //последний выданный номер
}

// sortBySeq - сортирует узлы по полю seq, сортирует на месте
func sortBySeq(out []Node) {
	for i := 0; i < len(out); i++ {
		for j := i + 1; j < len(out); j++ {
			if out[i].seq > out[j].seq {
				out[i], out[j] = out[j], out[i]
			}
		}

	}
}

// NewRegistry возвращает указатель на Registry
func NewRegistry() *Registry {
	return &Registry{
		nodes: make(map[string]*Node),
	}
}

// Register регистрирует новый узел по адресу или обновляет существующую запись
// Если address есть то обновляем в нем LastSeen, State
// Если address нет, то выдаем ему номер и увеличиваем счетчик
// возвращаем копию Node
func (r *Registry) Register(address string) Node {
	now := time.Now()

	r.mu.Lock()
	defer r.mu.Unlock()

	found, ok := r.nodes[address]
	if ok {
		found.LastSeen = now
		found.State = StateIdle
		return *found
	}
	r.lastSeq++
	id := strconv.Itoa(r.lastSeq)
	node := Node{
		ID:       id,
		Address:  address,
		State:    StateIdle,
		LastSeen: now,
		seq:      r.lastSeq,
	}
	r.nodes[address] = &node

	return node
}

// Snapshot - сортировка по seq
// Возвращаем отсортированный слайс копий
func (r *Registry) Snapshot() []Node {
	r.mu.RLock()
	out := make([]Node, 0, len(r.nodes))
	defer r.mu.RUnlock()
	for _, node := range r.nodes {
		out = append(out, *node)
	}
	sortBySeq(out)

	return out
}

// Touch - обновляет LastSeen если узел ответил
// возвращает ошибку для адреса которого нет в реестре
// Если узел перешел в состояние недоступного мы его возвращаем в рабочий
// Если узел занят и отвечает на Ping то обновляем время
func (r *Registry) Touch(address string) error {
	now := time.Now()
	r.mu.Lock()
	defer r.mu.Unlock()
	node, ok := r.nodes[address]
	if !ok {
		return ErrNodeNotFound
	}
	if node.State == StateUnavailable {
		node.State = StateIdle
	}
	node.LastSeen = now
	return nil
}

// SetState - записывает  состояние узла
// Возвращает ошибку если такого узла нет ErrNodeNotFound
func (r *Registry) SetState(address string, state State) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	node, ok := r.nodes[address]
	if !ok {
		return ErrNodeNotFound
	}
	node.State = state
	return nil
}

// SetSpeed записывает скорость узла в примерах секунду
// Возвращает ErrNodeNotFound, если адрес не зарегистрирован
func (r *Registry) SetSpeed(address string, samplesPerSec float64) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	node, ok := r.nodes[address]
	if !ok {
		return ErrNodeNotFound
	}
	node.SamplesPerSec = samplesPerSec
	return nil
}

// Available - возвращает отсортированный слайс узлов которые сейчас свободны
func (r *Registry) Available() []Node {
	r.mu.RLock()
	defer r.mu.RUnlock()
	out := make([]Node, 0, len(r.nodes))
	for _, node := range r.nodes {
		if node.State == StateIdle {
			out = append(out, *node)
		}
	}
	sortBySeq(out)
	return out
}

// MarkStale - сверяет текущее время LastSeen с порогом maxtime
// Если узел молчит больше заданного времени то переводим его в StateUnavailable
func (r *Registry) MarkStale(maxTime time.Duration) {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, node := range r.nodes {
		if node.State != StateUnavailable && time.Since(node.LastSeen) > maxTime {
			node.State = StateUnavailable
		}
	}
}
