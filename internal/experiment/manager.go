package experiment

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
	"time"

	"go.uber.org/zap"

	"github.com/kirzhq/guap_kurs_training/internal/model"
	"github.com/kirzhq/guap_kurs_training/internal/nodes"
	"github.com/kirzhq/guap_kurs_training/internal/trainer"
	"github.com/kirzhq/guap_kurs_training/pb"
)

// Runner обучает сеть
type Runner interface {
	Run(ctx context.Context, cfg trainer.Config, hooks trainer.Hooks) (*model.Weights, error)
}

// Recognizer просит узел распознать цифру
type Recognizer interface {
	Recognize(ctx context.Context, addr string, req *pb.RecognizeRequest) (*pb.RecognizeResponse, error)
}

// Publisher рассылает события в панель (WebSocket). nil-значение не допускается,
// для тестов и запуска без панели есть NopPublisher.
type Publisher interface {
	Publish(msg any)
}

// NopPublisher никуда ничего не отправляет.
type NopPublisher struct{}

func (NopPublisher) Publish(any) {}

type StepMessage struct {
	Type          string    `json:"type"` // "step_metrics"
	ExperimentID  int64     `json:"experiment_id"`
	Epoch         int       `json:"epoch"`
	Step          int       `json:"step"`
	Loss          float32   `json:"loss"`
	SamplesPerSec float64   `json:"samples_per_sec"`
	Time          time.Time `json:"time"`
}

type EpochMessage struct {
	Type         string `json:"type"` // "epoch_metrics"
	ExperimentID int64  `json:"experiment_id"`
	MetricPoint
}

type StatusMessage struct {
	Type         string `json:"type"` // "experiment_status"
	ExperimentID int64  `json:"experiment_id"`
	Status       Status `json:"status"`
	Error        string `json:"error,omitempty"`
}

// Settings — настройки менеджера.
type Settings struct {
	TrainSize        int           // размер обучающей выборки
	RecognizeTimeout time.Duration // сколько ждать ответа узла на Recognize
	StepPublishEvery time.Duration
}

// record — эксперимент вместе с тем, что панели напрямую не показывается.
type record struct {
	exp           Experiment
	metrics       []MetricPoint
	weights       *model.Weights     // есть после остановки или завершения; по ним распознаётся цифра
	cancel        context.CancelFunc // отменяет обучение; nil, если не запущен
	gate          *trainer.Gate
	stopRequested bool
	lastPublished time.Time
}

// Manager хранит эксперименты в памяти и запускает обучение.
// Одновременно идёт не больше одного эксперимента. Методы безопасны для вызова из нескольких горутин.
type Manager struct {
	runner     Runner
	recognizer Recognizer
	reg        *nodes.Registry
	pub        Publisher
	settings   Settings
	log        *zap.Logger

	mu          sync.Mutex
	experiments map[int64]*record
	nextID      int64
	activeID    int64 // 0 — ничего не идёт
	running     sync.WaitGroup
}

// ErrInvalidManagerConfig возвращается из NewManager при неверных аргументах.
var ErrInvalidManagerConfig = errors.New("invalid manager config")

// NewManager создаёт пустой менеджер.
func NewManager(runner Runner, recognizer Recognizer, reg *nodes.Registry, pub Publisher, settings Settings, log *zap.Logger) (*Manager, error) {
	switch {
	case runner == nil, recognizer == nil, reg == nil, pub == nil, log == nil:
		return nil, fmt.Errorf("nil dependency: %w", ErrInvalidManagerConfig)
	case settings.TrainSize <= 0:
		return nil, fmt.Errorf("train size must be positive: %w", ErrInvalidManagerConfig)
	case settings.RecognizeTimeout <= 0:
		return nil, fmt.Errorf("recognize timeout must be positive: %w", ErrInvalidManagerConfig)
	}
	return &Manager{
		runner:      runner,
		recognizer:  recognizer,
		reg:         reg,
		pub:         pub,
		settings:    settings,
		log:         log,
		experiments: make(map[int64]*record),
		nextID:      1,
	}, nil
}

// Create проверяет параметры и сохраняет эксперимент в статусе created.
func (m *Manager) Create(p Params) (Experiment, error) {
	if err := p.Validate(); err != nil {
		return Experiment{}, err
	}
	if err := p.trainerConfig(1, m.settings.TrainSize).Validate(); err != nil {
		return Experiment{}, fmt.Errorf("%w: %w", ErrInvalidParams, err)
	}
	p.LayerSizes = slices.Clone(p.LayerSizes)

	m.mu.Lock()
	defer m.mu.Unlock()
	id := m.nextID
	m.nextID++
	rec := &record{exp: Experiment{
		ID:        id,
		Params:    p,
		Status:    StatusCreated,
		CreatedAt: time.Now().UTC(),
	}}
	m.experiments[id] = rec
	return rec.exp, nil
}

// List возвращает все эксперименты по возрастанию id.
func (m *Manager) List() []Experiment {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([]Experiment, 0, len(m.experiments))
	for _, rec := range m.experiments {
		out = append(out, rec.exp)
	}
	slices.SortFunc(out, func(a, b Experiment) int { return int(a.ID - b.ID) })
	return out
}

// Get возвращает эксперимент по id.
func (m *Manager) Get(id int64) (Experiment, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	rec, err := m.find(id)
	if err != nil {
		return Experiment{}, err
	}
	return rec.exp, nil
}

// Delete удаляет эксперимент. Идущий или стоящий на паузе удалить нельзя.
func (m *Manager) Delete(id int64) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	rec, err := m.find(id)
	if err != nil {
		return err
	}
	if rec.exp.Status == StatusRunning || rec.exp.Status == StatusPaused {
		return fmt.Errorf("%w: experiment %d is %s, stop it first", ErrConflict, id, rec.exp.Status)
	}
	delete(m.experiments, id)
	return nil
}

// Metrics возвращает копию истории метрик.
func (m *Manager) Metrics(id int64) ([]MetricPoint, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	rec, err := m.find(id)
	if err != nil {
		return nil, err
	}
	return slices.Clone(rec.metrics), nil
}

// Start запускает обучение в отдельной горутине и сразу возвращается.
func (m *Manager) Start(id int64) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	rec, err := m.find(id)
	if err != nil {
		return err
	}
	if m.activeID != 0 {
		return fmt.Errorf("%w: experiment %d is already running", ErrConflict, m.activeID)
	}
	if rec.exp.Status != StatusCreated {
		return fmt.Errorf("%w: experiment %d is %s, only created can be started", ErrConflict, id, rec.exp.Status)
	}
	if available := len(m.reg.Available()); available < rec.exp.Workers {
		return fmt.Errorf("%w: need %d, available %d", ErrNoNodes, rec.exp.Workers, available)
	}

	ctx, cancel := context.WithCancel(context.Background())
	rec.cancel = cancel
	rec.gate = trainer.NewGate()
	now := time.Now().UTC()
	rec.exp.StartedAt = &now
	m.activeID = id
	m.setStatus(rec, StatusRunning, "")

	cfg := rec.exp.trainerConfig(id, m.settings.TrainSize)
	hooks := m.hooks(rec)
	m.running.Go(func() {
		m.train(ctx, rec, cfg, hooks)
	})
	return nil
}

// Pause ставит обучение на паузу после текущего шага.
func (m *Manager) Pause(id int64) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	rec, err := m.find(id)
	if err != nil {
		return err
	}
	if rec.exp.Status != StatusRunning {
		return fmt.Errorf("%w: experiment %d is %s, not running", ErrConflict, id, rec.exp.Status)
	}
	rec.gate.Pause()
	m.setStatus(rec, StatusPaused, "")
	return nil
}

// Resume продолжает обучение с тех же весов.
func (m *Manager) Resume(id int64) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	rec, err := m.find(id)
	if err != nil {
		return err
	}
	if rec.exp.Status != StatusPaused {
		return fmt.Errorf("%w: experiment %d is %s, not paused", ErrConflict, id, rec.exp.Status)
	}
	rec.gate.Resume()
	m.setStatus(rec, StatusRunning, "")
	return nil
}

// Stop останавливает обучение. Статус станет stopped, когда горутина обучения завершится
// (после текущего шага); веса на этот момент сохранятся.
func (m *Manager) Stop(id int64) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	rec, err := m.find(id)
	if err != nil {
		return err
	}
	if rec.exp.Status != StatusRunning && rec.exp.Status != StatusPaused {
		return fmt.Errorf("%w: experiment %d is %s, not running or paused", ErrConflict, id, rec.exp.Status)
	}
	rec.stopRequested = true
	rec.cancel()
	return nil
}

// Close останавливает идущий эксперимент и ждёт, пока горутина обучения завершится.
// Вызывать при остановке координатора, до закрытия пула соединений.
func (m *Manager) Close() {
	m.mu.Lock()
	if rec, ok := m.experiments[m.activeID]; ok && rec.cancel != nil {
		rec.stopRequested = true
		rec.cancel()
	}
	m.mu.Unlock()
	m.running.Wait()
}

// Recognize распознаёт цифру весами остановленного или завершённого эксперимента.
// Возвращает цифру с наибольшей вероятностью и все вероятности.
func (m *Manager) Recognize(ctx context.Context, id int64, pixels []float32) (int, []float32, error) {
	m.mu.Lock()
	rec, err := m.find(id)
	if err != nil {
		m.mu.Unlock()
		return 0, nil, err
	}
	status, weights, params := rec.exp.Status, rec.weights, rec.exp.Params
	m.mu.Unlock()

	if (status != StatusStopped && status != StatusFinished) || weights == nil {
		return 0, nil, fmt.Errorf("%w: experiment %d has no trained weights (status %s)", ErrConflict, id, status)
	}
	if len(pixels) != int(params.LayerSizes[0]) {
		return 0, nil, fmt.Errorf("%w: pixels: got %d, want %d", ErrInvalidParams, len(pixels), params.LayerSizes[0])
	}
	available := m.reg.Available()
	if len(available) == 0 {
		return 0, nil, fmt.Errorf("%w: no available nodes", ErrNoNodes)
	}

	req := &pb.RecognizeRequest{
		NetworkConfig: &pb.NetworkConfig{LayerSizes: params.LayerSizes, Activation: activations[params.Activation]},
		Weights:       model.WeightsToProto(weights),
		Pixels:        pixels,
	}
	var errs []error
	for _, node := range available {
		callCtx, cancel := context.WithTimeout(ctx, m.settings.RecognizeTimeout)
		resp, err := m.recognizer.Recognize(callCtx, node.Address, req)
		cancel()
		if err == nil {
			probs := resp.GetProbabilities()
			if len(probs) == 0 {
				errs = append(errs, fmt.Errorf("%s: empty probabilities", node.Address))
				continue
			}
			return argmax(probs), probs, nil
		}
		if ctx.Err() != nil {
			return 0, nil, ctx.Err()
		}
		errs = append(errs, err)
	}
	return 0, nil, fmt.Errorf("%w: all nodes failed: %w", ErrNoNodes, errors.Join(errs...))
}

// train — горутина обучения. По завершении выставляет итоговый статус.
func (m *Manager) train(ctx context.Context, rec *record, cfg trainer.Config, hooks trainer.Hooks) {
	weights, err := m.runner.Run(ctx, cfg, hooks)

	m.mu.Lock()
	defer m.mu.Unlock()
	rec.cancel()
	rec.cancel = nil
	if weights != nil {
		rec.weights = weights
	}
	now := time.Now().UTC()
	rec.exp.FinishedAt = &now
	m.activeID = 0

	switch {
	case err == nil:
		m.setStatus(rec, StatusFinished, "")
	case rec.stopRequested && errors.Is(err, context.Canceled):
		m.setStatus(rec, StatusStopped, "")
	default:
		m.log.Error("training failed", zap.Int64("experiment", rec.exp.ID), zap.Error(err))
		m.setStatus(rec, StatusFailed, err.Error())
	}
}

// hooks собирает колбэки тренера, которые пишут метрики в record и рассылают события.
func (m *Manager) hooks(rec *record) trainer.Hooks {
	id := rec.exp.ID
	return trainer.Hooks{
		Pause: rec.gate,
		OnStep: func(s trainer.StepMetric) {
			point := MetricPoint{
				Epoch: s.Epoch,
				Step:  s.Step,
				Loss:  s.Loss,
				Time:  time.Now().UTC(),
			}
			if seconds := s.Duration.Seconds(); seconds > 0 {
				point.SamplesPerSec = float64(s.Samples) / seconds
			}

			m.mu.Lock()
			rec.metrics = append(rec.metrics, point)
			rec.exp.CurrentEpoch = s.Epoch
			rec.exp.CurrentStep = s.Step
			publish := m.settings.StepPublishEvery <= 0 || point.Time.Sub(rec.lastPublished) >= m.settings.StepPublishEvery
			if publish {
				rec.lastPublished = point.Time
			}
			m.mu.Unlock()

			if publish {
				m.pub.Publish(StepMessage{
					Type:          "step_metrics",
					ExperimentID:  id,
					Epoch:         point.Epoch,
					Step:          point.Step,
					Loss:          point.Loss,
					SamplesPerSec: point.SamplesPerSec,
					Time:          point.Time,
				})
			}
		},
		OnEval: func(e trainer.EvalMetric) {
			m.mu.Lock()
			if len(rec.metrics) == 0 {
				m.mu.Unlock()
				return
			}
			last := &rec.metrics[len(rec.metrics)-1]
			last.TestLoss = &e.Loss
			last.TestAccuracy = &e.Accuracy
			point := *last
			m.mu.Unlock()

			m.pub.Publish(EpochMessage{Type: "epoch_metrics", ExperimentID: id, MetricPoint: point})
		},
		OnWeights: func(w *model.Weights) {
			m.mu.Lock()
			rec.weights = w
			m.mu.Unlock()
		},
	}
}

// setStatus меняет статус и сообщает об этом в панель. Вызывать под m.mu.
func (m *Manager) setStatus(rec *record, status Status, errText string) {
	rec.exp.Status = status
	rec.exp.Error = errText
	m.pub.Publish(StatusMessage{Type: "experiment_status", ExperimentID: rec.exp.ID, Status: status, Error: errText})
}

// find ищет эксперимент. Вызывать под m.mu.
func (m *Manager) find(id int64) (*record, error) {
	rec, ok := m.experiments[id]
	if !ok {
		return nil, fmt.Errorf("%w: %d", ErrNotFound, id)
	}
	return rec, nil
}

func argmax(values []float32) int {
	best := 0
	for i, v := range values {
		if v > values[best] {
			best = i
		}
	}
	return best
}
