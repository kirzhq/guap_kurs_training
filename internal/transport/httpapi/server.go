package httpapi

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strconv"
	"time"

	"go.uber.org/zap"

	"github.com/kirzhq/guap_kurs_training/internal/experiment"
	"github.com/kirzhq/guap_kurs_training/internal/nodes"
)

const maxBodyBytes = 1 << 20 // 1 МБ хватает и на параметры, и на 784 пикселя

// Server обрабатывает запросы панели управления.
type Server struct {
	mgr *experiment.Manager
	reg *nodes.Registry
	hub *Hub
	log *zap.Logger
}

// ErrNilDependency возвращается из NewServer, если чего-то не передали.
var ErrNilDependency = errors.New("httpapi: nil dependency")

// NewServer создаёт сервер API.
func NewServer(mgr *experiment.Manager, reg *nodes.Registry, hub *Hub, log *zap.Logger) (*Server, error) {
	if mgr == nil || reg == nil || hub == nil || log == nil {
		return nil, ErrNilDependency
	}
	return &Server{mgr: mgr, reg: reg, hub: hub, log: log}, nil
}

// Handler возвращает маршруты API с CORS и логированием.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /api/v1/experiments", s.createExperiment)
	mux.HandleFunc("GET /api/v1/experiments", s.listExperiments)
	mux.HandleFunc("GET /api/v1/experiments/{id}", s.getExperiment)
	mux.HandleFunc("DELETE /api/v1/experiments/{id}", s.deleteExperiment)
	mux.HandleFunc("POST /api/v1/experiments/{id}/start", s.action(s.mgr.Start))
	mux.HandleFunc("POST /api/v1/experiments/{id}/pause", s.action(s.mgr.Pause))
	mux.HandleFunc("POST /api/v1/experiments/{id}/resume", s.action(s.mgr.Resume))
	mux.HandleFunc("POST /api/v1/experiments/{id}/stop", s.action(s.mgr.Stop))
	mux.HandleFunc("GET /api/v1/experiments/{id}/metrics", s.getMetrics)
	mux.HandleFunc("POST /api/v1/experiments/{id}/recognize", s.recognize)
	mux.HandleFunc("GET /api/v1/nodes", s.listNodes)
	mux.Handle("GET /api/v1/ws", s.hub)
	return s.logRequests(cors(mux))
}

func (s *Server) createExperiment(w http.ResponseWriter, r *http.Request) {
	var p experiment.Params
	if err := decodeJSON(w, r, &p); err != nil {
		writeError(w, http.StatusBadRequest, "invalid_json", err.Error())
		return
	}
	exp, err := s.mgr.Create(p)
	if err != nil {
		s.writeManagerError(w, err)
		return
	}
	writeJSON(w, http.StatusCreated, exp)
}

func (s *Server) listExperiments(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, s.mgr.List())
}

func (s *Server) getExperiment(w http.ResponseWriter, r *http.Request) {
	id, ok := pathID(w, r)
	if !ok {
		return
	}
	exp, err := s.mgr.Get(id)
	if err != nil {
		s.writeManagerError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, exp)
}

func (s *Server) deleteExperiment(w http.ResponseWriter, r *http.Request) {
	id, ok := pathID(w, r)
	if !ok {
		return
	}
	if err := s.mgr.Delete(id); err != nil {
		s.writeManagerError(w, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

// action оборачивает start / pause / resume / stop: все они берут id и отвечают 202.
func (s *Server) action(do func(id int64) error) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		id, ok := pathID(w, r)
		if !ok {
			return
		}
		if err := do(id); err != nil {
			s.writeManagerError(w, err)
			return
		}
		exp, err := s.mgr.Get(id)
		if err != nil {
			s.writeManagerError(w, err)
			return
		}
		writeJSON(w, http.StatusAccepted, exp)
	}
}

func (s *Server) getMetrics(w http.ResponseWriter, r *http.Request) {
	id, ok := pathID(w, r)
	if !ok {
		return
	}
	metrics, err := s.mgr.Metrics(id)
	if err != nil {
		s.writeManagerError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, metrics)
}

type recognizeRequest struct {
	Pixels []float32 `json:"pixels"`
}

type recognizeResponse struct {
	Digit         int       `json:"digit"`
	Probabilities []float32 `json:"probabilities"`
}

func (s *Server) recognize(w http.ResponseWriter, r *http.Request) {
	id, ok := pathID(w, r)
	if !ok {
		return
	}
	var req recognizeRequest
	if err := decodeJSON(w, r, &req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid_json", err.Error())
		return
	}
	for _, p := range req.Pixels {
		if p < 0 || p > 1 {
			writeError(w, http.StatusBadRequest, "invalid_params", "pixels must be in [0, 1]")
			return
		}
	}
	digit, probs, err := s.mgr.Recognize(r.Context(), id, req.Pixels)
	if err != nil {
		s.writeManagerError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, recognizeResponse{Digit: digit, Probabilities: probs})
}

// NodeView — узел, как его видит панель.
type NodeView struct {
	ID            string    `json:"id"`
	Address       string    `json:"address"`
	State         string    `json:"state"`
	SamplesPerSec float64   `json:"samples_per_sec"`
	LastSeen      time.Time `json:"last_seen"`
}

// NodesMessage — сообщение WebSocket со списком узлов.
type NodesMessage struct {
	Type  string     `json:"type"` // "nodes"
	Nodes []NodeView `json:"nodes"`
}

func (s *Server) nodeViews() []NodeView {
	snapshot := s.reg.Snapshot()
	out := make([]NodeView, 0, len(snapshot))
	for _, n := range snapshot {
		out = append(out, NodeView{
			ID:            n.ID,
			Address:       n.Address,
			State:         string(n.State),
			SamplesPerSec: n.SamplesPerSec,
			LastSeen:      n.LastSeen.UTC(),
		})
	}
	return out
}

func (s *Server) listNodes(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, s.nodeViews())
}

// BroadcastNodes раз в interval рассылает список узлов всем клиентам WebSocket,
// пока не отменят ctx. Запускать в отдельной горутине.
func (s *Server) BroadcastNodes(ctx context.Context, interval time.Duration) {
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			if s.hub.Clients() > 0 {
				s.hub.Publish(NodesMessage{Type: "nodes", Nodes: s.nodeViews()})
			}
		}
	}
}

// writeManagerError переводит ошибку менеджера в HTTP-код по таблице из описания API.
func (s *Server) writeManagerError(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, experiment.ErrInvalidParams):
		writeError(w, http.StatusBadRequest, "invalid_params", err.Error())
	case errors.Is(err, experiment.ErrNotFound):
		writeError(w, http.StatusNotFound, "not_found", err.Error())
	case errors.Is(err, experiment.ErrConflict):
		writeError(w, http.StatusConflict, "conflict", err.Error())
	case errors.Is(err, experiment.ErrNoNodes):
		writeError(w, http.StatusServiceUnavailable, "not_enough_nodes", err.Error())
	case errors.Is(err, context.Canceled):
		// Клиент ушёл, не дождавшись ответа: отвечать некому.
	default:
		s.log.Error("request failed", zap.Error(err))
		writeError(w, http.StatusInternalServerError, "internal", "internal error")
	}
}

type errorBody struct {
	Error errorDetail `json:"error"`
}

type errorDetail struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

func writeError(w http.ResponseWriter, status int, code, message string) {
	writeJSON(w, status, errorBody{Error: errorDetail{Code: code, Message: message}})
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

// decodeJSON читает тело запроса. Неизвестные поля — ошибка: так опечатка в имени поля
// не превратится молча в нулевое значение.
func decodeJSON(w http.ResponseWriter, r *http.Request, v any) error {
	r.Body = http.MaxBytesReader(w, r.Body, maxBodyBytes)
	dec := json.NewDecoder(r.Body)
	dec.DisallowUnknownFields()
	if err := dec.Decode(v); err != nil {
		return fmt.Errorf("bad request body: %w", err)
	}
	return nil
}

// pathID достаёт {id} из пути. При ошибке сам отвечает 400 и возвращает false.
func pathID(w http.ResponseWriter, r *http.Request) (int64, bool) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil || id <= 0 {
		writeError(w, http.StatusBadRequest, "invalid_id", "id must be a positive integer")
		return 0, false
	}
	return id, true
}

// cors разрешает запросы с любого адреса: панель в разработке живёт на своём порту.
func cors(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		h := w.Header()
		h.Set("Access-Control-Allow-Origin", "*")
		h.Set("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
		h.Set("Access-Control-Allow-Headers", "Content-Type")
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		next.ServeHTTP(w, r)
	})
}

// statusRecorder запоминает код ответа для лога.
type statusRecorder struct {
	http.ResponseWriter
	status int
}

func (r *statusRecorder) WriteHeader(code int) {
	r.status = code
	r.ResponseWriter.WriteHeader(code)
}

// Unwrap нужен, чтобы WebSocket мог получить исходное соединение (http.ResponseController).
func (r *statusRecorder) Unwrap() http.ResponseWriter {
	return r.ResponseWriter
}

func (s *Server) logRequests(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/v1/ws" {
			// WebSocket живёт долго, его логирует Hub.
			next.ServeHTTP(w, r)
			return
		}
		started := time.Now()
		rec := &statusRecorder{ResponseWriter: w, status: http.StatusOK}
		next.ServeHTTP(rec, r)
		s.log.Debug("http request",
			zap.String("method", r.Method),
			zap.String("path", r.URL.Path),
			zap.Int("status", rec.status),
			zap.Duration("duration", time.Since(started)))
	})
}
