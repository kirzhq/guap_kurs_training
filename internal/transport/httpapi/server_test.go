package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"go.uber.org/zap"
	"google.golang.org/grpc"

	"github.com/kirzhq/guap_kurs_training/internal/experiment"
	"github.com/kirzhq/guap_kurs_training/internal/fakeworker"
	"github.com/kirzhq/guap_kurs_training/internal/nodes"
	"github.com/kirzhq/guap_kurs_training/internal/trainer"
	"github.com/kirzhq/guap_kurs_training/internal/transport/workerclient"
	"github.com/kirzhq/guap_kurs_training/pb"
)

// testAPI — весь координатор без gRPC-сервера: реестр, пул, тренер, менеджер, HTTP.
// Узлы — настоящие fake-воркеры по gRPC.
type testAPI struct {
	srv *httptest.Server
	reg *nodes.Registry
	api *Server
}

func newTestAPI(t *testing.T, workers int) testAPI {
	t.Helper()
	log := zap.NewNop()
	reg := nodes.NewRegistry()
	for range workers {
		reg.Register(startFakeWorker(t, 0))
	}
	pool, err := workerclient.NewPool(time.Second)
	if err != nil {
		t.Fatalf("NewPool: %v", err)
	}
	tr, err := trainer.NewTrainer(reg, pool, trainer.Settings{
		CallTimeout: time.Second, EvalTimeout: time.Second, MaxRounds: 3, RetryDelay: 10 * time.Millisecond,
	}, log)
	if err != nil {
		t.Fatalf("NewTrainer: %v", err)
	}
	hub := NewHub(log)
	mgr, err := experiment.NewManager(tr, pool, reg, hub, experiment.Settings{TrainSize: 200, RecognizeTimeout: time.Second}, log)
	if err != nil {
		t.Fatalf("NewManager: %v", err)
	}
	api, err := NewServer(mgr, reg, hub, log)
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	srv := httptest.NewServer(api.Handler())
	// Порядок как в main: сначала HTTP и клиенты, потом обучение, последним пул.
	t.Cleanup(func() {
		hub.CloseAll()
		srv.Close()
		mgr.Close()
		_ = pool.Close()
	})
	return testAPI{srv: srv, reg: reg, api: api}
}

func startFakeWorker(t *testing.T, delay time.Duration) string {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	srv := grpc.NewServer()
	pb.RegisterWorkerServer(srv, fakeworker.NewServer(delay))
	go func() { _ = srv.Serve(lis) }()
	t.Cleanup(srv.Stop)
	return lis.Addr().String()
}

const validBody = `{"name":"adam-16","layer_sizes":[784,16,10],"activation":"relu","optimizer":"adam",
"learning_rate":0.001,"batch_size":50,"epochs":2,"workers":2}`

// do отправляет запрос и раскладывает JSON-ответ в out (если out не nil).
func (a testAPI) do(t *testing.T, method, path, body string, out any) int {
	t.Helper()
	req, err := http.NewRequest(method, a.srv.URL+path, strings.NewReader(body))
	if err != nil {
		t.Fatalf("new request: %v", err)
	}
	if body != "" {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("%s %s: %v", method, path, err)
	}
	defer resp.Body.Close()
	if out != nil {
		if err := json.NewDecoder(resp.Body).Decode(out); err != nil {
			t.Fatalf("%s %s: decode: %v", method, path, err)
		}
	}
	return resp.StatusCode
}

type apiError struct {
	Error struct {
		Code    string `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
}

func (a testAPI) create(t *testing.T) experiment.Experiment {
	t.Helper()
	var exp experiment.Experiment
	if code := a.do(t, "POST", "/api/v1/experiments", validBody, &exp); code != http.StatusCreated {
		t.Fatalf("create: status %d", code)
	}
	return exp
}

func (a testAPI) waitStatus(t *testing.T, id int64, want experiment.Status) experiment.Experiment {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for {
		var exp experiment.Experiment
		a.do(t, "GET", fmt.Sprintf("/api/v1/experiments/%d", id), "", &exp)
		if exp.Status == want {
			return exp
		}
		if time.Now().After(deadline) {
			t.Fatalf("status = %s, want %s", exp.Status, want)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

func TestCreateExperiment(t *testing.T) {
	a := newTestAPI(t, 2)

	exp := a.create(t)

	if exp.ID != 1 || exp.Name != "adam-16" || exp.Status != experiment.StatusCreated || len(exp.LayerSizes) != 3 {
		t.Fatalf("created = %+v", exp)
	}
}

func TestCreateExperimentErrors(t *testing.T) {
	a := newTestAPI(t, 1)
	tests := []struct {
		name     string
		body     string
		wantCode string
	}{
		{"not json", `{`, "invalid_json"},
		{"unknown field", `{"name":"x","learningrate":1}`, "invalid_json"},
		{"wrong first layer", strings.Replace(validBody, "[784,16,10]", "[100,10]", 1), "invalid_params"},
		{"bad activation", strings.Replace(validBody, `"relu"`, `"softplus"`, 1), "invalid_params"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var e apiError
			code := a.do(t, "POST", "/api/v1/experiments", tt.body, &e)
			if code != http.StatusBadRequest || e.Error.Code != tt.wantCode {
				t.Fatalf("status %d code %q, want 400 %q (message: %s)", code, e.Error.Code, tt.wantCode, e.Error.Message)
			}
		})
	}
}

func TestGetAndListAndDelete(t *testing.T) {
	a := newTestAPI(t, 1)
	exp := a.create(t)

	var list []experiment.Experiment
	if code := a.do(t, "GET", "/api/v1/experiments", "", &list); code != http.StatusOK || len(list) != 1 {
		t.Fatalf("list: status %d, %d items", code, len(list))
	}

	var e apiError
	if code := a.do(t, "GET", "/api/v1/experiments/99", "", &e); code != http.StatusNotFound || e.Error.Code != "not_found" {
		t.Fatalf("get missing: status %d code %q", code, e.Error.Code)
	}
	if code := a.do(t, "GET", "/api/v1/experiments/abc", "", &e); code != http.StatusBadRequest || e.Error.Code != "invalid_id" {
		t.Fatalf("get bad id: status %d code %q", code, e.Error.Code)
	}

	path := fmt.Sprintf("/api/v1/experiments/%d", exp.ID)
	if code := a.do(t, "DELETE", path, "", nil); code != http.StatusNoContent {
		t.Fatalf("delete: status %d", code)
	}
	if code := a.do(t, "GET", path, "", nil); code != http.StatusNotFound {
		t.Fatalf("get after delete: status %d", code)
	}
}

func TestActionsConflictAndNotEnoughNodes(t *testing.T) {
	a := newTestAPI(t, 1) // в теле workers = 2, а узел один
	exp := a.create(t)
	base := fmt.Sprintf("/api/v1/experiments/%d", exp.ID)

	var e apiError
	if code := a.do(t, "POST", base+"/start", "", &e); code != http.StatusServiceUnavailable || e.Error.Code != "not_enough_nodes" {
		t.Fatalf("start: status %d code %q", code, e.Error.Code)
	}
	for _, action := range []string{"pause", "resume", "stop"} {
		if code := a.do(t, "POST", base+"/"+action, "", &e); code != http.StatusConflict {
			t.Fatalf("%s of created: status %d, want 409", action, code)
		}
	}
}

func TestTrainingAndRecognize(t *testing.T) {
	a := newTestAPI(t, 2)
	exp := a.create(t)
	base := fmt.Sprintf("/api/v1/experiments/%d", exp.ID)

	// До обучения весов нет.
	pixels := `{"pixels":[` + strings.TrimSuffix(strings.Repeat("0,", 784), ",") + `]}`
	if code := a.do(t, "POST", base+"/recognize", pixels, nil); code != http.StatusConflict {
		t.Fatalf("recognize before training: status %d, want 409", code)
	}

	var started experiment.Experiment
	if code := a.do(t, "POST", base+"/start", "", &started); code != http.StatusAccepted {
		t.Fatalf("start: status %d", code)
	}
	if started.StartedAt == nil {
		t.Fatal("started_at is not set")
	}
	finished := a.waitStatus(t, exp.ID, experiment.StatusFinished)
	if finished.FinishedAt == nil || finished.CurrentEpoch != 2 {
		t.Fatalf("finished = %+v", finished)
	}

	var metrics []experiment.MetricPoint
	if code := a.do(t, "GET", base+"/metrics", "", &metrics); code != http.StatusOK || len(metrics) != 8 {
		t.Fatalf("metrics: status %d, %d points; want 200 and 8", code, len(metrics))
	}
	if metrics[3].TestAccuracy == nil || metrics[2].TestAccuracy != nil {
		t.Fatal("test_accuracy must be set only on the last step of each epoch")
	}

	var rec recognizeResponse
	if code := a.do(t, "POST", base+"/recognize", pixels, &rec); code != http.StatusOK {
		t.Fatalf("recognize: status %d", code)
	}
	if len(rec.Probabilities) != 10 {
		t.Fatalf("probabilities = %d, want 10", len(rec.Probabilities))
	}

	var e apiError
	if code := a.do(t, "POST", base+"/recognize", `{"pixels":[0,1]}`, &e); code != http.StatusBadRequest {
		t.Fatalf("recognize 2 pixels: status %d, want 400", code)
	}
	bright := strings.Replace(pixels, "0,", "2,", 1)
	if code := a.do(t, "POST", base+"/recognize", bright, &e); code != http.StatusBadRequest {
		t.Fatalf("recognize pixel > 1: status %d, want 400", code)
	}
}

func TestPauseResumeStopOverHTTP(t *testing.T) {
	a := newTestAPI(t, 0)
	// Медленный узел: шаг идёт 20 мс, так что эксперимент точно успеем поймать на ходу.
	a.reg.Register(startFakeWorker(t, 20*time.Millisecond))
	a.reg.Register(startFakeWorker(t, 20*time.Millisecond))
	exp := a.create(t)
	base := fmt.Sprintf("/api/v1/experiments/%d", exp.ID)

	steps := []struct {
		action string
		want   experiment.Status
	}{
		{"start", experiment.StatusRunning},
		{"pause", experiment.StatusPaused},
		{"resume", experiment.StatusRunning},
		{"stop", experiment.StatusStopped},
	}
	for _, s := range steps {
		if code := a.do(t, "POST", base+"/"+s.action, "", nil); code != http.StatusAccepted {
			t.Fatalf("%s: status %d", s.action, code)
		}
		a.waitStatus(t, exp.ID, s.want)
	}
	if code := a.do(t, "DELETE", base, "", nil); code != http.StatusNoContent {
		t.Fatalf("delete stopped: status %d", code)
	}
}

func TestListNodes(t *testing.T) {
	a := newTestAPI(t, 2)

	var list []NodeView
	if code := a.do(t, "GET", "/api/v1/nodes", "", &list); code != http.StatusOK {
		t.Fatalf("status %d", code)
	}
	if len(list) != 2 || list[0].ID != "1" || list[0].State != "idle" || list[0].LastSeen.IsZero() {
		t.Fatalf("nodes = %+v", list)
	}
}

func TestCORS(t *testing.T) {
	a := newTestAPI(t, 0)
	req, _ := http.NewRequest(http.MethodOptions, a.srv.URL+"/api/v1/experiments", nil)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("options: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusNoContent || resp.Header.Get("Access-Control-Allow-Origin") != "*" {
		t.Fatalf("status %d, allow-origin %q", resp.StatusCode, resp.Header.Get("Access-Control-Allow-Origin"))
	}
}

func TestWebSocketReceivesEvents(t *testing.T) {
	a := newTestAPI(t, 2)
	url := "ws" + strings.TrimPrefix(a.srv.URL, "http") + "/api/v1/ws"
	conn, _, err := websocket.DefaultDialer.Dial(url, nil)
	if err != nil {
		t.Fatalf("dial: %v", err)
	}
	defer conn.Close()
	waitClients(t, a.api.hub, 1)

	exp := a.create(t)
	if code := a.do(t, "POST", fmt.Sprintf("/api/v1/experiments/%d/start", exp.ID), "", nil); code != http.StatusAccepted {
		t.Fatalf("start: status %d", code)
	}

	// Ждём все три вида событий обучения.
	seen := map[string]bool{}
	_ = conn.SetReadDeadline(time.Now().Add(3 * time.Second))
	for !(seen["experiment_status"] && seen["step_metrics"] && seen["epoch_metrics"]) {
		_, data, err := conn.ReadMessage()
		if err != nil {
			t.Fatalf("read: %v (seen %v)", err, seen)
		}
		var msg struct {
			Type         string `json:"type"`
			ExperimentID int64  `json:"experiment_id"`
		}
		if err := json.Unmarshal(data, &msg); err != nil {
			t.Fatalf("bad message %s: %v", data, err)
		}
		if msg.ExperimentID != exp.ID {
			t.Fatalf("message for experiment %d, want %d: %s", msg.ExperimentID, exp.ID, data)
		}
		seen[msg.Type] = true
	}
}

func TestBroadcastNodes(t *testing.T) {
	a := newTestAPI(t, 1)
	url := "ws" + strings.TrimPrefix(a.srv.URL, "http") + "/api/v1/ws"
	conn, _, err := websocket.DefaultDialer.Dial(url, nil)
	if err != nil {
		t.Fatalf("dial: %v", err)
	}
	defer conn.Close()
	waitClients(t, a.api.hub, 1)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go a.api.BroadcastNodes(ctx, 10*time.Millisecond)

	_ = conn.SetReadDeadline(time.Now().Add(2 * time.Second))
	_, data, err := conn.ReadMessage()
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	var msg NodesMessage
	if err := json.Unmarshal(data, &msg); err != nil || msg.Type != "nodes" || len(msg.Nodes) != 1 {
		t.Fatalf("message = %s (err %v)", data, err)
	}
}

func TestHubDisconnectsSlowClient(t *testing.T) {
	a := newTestAPI(t, 0)
	url := "ws" + strings.TrimPrefix(a.srv.URL, "http") + "/api/v1/ws"
	conn, _, err := websocket.DefaultDialer.Dial(url, nil)
	if err != nil {
		t.Fatalf("dial: %v", err)
	}
	defer conn.Close()
	waitClients(t, a.api.hub, 1)

	// Клиент ничего не читает; большие сообщения быстро забивают сокет и очередь.
	big := map[string]string{"type": "x", "data": string(bytes.Repeat([]byte("a"), 64<<10))}
	for range clientBuffer * 4 {
		a.api.hub.Publish(big)
	}
	waitClients(t, a.api.hub, 0)
}

func waitClients(t *testing.T, h *Hub, want int) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for h.Clients() != want {
		if time.Now().After(deadline) {
			t.Fatalf("clients = %d, want %d", h.Clients(), want)
		}
		time.Sleep(time.Millisecond)
	}
}
