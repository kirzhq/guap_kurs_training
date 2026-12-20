package main

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"syscall"
	"time"

	"github.com/kirzhq/guap_kurs_training/internal/experiment"
	"github.com/kirzhq/guap_kurs_training/internal/health"
	"github.com/kirzhq/guap_kurs_training/internal/logger"
	"github.com/kirzhq/guap_kurs_training/internal/nodes"
	"github.com/kirzhq/guap_kurs_training/internal/trainer"
	"github.com/kirzhq/guap_kurs_training/internal/transport/grpcapi"
	"github.com/kirzhq/guap_kurs_training/internal/transport/httpapi"
	"github.com/kirzhq/guap_kurs_training/internal/transport/workerclient"
	"github.com/kirzhq/guap_kurs_training/pb"
	"go.uber.org/zap"
	"google.golang.org/grpc"
)

// Значения по умолчанию для проверки узлов:
// таймаут пинга < интервал < время молчания (примерно 3 интервала).
const (
	defaultPingTimeout = 1 * time.Second
	defaultInterval    = 2 * time.Second
	defaultMaxSilence  = 6 * time.Second
)

func main() {
	err := run()
	if err != nil {
		os.Exit(1)
	}
}

func run() error {
	level := os.Getenv("LOG_LEVEL")
	log, err := logger.New(level)
	if err != nil {
		fmt.Fprintln(os.Stderr, "create logger", err)
		return err
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	defer func() {
		_ = log.Sync()
	}()
	port := os.Getenv("COORDINATOR_PORT")
	if port == "" {
		port = "50050"
	}

	pingTimeout, err := durationFromEnv("HEALTH_PING_TIMEOUT", defaultPingTimeout)
	if err != nil {
		log.Error("read health config", zap.Error(err))
		return err
	}
	interval, err := durationFromEnv("HEALTH_INTERVAL", defaultInterval)
	if err != nil {
		log.Error("read health config", zap.Error(err))
		return err
	}
	maxSilence, err := durationFromEnv("HEALTH_MAX_SILENCE", defaultMaxSilence)
	if err != nil {
		log.Error("read health config", zap.Error(err))
		return err
	}

	reg := nodes.NewRegistry()
	serv, err := grpcapi.NewServer(reg)
	if err != nil {
		log.Error("create grpc server", zap.Error(err))
		return err
	}

	// Ошибку NewPool nil-указатель *Pool внутри
	// интерфейса Pinger не равен nil, и NewChecker его не отловит.
	pool, err := workerclient.NewPool(pingTimeout)
	if err != nil {
		log.Error("create worker pool", zap.Error(err))
		return err
	}
	defer func() {
		if err := pool.Close(); err != nil {
			log.Warn("close worker pool", zap.Error(err))
		}
	}()

	checker, err := health.NewChecker(reg, pool, interval, maxSilence, log)
	if err != nil {
		log.Error("create health checker", zap.Error(err))
		return err
	}

	lis, err := net.Listen("tcp", ":"+port)
	if err != nil {
		log.Error(
			"listen",
			zap.String("port", port),
			zap.Error(err))
		return err
	}
	grpcServer := grpc.NewServer()
	pb.RegisterCoordinatorServer(grpcServer, serv)
	servErr := make(chan error, 1)
	go func() {
		err := grpcServer.Serve(lis)
		servErr <- err
	}()
	log.Info("coordinator started", zap.String("addr", lis.Addr().String()))

	checkerErr := make(chan error, 1)
	go func() {
		checkerErr <- checker.Run(ctx)
	}()
	defer func() {
		stop()
		if err := <-checkerErr; !errors.Is(err, context.Canceled) {
			log.Error("health checker stopped", zap.Error(err))
		}
	}()
	log.Info("health checker started",
		zap.Duration("ping_timeout", pingTimeout),
		zap.Duration("interval", interval),
		zap.Duration("max_silence", maxSilence))

	trainSize, err := intFromEnv("TRAIN_SIZE", trainer.MNISTTrainSize)
	if err != nil {
		log.Error("read training config", zap.Error(err))
		return err
	}
	tr, err := trainer.NewTrainer(reg, pool, trainer.DefaultSettings(), log)
	if err != nil {
		log.Error("create trainer", zap.Error(err))
		return err
	}
	hub := httpapi.NewHub(log)
	mgr, err := experiment.NewManager(tr, pool, reg, hub, experiment.Settings{
		TrainSize:        trainSize,
		RecognizeTimeout: 10 * time.Second,
		StepPublishEvery: 200 * time.Millisecond,
	}, log)
	if err != nil {
		log.Error("create experiment manager", zap.Error(err))
		return err
	}
	// Объявлен после defer-а чекера,и раньше pool.Close:
	// идущее обучение останавливается, пока пул ещё открыт.
	defer mgr.Close()

	api, err := httpapi.NewServer(mgr, reg, hub, log)
	if err != nil {
		log.Error("create http api", zap.Error(err))
		return err
	}
	httpPort := os.Getenv("HTTP_PORT")
	if httpPort == "" {
		httpPort = "8080"
	}
	httpLis, err := net.Listen("tcp", ":"+httpPort)
	if err != nil {
		log.Error("listen http", zap.String("port", httpPort), zap.Error(err))
		return err
	}
	httpServer := &http.Server{Handler: api.Handler(), ReadHeaderTimeout: 10 * time.Second}
	httpErr := make(chan error, 1)
	go func() {
		httpErr <- httpServer.Serve(httpLis)
	}()
	// сначала перестаём принимать запросы панели.
	defer func() {
		hub.CloseAll()
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		if err := httpServer.Shutdown(shutdownCtx); err != nil {
			log.Warn("http server shutdown", zap.Error(err))
		}
	}()
	go api.BroadcastNodes(ctx, 2*time.Second)
	log.Info("http api started", zap.String("addr", httpLis.Addr().String()), zap.Int("train_size", trainSize))

	select {
	case <-ctx.Done():
		log.Info("shutdown signal received, stopping")
		grpcServer.GracefulStop()
		return nil
	case err := <-servErr:
		log.Error("grpc server stop", zap.Error(err))
		return err
	case err := <-httpErr:
		log.Error("http server stop", zap.Error(err))
		grpcServer.Stop()
		return err
	}
}

// intFromEnv читает целое число из переменной окружения name.
// Пустая переменная — значение по умолчанию, не число или не больше нуля — ошибка.
func intFromEnv(name string, def int) (int, error) {
	raw := os.Getenv(name)
	if raw == "" {
		return def, nil
	}
	n, err := strconv.Atoi(raw)
	if err != nil || n <= 0 {
		return 0, fmt.Errorf("%s=%q must be a positive integer", name, raw)
	}
	return n, nil
}

// durationFromEnv читает длительность из переменной окружения name.
// Пустая переменная — значение по умолчанию, неверный формат — ошибка.
func durationFromEnv(name string, def time.Duration) (time.Duration, error) {
	raw := os.Getenv(name)
	if raw == "" {
		return def, nil
	}
	d, err := time.ParseDuration(raw)
	if err != nil {
		return 0, fmt.Errorf("parse %s=%q: %w", name, raw, err)
	}
	return d, nil
}
