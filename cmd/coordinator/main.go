package main

import (
	"context"
	"errors"
	"fmt"
	"net"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/kirzhq/guap_kurs_training/internal/health"
	"github.com/kirzhq/guap_kurs_training/internal/logger"
	"github.com/kirzhq/guap_kurs_training/internal/nodes"
	"github.com/kirzhq/guap_kurs_training/internal/transport/grpcapi"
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

	select {
	case <-ctx.Done():
		log.Info("shutdown signal received, stopping")
		grpcServer.GracefulStop()
		return nil
	case err := <-servErr:
		log.Error("grpc server stop", zap.Error(err))
		return err
	}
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
