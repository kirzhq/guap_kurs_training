package main

import (
	"context"
	"fmt"
	"net"
	"os"
	"os/signal"
	"syscall"

	"github.com/kirzhq/guap_kurs_training/internal/logger"
	"github.com/kirzhq/guap_kurs_training/internal/nodes"
	"github.com/kirzhq/guap_kurs_training/internal/transport/grpcapi"
	"github.com/kirzhq/guap_kurs_training/pb"
	"go.uber.org/zap"
	"google.golang.org/grpc"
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
	reg := nodes.NewRegistry()
	serv, err := grpcapi.NewServer(reg)
	if err != nil {
		log.Error("create grpc server", zap.Error(err))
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
