package main

import (
	"context"
	"flag"
	"fmt"
	"net"
	"os"
	"os/signal"
	"syscall"

	"github.com/kirzhq/guap_kurs_training/internal/fakeworker"
	"github.com/kirzhq/guap_kurs_training/internal/logger"
	"github.com/kirzhq/guap_kurs_training/pb"
	"go.uber.org/zap"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
)

func main() {
	if err := run(); err != nil {
		os.Exit(1)
	}
}

func run() error {
	coordinatorAddr := flag.String("coordinator", "localhost:50050", "адрес координатора")
	addr := flag.String("addr", "localhost:50051", "адрес, на котором слушает узел")
	delay := flag.Duration("delay", 0, "задержка перед ответом на ComputeGradients")
	flag.Parse()

	log, err := logger.New(os.Getenv("LOG_LEVEL"))
	if err != nil {
		fmt.Fprintln(os.Stderr, "create logger:", err)
		return err
	}
	defer func() {
		_ = log.Sync()
	}()

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	serv := fakeworker.NewServer(*delay)

	lis, err := net.Listen("tcp", *addr)
	if err != nil {
		log.Error("listen", zap.String("addr", *addr), zap.Error(err))
		return err
	}

	grpcServer := grpc.NewServer()
	pb.RegisterWorkerServer(grpcServer, serv)

	serveErr := make(chan error, 1)
	go func() {
		serveErr <- grpcServer.Serve(lis)
	}()
	log.Info("fake worker started",
		zap.String("addr", lis.Addr().String()),
		zap.String("coordinator", *coordinatorAddr),
		zap.Duration("delay", *delay),
	)
	id, err := register(ctx, *coordinatorAddr, *addr)
	if err != nil {
		log.Error("register failed", zap.Error(err))
		grpcServer.GracefulStop()
		return err
	}
	log.Info("registered", zap.String("node_id", id))
	select {
	case <-ctx.Done():
		log.Info("shutdown signal received, stopping")
		grpcServer.GracefulStop()
		return nil
	case err := <-serveErr:
		log.Error("grpc server stopped", zap.Error(err))
		return err
	}
}

func register(ctx context.Context, coordinatorAddr string, adresworker string) (string, error) {
	conn, err := grpc.NewClient(coordinatorAddr, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		return "", err
	}
	defer conn.Close()
	coordclient := pb.NewCoordinatorClient(conn)
	reg, err := coordclient.RegisterNode(ctx, &pb.RegisterNodeRequest{
		Address: adresworker,
	})
	if err != nil {
		return "", err
	}
	return reg.NodeId, nil
}
