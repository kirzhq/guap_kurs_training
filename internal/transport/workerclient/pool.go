package workerclient

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/kirzhq/guap_kurs_training/pb"
	"google.golang.org/grpc"
	"google.golang.org/grpc/backoff"
	"google.golang.org/grpc/credentials/insecure"
)

// Pool хранит gRPC-соединения с узлами: одно соединение на адрес.
// Соединение создаётся при первом обращении к адресу и дальше переиспользуется.
// Pool безопасен для использования из нескольких горутин
type Pool struct {
	mu          sync.Mutex
	conns       map[string]*grpc.ClientConn
	pingTimeout time.Duration
}

// reconnectParams — как часто переподключаться к узлу после обрыва.
// По умолчанию gRPC увеличивает паузу между попытками до 2 минут: узел, который
// перезапустили после долгого простоя, вернулся бы в работу только через минуту-две.
// Здесь пауза не больше 3 секунд, поэтому узел возвращается к следующему пингу health-чекера.
var reconnectParams = grpc.ConnectParams{
	Backoff: backoff.Config{
		BaseDelay:  500 * time.Millisecond,
		Multiplier: 1.6,
		Jitter:     0.2,
		MaxDelay:   3 * time.Second,
	},
	MinConnectTimeout: 2 * time.Second,
}

// ErrInvalidTimeout возвращается из NewPool, если таймаут пинга не больше нуля
var ErrInvalidTimeout = errors.New("ping timeout must be positive")

// NewPool создаёт пустой пул. pingTimeout — сколько Ping ждёт ответа узла.
// Возвращает ErrInvalidTimeout, если pingTimeout <= 0: с таким таймаутом
// любой пинг завершался бы ошибкой, и все узлы считались бы недоступными
func NewPool(pingTimeout time.Duration) (*Pool, error) {
	if pingTimeout <= 0 {
		return nil, ErrInvalidTimeout
	}
	return &Pool{
		conns:       make(map[string]*grpc.ClientConn),
		pingTimeout: pingTimeout,
	}, nil
}

// conn возвращает соединение с узлом по адресу, создавая его при первом обращении.
// Проверка и создание идут под одной блокировкой, чтобы на адрес
// никогда не появилось два соединения
func (p *Pool) conn(addr string) (*grpc.ClientConn, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	cont, ok := p.conns[addr]
	if ok {
		return cont, nil
	}
	connect, err := grpc.NewClient(addr,
		grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithConnectParams(reconnectParams),
	)
	if err != nil {
		return nil, fmt.Errorf("connect to %s: %w", addr, err)
	}
	p.conns[addr] = connect
	return connect, nil
}

// Ping проверяет, отвечает ли узел по адресу addr.
// Ожидание ответа ограничено таймаутом пула; отмена ctx прерывает пинг раньше.
// Возвращает nil, если узел ответил, иначе ошибку с адресом узла
func (p *Pool) Ping(ctx context.Context, addr string) error {
	connect, err := p.conn(addr)
	if err != nil {
		return err
	}
	client := pb.NewWorkerClient(connect)
	cont, stop := context.WithTimeout(ctx, p.pingTimeout)
	defer stop()
	_, err = client.Ping(cont, &pb.PingRequest{})
	if err != nil {
		return fmt.Errorf("ping %s: %w", addr, err)
	}
	return nil
}

// Close закрывает все соединения пула, даже если некоторые вернули ошибку,
// и возвращает их ошибки, объединённые через errors.Join.
// Вызывать в самом конце, после остановки всех, кто пользуется пулом:
// Ping после Close снова откроет соединение, и его уже никто не закроет
func (p *Pool) Close() error {
	p.mu.Lock()
	defer p.mu.Unlock()
	errslice := make([]error, 0)
	for addr, conn := range p.conns {
		if err := conn.Close(); err != nil {
			errslice = append(errslice, fmt.Errorf("close %s: %w", addr, err))
		}
	}
	clear(p.conns)
	return errors.Join(errslice...)
}
