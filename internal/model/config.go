package model

import (
	"errors"

	"github.com/kirzhq/guap_kurs_training/pb"
)

var (
	ErrTooFewLayers     = errors.New("network config must contain at least two layers")
	ErrNilConfig        = errors.New("config must contain data")
	ErrInvalidLayerSize = errors.New("layer size must be positive")
)

// ValidateConfig - проверяет корректность конфигурации нейронной сети
func ValidateConfig(config *pb.NetworkConfig) error {
	if config == nil {
		return ErrNilConfig
	}
	if len(config.LayerSizes) < 2 {
		return ErrTooFewLayers
	}
	for _, size := range config.LayerSizes {
		if size <= 0 {
			return ErrInvalidLayerSize
		}
	}
	return nil
}
