package model

import (
	"errors"
	"testing"

	"github.com/kirzhq/guap_kurs_training/pb"
)

func TestValidateConfig(t *testing.T) {
	tests := []struct {
		name    string
		config  *pb.NetworkConfig
		wantErr error
	}{
		{
			name: "valid config",
			config: &pb.NetworkConfig{
				LayerSizes: []int32{784, 128, 10},
			},
			wantErr: nil,
		},
		{
			name: "valid config with two layers",
			config: &pb.NetworkConfig{
				LayerSizes: []int32{784, 10},
			},
			wantErr: nil,
		},
		{
			name:    "nil config",
			config:  nil,
			wantErr: ErrNilConfig,
		},
		{
			name: "two few layer ",
			config: &pb.NetworkConfig{
				LayerSizes: []int32{784},
			},
			wantErr: ErrTooFewLayers,
		},
		{
			name: "zero layer size ",
			config: &pb.NetworkConfig{
				LayerSizes: []int32{784, 0, 10},
			},
			wantErr: ErrInvalidLayerSize,
		},
		{
			name: "negative layer size",
			config: &pb.NetworkConfig{
				LayerSizes: []int32{784, -16, 10},
			},
			wantErr: ErrInvalidLayerSize,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := ValidateConfig(tt.config)
			if tt.wantErr == nil {
				if err != nil {
					t.Fatalf("expected no error %v", err)
				}
				return
			}
			if !errors.Is(err, tt.wantErr) {
				t.Fatalf("got error %v, want %v", err, tt.wantErr)
			}
		})
	}
}
