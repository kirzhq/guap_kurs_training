package model

import (
	"math"
	"reflect"
	"testing"

	"github.com/kirzhq/guap_kurs_training/pb"
)

func TestCalculateStdDev(t *testing.T) {
	tests := []struct {
		name    string
		fanIn   int
		fanOut  int
		method  InitMethod
		want    float64
		wantErr bool
	}{
		{
			name:   "He initialization",
			fanIn:  784,
			fanOut: 128,
			method: He,
			want:   math.Sqrt(2.0 / 784.0),
		},
		{
			name:   "Xavier initialization",
			fanIn:  784,
			fanOut: 128,
			method: Xavier,
			want:   math.Sqrt(2.0 / 912.0),
		},
		{
			name:    "zero fanIn",
			fanIn:   0,
			fanOut:  128,
			method:  He,
			wantErr: true,
		},
		{
			name:    "negative fanIn",
			fanIn:   -1,
			fanOut:  128,
			method:  He,
			wantErr: true,
		},
		{
			name:    "zero fanOut",
			fanIn:   784,
			fanOut:  0,
			method:  Xavier,
			wantErr: true,
		},
		{
			name:    "negative fanOut",
			fanIn:   784,
			fanOut:  -1,
			method:  Xavier,
			wantErr: true,
		},
		{
			name:    "unknown method",
			fanIn:   784,
			fanOut:  128,
			method:  "Unknown",
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := CalculateStdDev(
				tt.fanIn,
				tt.fanOut,
				tt.method,
			)

			if (err != nil) != tt.wantErr {
				t.Fatalf("CalculateStdDev() error = %v, wantErr %v", err, tt.wantErr)
			}

			if tt.wantErr {
				return
			}

			if math.Abs(got-tt.want) > 1e-9 {
				t.Errorf("CalculateStdDev() = %v, want %v", got, tt.want)
			}
		})
	}
}
func TestInitialize(t *testing.T) {
	tests := []struct {
		name       string
		config     *pb.NetworkConfig
		method     InitMethod
		seed       int64
		wantShapes map[string][]int
		wantErr    bool
	}{
		{
			name: "he init 784 -> 128 -> 10",
			config: &pb.NetworkConfig{
				LayerSizes: []int32{784, 128, 10},
			},
			method: He,
			seed:   42,
			wantShapes: map[string][]int{
				"W1": {128, 784}, // [out, in]
				"b1": {128},
				"W2": {10, 128}, // [out, in]
				"b2": {10},
			},
			wantErr: false,
		},
		{
			name: "deep network 784 -> 256 -> 128 -> 10",
			config: &pb.NetworkConfig{
				LayerSizes: []int32{784, 256, 128, 10},
			},
			method: He,
			seed:   42,
			wantShapes: map[string][]int{
				"W1": {256, 784},
				"b1": {256},
				"W2": {128, 256},
				"b2": {128},
				"W3": {10, 128},
				"b3": {10},
			},
		},
		{
			name: "xavier init asymmetric 5 -> 3 -> 2",
			config: &pb.NetworkConfig{
				LayerSizes: []int32{5, 3, 2},
			},
			method: Xavier,
			seed:   42,
			wantShapes: map[string][]int{
				"W1": {3, 5}, // [out, in]
				"b1": {3},
				"W2": {2, 3}, // [out, in]
				"b2": {2},
			},
			wantErr: false,
		},
		{
			name: "invalid config",
			config: &pb.NetworkConfig{
				LayerSizes: []int32{784},
			},
			method:  He,
			seed:    42,
			wantErr: true,
		},
		{
			name: "unknown init method",
			config: &pb.NetworkConfig{
				LayerSizes: []int32{784, 128, 10},
			},
			method:  InitMethod("unknown"),
			seed:    42,
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			w, err := Initialize(tc.config, tc.method, tc.seed)

			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error, got nil")
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}

			if len(w.Tensors) != len(tc.wantShapes) {
				t.Fatalf("got %d tensors, want %d", len(w.Tensors), len(tc.wantShapes))
			}
			for tensorName, wantShape := range tc.wantShapes {
				tensor, ok := w.Tensors[tensorName]
				if !ok {
					t.Fatalf("missing tensor %q", tensorName)
				}
				if !reflect.DeepEqual(tensor.Shape, wantShape) {
					t.Fatalf("tensor %q shape = %v, want %v", tensorName, tensor.Shape, wantShape)
				}

				wantLen, err := ShapeNumel(tensor.Shape)
				if err != nil {
					t.Fatalf("unknown err %v", err)
				}
				if len(tensor.Data) != wantLen {
					t.Fatalf("tensor %q data len = %d, want %d", tensorName, len(tensor.Data), wantLen)
				}

				if len(tensorName) > 0 && tensorName[0] == 'W' {
					if len(tensor.Data) == 0 {
						t.Fatalf("weight tensor %q has empty data", tensorName)
					}
					hasNonZero := false
					for _, val := range tensor.Data {
						if val != 0 {
							hasNonZero = true
							break
						}
					}
					if !hasNonZero {
						t.Fatalf("weight tensor %q contains only zeros", tensorName)
					}
				}

				if len(tensorName) > 0 && tensorName[0] == 'b' {
					for idx, val := range tensor.Data {
						if val != 0 {
							t.Fatalf("bias %q[%d] = %v, want 0", tensorName, idx, val)
						}
					}
				}
			}
		})
	}
}

func TestInitializeDeterministicSeed(t *testing.T) {
	cfg := &pb.NetworkConfig{
		LayerSizes: []int32{784, 128, 10},
	}

	w1, err := Initialize(cfg, He, 12345)
	if err != nil {
		t.Fatalf("first Initialize failed: %v", err)
	}

	w2, err := Initialize(cfg, He, 12345)
	if err != nil {
		t.Fatalf("second Initialize failed: %v", err)
	}

	wOtherSeed, err := Initialize(cfg, He, 99999)
	if err != nil {
		t.Fatalf("other-seed Initialize failed: %v", err)
	}

	for name, t1 := range w1.Tensors {
		t2 := w2.Tensors[name]
		if !reflect.DeepEqual(t1.Data, t2.Data) {
			t.Fatalf("tensor %q differs for same seed", name)
		}

		if len(name) > 0 && name[0] == 'W' {
			tOther := wOtherSeed.Tensors[name]
			if reflect.DeepEqual(t1.Data, tOther.Data) {
				t.Fatalf("tensor %q unexpectedly identical for different seeds", name)
			}
		}
	}
}
func TestInitializeMethodsDiffer(t *testing.T) {
	cfg := &pb.NetworkConfig{
		LayerSizes: []int32{784, 128, 10},
	}
	const seed int64 = 42

	wHe, err := Initialize(cfg, He, seed)
	if err != nil {
		t.Fatalf("He Initialize failed: %v", err)
	}

	wXavier, err := Initialize(cfg, Xavier, seed)
	if err != nil {
		t.Fatalf("Xavier Initialize failed: %v", err)
	}

	for name, tHe := range wHe.Tensors {
		tXavier, ok := wXavier.Tensors[name]
		if !ok {
			t.Fatalf("missing tensor %q in Xavier weights", name)
		}

		// Матрицы весов (W1, W2, ...) должны отличаться из-за разного stdDev.
		if len(name) > 0 && name[0] == 'W' {
			if reflect.DeepEqual(tHe.Data, tXavier.Data) {
				t.Fatalf("tensor %q is identical for He and Xavier with the same seed", name)
			}
		}
		for name, tensor := range wXavier.Tensors {
			if len(name) > 0 && name[0] == 'b' {
				for i, value := range tensor.Data {
					if value != 0 {
						t.Fatalf("bias %q[%d] = %v, want 0", name, i, value)
					}
				}
			}
		}
	}
}
func TestNewWeights(t *testing.T) {
	weights := NewWeights()

	if weights == nil {
		t.Fatal("NewWeights() returned nil")
	}

	if weights.Tensors == nil {
		t.Fatal("NewWeights() returned nil Tensors map")
	}

	weights.Tensors["W1"] = Tensor{
		Name:  "W1",
		Shape: []int{2, 2},
		Data:  []float32{1, 2, 3, 4},
	}

	if len(weights.Tensors) != 1 {
		t.Fatalf("got %d tensors, want 1", len(weights.Tensors))
	}
}
