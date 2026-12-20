package ru.guap.training.worker.math;

import ru.guap.training.grpc.Activation;
import ru.guap.training.grpc.NetworkConfig;
import ru.guap.training.grpc.Tensor;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/** An immutable network snapshot; all differentiation state belongs to one request. */
public final class DenseNetwork {
    private final List<Layer> layers;
    private final Activation activation;
    private final int inputSize;

    private record Layer(int inputSize, int outputSize, double[] weights, double[] bias) {}
    private record Pass(double[][] outputs, double[][] preactivations) {}

    public DenseNetwork(NetworkConfig config, List<Tensor> parameters) {
        if (config.getLayerSizesCount() < 2) {
            throw new IllegalArgumentException("At least two layer sizes are required");
        }
        int[] sizes = config.getLayerSizesList().stream().mapToInt(Integer::intValue).toArray();
        for (int size : sizes) {
            if (size <= 0) {
                throw new IllegalArgumentException("Layer sizes must be positive");
            }
        }
        inputSize = sizes[0];
        activation = config.getActivation();
        if (activation != Activation.ACTIVATION_RELU && activation != Activation.ACTIVATION_SIGMOID
                && activation != Activation.ACTIVATION_TANH) {
            throw new IllegalArgumentException("Unsupported hidden-layer activation");
        }
        Map<String, Tensor> byName = new HashMap<>();
        for (Tensor tensor : parameters) {
            if (byName.put(tensor.getName(), tensor) != null) {
                throw new IllegalArgumentException("Duplicate tensor: " + tensor.getName());
            }
        }
        layers = new ArrayList<>();
        for (int index = 1; index < sizes.length; index++) {
            int in = sizes[index - 1];
            int out = sizes[index];
            double[] weights = readTensor(byName.remove("W" + index), List.of(out, in), "W" + index);
            double[] bias = readTensor(byName.remove("b" + index), List.of(out), "b" + index);
            layers.add(new Layer(in, out, weights, bias));
        }
        if (!byName.isEmpty()) {
            throw new IllegalArgumentException("Unexpected tensors: " + byName.keySet());
        }
    }

    private static double[] readTensor(Tensor tensor, List<Integer> shape, String name) {
        if (tensor == null || !tensor.getShapeList().equals(shape)) {
            throw new IllegalArgumentException("Invalid shape or missing tensor: " + name);
        }
        long expected = 1;
        for (int dimension : shape) {
            expected *= dimension;
        }
        if (expected != tensor.getDataCount()) {
            throw new IllegalArgumentException("Invalid tensor length: " + name);
        }
        double[] values = new double[tensor.getDataCount()];
        for (int index = 0; index < values.length; index++) {
            float value = tensor.getData(index);
            if (!Float.isFinite(value)) {
                throw new IllegalArgumentException("Non-finite tensor value: " + name);
            }
            values[index] = value;
        }
        return values;
    }

    private Pass forward(double[] input) {
        if (input.length != inputSize) {
            throw new IllegalArgumentException("Unexpected input size");
        }
        for (double value : input) {
            if (!Double.isFinite(value)) {
                throw new IllegalArgumentException("Non-finite input");
            }
        }
        double[][] outputs = new double[layers.size() + 1][];
        double[][] preactivations = new double[layers.size()][];
        outputs[0] = input;
        for (int index = 0; index < layers.size(); index++) {
            Layer layer = layers.get(index);
            double[] previous = outputs[index];
            double[] values = new double[layer.outputSize()];
            for (int out = 0; out < values.length; out++) {
                double sum = layer.bias()[out];
                int offset = out * layer.inputSize();
                for (int in = 0; in < previous.length; in++) {
                    sum += layer.weights()[offset + in] * previous[in];
                }
                if (!Double.isFinite(sum)) {
                    throw new IllegalArgumentException("Non-finite network activation");
                }
                values[out] = sum;
            }
            preactivations[index] = values;
            if (index == layers.size() - 1) {
                outputs[index + 1] = values;
            } else {
                double[] activated = new double[values.length];
                for (int out = 0; out < values.length; out++) {
                    activated[out] = activate(values[out]);
                }
                outputs[index + 1] = activated;
            }
        }
        return new Pass(outputs, preactivations);
    }

    private double activate(double value) {
        return switch (activation) {
            case ACTIVATION_RELU -> Math.max(0.0, value);
            case ACTIVATION_SIGMOID -> 1.0 / (1.0 + Math.exp(-value));
            case ACTIVATION_TANH -> Math.tanh(value);
            default -> throw new IllegalStateException("Unsupported activation");
        };
    }

    private double derivative(double preactivation, double output) {
        return switch (activation) {
            case ACTIVATION_RELU -> preactivation > 0.0 ? 1.0 : 0.0;
            case ACTIVATION_SIGMOID -> output * (1.0 - output);
            case ACTIVATION_TANH -> 1.0 - output * output;
            default -> throw new IllegalStateException("Unsupported activation");
        };
    }

    public double[] logits(double[] input) {
        return forward(input).outputs()[layers.size()];
    }

    public double[] probabilities(double[] input) {
        double[] logits = logits(input);
        double max = Double.NEGATIVE_INFINITY;
        for (double value : logits) {
            max = Math.max(max, value);
        }
        double total = 0.0;
        for (int index = 0; index < logits.length; index++) {
            logits[index] = Math.exp(logits[index] - max);
            total += logits[index];
        }
        for (int index = 0; index < logits.length; index++) {
            logits[index] /= total;
        }
        return logits;
    }

    public BatchGradient newBatch() {
        return new BatchGradient();
    }

    /** Reverse-mode differentiation of the dense/activation computational graph. */
    public final class BatchGradient {
        private final double[][] weightGradients = new double[layers.size()][];
        private final double[][] biasGradients = new double[layers.size()][];
        private int samples;
        private double totalLoss;

        private BatchGradient() {
            for (int index = 0; index < layers.size(); index++) {
                Layer layer = layers.get(index);
                weightGradients[index] = new double[layer.weights().length];
                biasGradients[index] = new double[layer.bias().length];
            }
        }

        public void add(double[] input, int target) {
            Pass pass = forward(input);
            double[] logits = pass.outputs()[layers.size()];
            double loss = SoftmaxCrossEntropy.loss(logits, target);
            double[] delta = SoftmaxCrossEntropy.gradient(logits, target);

            for (int index = layers.size() - 1; index >= 0; index--) {
                Layer layer = layers.get(index);
                double[] previous = pass.outputs()[index];
                double[] inputGradient = index > 0 ? new double[layer.inputSize()] : null;
                for (int out = 0; out < layer.outputSize(); out++) {
                    double value = delta[out];
                    if (index < layers.size() - 1) {
                        value *= derivative(pass.preactivations()[index][out], pass.outputs()[index + 1][out]);
                    }
                    biasGradients[index][out] += value;
                    int offset = out * layer.inputSize();
                    for (int in = 0; in < layer.inputSize(); in++) {
                        int position = offset + in;
                        weightGradients[index][position] += value * previous[in];
                        if (inputGradient != null) {
                            inputGradient[in] += layer.weights()[position] * value;
                        }
                    }
                }
                delta = inputGradient;
            }
            totalLoss += loss;
            samples++;
        }

        public double averageLoss() {
            if (samples == 0) {
                throw new IllegalStateException("Empty batch");
            }
            return totalLoss / samples;
        }

        public List<Tensor> averagedTensors() {
            if (samples == 0) {
                throw new IllegalStateException("Empty batch");
            }
            List<Tensor> tensors = new ArrayList<>();
            for (int index = 0; index < layers.size(); index++) {
                Layer layer = layers.get(index);
                tensors.add(toTensor("W" + (index + 1), List.of(layer.outputSize(), layer.inputSize()),
                        weightGradients[index]));
                tensors.add(toTensor("b" + (index + 1), List.of(layer.outputSize()), biasGradients[index]));
            }
            return tensors;
        }

        private Tensor toTensor(String name, List<Integer> shape, double[] values) {
            Tensor.Builder builder = Tensor.newBuilder().setName(name).addAllShape(shape);
            for (double value : values) {
                float average = (float) (value / samples);
                if (!Float.isFinite(average)) {
                    throw new IllegalArgumentException("Non-finite gradient: " + name);
                }
                builder.addData(average);
            }
            return builder.build();
        }
    }
}
