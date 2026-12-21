package ru.guap.training.worker.math;

import org.junit.jupiter.api.Test;
import ru.guap.training.grpc.Activation;
import ru.guap.training.grpc.NetworkConfig;
import ru.guap.training.grpc.Tensor;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class DenseNetworkTest {
    private static Tensor tensor(String name, List<Integer> dimensions, float... values) {
        Tensor.Builder result = Tensor.newBuilder().setName(name).addAllShape(dimensions);
        for (float value : values) {
            result.addData(value);
        }
        return result.build();
    }

    private static final List<Tensor> WEIGHTS = List.of(
            tensor("W1", List.of(2, 2), 0.3f, -0.5f, 0.7f, 0.1f),
            tensor("b1", List.of(2), 0.8f, 0.2f),
            tensor("W2", List.of(2, 2), 0.1f, 0.9f, -0.4f, 0.2f),
            tensor("b2", List.of(2), 0.3f, -0.1f));

    private static NetworkConfig config(Activation activation) {
        return NetworkConfig.newBuilder().addAllLayerSizes(List.of(2, 2, 2))
                .setActivation(activation).build();
    }

    @Test
    void allParametersMatchFiniteDifferencesAcrossActivations() {
        double[][] samples = {{0.2, 0.7}, {0.8, 0.3}};
        int[] labels = {0, 1};
        for (Activation activation : List.of(Activation.ACTIVATION_RELU, Activation.ACTIVATION_SIGMOID,
                Activation.ACTIVATION_TANH)) {
            var network = new DenseNetwork(config(activation), WEIGHTS);
            var batch = network.newBatch();
            for (int i = 0; i < samples.length; i++) {
                batch.add(samples[i], labels[i]);
            }
            List<Tensor> gradients = batch.averagedTensors();
            for (int tensor = 0; tensor < WEIGHTS.size(); tensor++) {
                assertEquals(WEIGHTS.get(tensor).getName(), gradients.get(tensor).getName());
                assertEquals(WEIGHTS.get(tensor).getShapeList(), gradients.get(tensor).getShapeList());
                for (int position = 0; position < WEIGHTS.get(tensor).getDataCount(); position++) {
                    final float original = WEIGHTS.get(tensor).getData(position);
                    float left = original - 0.001f;
                    float right = original + 0.001f;
                    double derivative = (loss(config(activation), changed(tensor, position, right), samples, labels)
                            - loss(config(activation), changed(tensor, position, left), samples, labels)) / (right - left);
                    assertEquals(derivative, gradients.get(tensor).getData(position), 2e-6,
                            activation + " " + tensor + " " + position);
                }
            }
        }
    }

    private static List<Tensor> changed(int tensor, int position, float value) {
        List<Tensor> copy = new ArrayList<>(WEIGHTS);
        copy.set(tensor, copy.get(tensor).toBuilder().setData(position, value).build());
        return copy;
    }

    private static double loss(NetworkConfig config, List<Tensor> parameters, double[][] samples, int[] labels) {
        var network = new DenseNetwork(config, parameters);
        double total = 0;
        for (int index = 0; index < samples.length; index++) {
            total += SoftmaxCrossEntropy.loss(network.logits(samples[index]), labels[index]);
        }
        return total / samples.length;
    }

    @Test
    void supportsSingleDenseLayerAndNormalizedProbabilities() {
        NetworkConfig linear = NetworkConfig.newBuilder().addAllLayerSizes(List.of(2, 2))
                .setActivation(Activation.ACTIVATION_RELU).build();
        var network = new DenseNetwork(linear, List.of(tensor("W1", List.of(2, 2), 1, 0, 0, 1),
                tensor("b1", List.of(2), 0, 0)));
        assertArrayEquals(new double[]{2, 1}, network.logits(new double[]{2, 1}), 0.0);
        double[] probabilities = network.probabilities(new double[]{2, 1});
        assertEquals(1.0, probabilities[0] + probabilities[1], 1e-12);
        assertTrue(probabilities[0] > probabilities[1]);
    }

    @Test
    void rejectsWrongTensorShape() {
        var broken = new ArrayList<>(WEIGHTS);
        broken.set(0, tensor("W1", List.of(1, 4), 1, 2, 3, 4));
        assertThrows(IllegalArgumentException.class,
                () -> new DenseNetwork(config(Activation.ACTIVATION_RELU), broken));
    }
}
