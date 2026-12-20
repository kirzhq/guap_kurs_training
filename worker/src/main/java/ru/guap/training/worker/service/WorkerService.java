package ru.guap.training.worker.service;

import io.grpc.Context;
import io.grpc.Status;
import io.grpc.stub.StreamObserver;
import ru.guap.training.grpc.*;
import ru.guap.training.worker.data.MnistDataset;
import ru.guap.training.worker.math.DenseNetwork;
import ru.guap.training.worker.math.SoftmaxCrossEntropy;

import java.util.List;
import java.util.function.Supplier;

public final class WorkerService extends WorkerGrpc.WorkerImplBase {
    private final MnistDataset training;
    private final MnistDataset testing;

    public WorkerService(MnistDataset training, MnistDataset testing) {
        this.training = training;
        this.testing = testing;
    }

    @Override
    public void ping(PingRequest request, StreamObserver<PingResponse> response) {
        reply(response, () -> PingResponse.getDefaultInstance());
    }

    @Override
    public void computeGradients(ComputeGradientsRequest request,
                                 StreamObserver<ComputeGradientsResponse> response) {
        reply(response, () -> {
            DenseNetwork network = network(request.getNetworkConfig(), request.getWeightsList());
            if (request.getStep() < 0 || request.getSampleIndicesCount() == 0) {
                throw new IllegalArgumentException("Invalid step or empty sample indices");
            }
            DenseNetwork.BatchGradient batch = network.newBatch();
            for (int index : request.getSampleIndicesList()) {
                checkCancellation();
                if (index < 0 || index >= training.size()) {
                    throw new IllegalArgumentException("Training sample index out of range: " + index);
                }
                batch.add(training.pixels(index), training.label(index));
            }
            return ComputeGradientsResponse.newBuilder()
                    .addAllGradients(batch.averagedTensors())
                    .setLoss(finiteFloat(batch.averageLoss()))
                    .setSampleCount(request.getSampleIndicesCount())
                    .build();
        });
    }

    @Override
    public void evaluate(EvaluateRequest request, StreamObserver<EvaluateResponse> response) {
        reply(response, () -> {
            DenseNetwork network = network(request.getNetworkConfig(), request.getWeightsList());
            int correct = 0;
            double loss = 0;
            for (int index = 0; index < testing.size(); index++) {
                checkCancellation();
                double[] logits = network.logits(testing.pixels(index));
                int target = testing.label(index);
                loss += SoftmaxCrossEntropy.loss(logits, target);
                if (argmax(logits) == target) {
                    correct++;
                }
            }
            return EvaluateResponse.newBuilder()
                    .setLoss(finiteFloat(loss / testing.size()))
                    .setAccuracy((float) correct / testing.size())
                    .setSampleCount(testing.size())
                    .build();
        });
    }

    @Override
    public void recognize(RecognizeRequest request, StreamObserver<RecognizeResponse> response) {
        reply(response, () -> {
            DenseNetwork network = network(request.getNetworkConfig(), request.getWeightsList());
            if (request.getPixelsCount() != MnistDataset.INPUTS) {
                throw new IllegalArgumentException("Expected 784 pixels");
            }
            double[] pixels = new double[MnistDataset.INPUTS];
            for (int index = 0; index < pixels.length; index++) {
                float value = request.getPixels(index);
                if (!Float.isFinite(value) || value < 0 || value > 1) {
                    throw new IllegalArgumentException("Pixels must be finite and in [0, 1]");
                }
                pixels[index] = value;
            }
            RecognizeResponse.Builder result = RecognizeResponse.newBuilder();
            for (double probability : network.probabilities(pixels)) {
                result.addProbabilities(finiteFloat(probability));
            }
            return result.build();
        });
    }

    private static DenseNetwork network(NetworkConfig config, List<Tensor> weights) {
        List<Integer> sizes = config.getLayerSizesList();
        if (sizes.size() < 2 || sizes.getFirst() != MnistDataset.INPUTS
                || sizes.getLast() != MnistDataset.CLASSES) {
            throw new IllegalArgumentException("MNIST expects 784 inputs and 10 output classes");
        }
        return new DenseNetwork(config, weights);
    }

    private static int argmax(double[] values) {
        int max = 0;
        for (int index = 1; index < values.length; index++) {
            if (values[index] > values[max]) {
                max = index;
            }
        }
        return max;
    }

    private static float finiteFloat(double value) {
        float result = (float) value;
        if (!Float.isFinite(result)) {
            throw new IllegalArgumentException("Result cannot be represented as a float");
        }
        return result;
    }

    private static void checkCancellation() {
        if (Context.current().isCancelled()) {
            throw Status.CANCELLED.withDescription("Worker call cancelled").asRuntimeException();
        }
    }

    private static <T> void reply(StreamObserver<T> response, Supplier<T> action) {
        try {
            checkCancellation();
            response.onNext(action.get());
            response.onCompleted();
        } catch (IllegalArgumentException ex) {
            response.onError(Status.INVALID_ARGUMENT.withDescription(ex.getMessage()).asRuntimeException());
        } catch (io.grpc.StatusRuntimeException ex) {
            response.onError(ex);
        } catch (RuntimeException ex) {
            response.onError(Status.INTERNAL.withDescription("Worker computation failed").withCause(ex).asRuntimeException());
        }
    }
}
