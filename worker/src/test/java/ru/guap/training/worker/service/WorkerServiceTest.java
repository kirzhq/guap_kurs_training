package ru.guap.training.worker.service;

import io.grpc.ManagedChannel;
import io.grpc.ManagedChannelBuilder;
import io.grpc.Server;
import io.grpc.ServerBuilder;
import io.grpc.Status;
import io.grpc.StatusRuntimeException;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import ru.guap.training.grpc.*;
import ru.guap.training.worker.data.MnistDataset;

import java.io.DataOutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.*;

class WorkerServiceTest {
    @TempDir
    Path directory;

    private void writeDataset(String prefix) throws Exception {
        try (var images = new DataOutputStream(Files.newOutputStream(directory.resolve(prefix + "-images-idx3-ubyte")));
             var labels = new DataOutputStream(Files.newOutputStream(directory.resolve(prefix + "-labels-idx1-ubyte")))) {
            images.writeInt(2051);
            images.writeInt(2);
            images.writeInt(28);
            images.writeInt(28);
            labels.writeInt(2049);
            labels.writeInt(2);
            byte[] image = new byte[784];
            image[0] = (byte) 255;
            images.write(image);
            images.write(new byte[784]);
            labels.writeByte(0);
            labels.writeByte(1);
        }
    }

    @Test
    void servesAllFourRpcMethodsAndValidatesIndices() throws Exception {
        writeDataset("train");
        writeDataset("t10k");
        MnistDataset train = MnistDataset.load(directory, true);
        MnistDataset test = MnistDataset.load(directory, false);
        assertEquals(1.0, train.pixels(0)[0]);

        Server server = ServerBuilder.forPort(0).addService(new WorkerService(train, test)).build().start();
        ManagedChannel channel = ManagedChannelBuilder.forAddress("127.0.0.1", server.getPort())
                .usePlaintext().build();
        try {
            var client = WorkerGrpc.newBlockingStub(channel).withDeadlineAfter(5, TimeUnit.SECONDS);
            assertNotNull(client.ping(PingRequest.getDefaultInstance()));
            var config = NetworkConfig.newBuilder().addAllLayerSizes(List.of(784, 10))
                    .setActivation(Activation.ACTIVATION_RELU).build();
            var weights = Tensor.newBuilder().setName("W1").addAllShape(List.of(10, 784));
            for (int i = 0; i < 10 * 784; i++) {
                weights.addData(0);
            }
            var bias = Tensor.newBuilder().setName("b1").addShape(10);
            for (int i = 0; i < 10; i++) {
                bias.addData(0);
            }
            var parameters = List.of(weights.build(), bias.build());
            var request = ComputeGradientsRequest.newBuilder().setNetworkConfig(config).addAllWeights(parameters)
                    .addSampleIndices(0).addSampleIndices(1).build();
            var gradient = client.computeGradients(request);
            assertEquals(2, gradient.getSampleCount());
            assertEquals(Math.log(10), gradient.getLoss(), 1e-6);
            assertEquals(-0.45, gradient.getGradients(0).getData(0), 1e-6);
            assertEquals(0.05, gradient.getGradients(0).getData(784), 1e-6);
            assertEquals(-0.4, gradient.getGradients(1).getData(0), 1e-6);
            var evaluation = client.evaluate(EvaluateRequest.newBuilder().setNetworkConfig(config)
                    .addAllWeights(parameters).build());
            assertEquals(2, evaluation.getSampleCount());
            assertEquals(0.5, evaluation.getAccuracy(), 1e-6);
            var recognition = RecognizeRequest.newBuilder().setNetworkConfig(config).addAllWeights(parameters);
            for (int i = 0; i < 784; i++) {
                recognition.addPixels(0);
            }
            assertEquals(10, client.recognize(recognition.build()).getProbabilitiesCount());
            assertEquals(0.1, client.recognize(recognition.build()).getProbabilities(0), 1e-6);
            var error = assertThrows(StatusRuntimeException.class, () -> client.computeGradients(
                    request.toBuilder().clearSampleIndices().addSampleIndices(2).build()));
            assertEquals(Status.Code.INVALID_ARGUMENT, error.getStatus().getCode());
        } finally {
            channel.shutdownNow().awaitTermination(5, TimeUnit.SECONDS);
            server.shutdownNow().awaitTermination(5, TimeUnit.SECONDS);
        }
    }
}
