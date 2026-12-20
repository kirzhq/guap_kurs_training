package ru.guap.training.worker;

import io.grpc.ManagedChannel;
import io.grpc.ManagedChannelBuilder;
import io.grpc.Server;
import io.grpc.ServerBuilder;
import io.grpc.StatusRuntimeException;
import ru.guap.training.grpc.CoordinatorGrpc;
import ru.guap.training.grpc.RegisterNodeRequest;
import ru.guap.training.worker.data.MnistDataset;
import ru.guap.training.worker.service.WorkerService;

import java.nio.file.Path;
import java.util.concurrent.TimeUnit;

public final class WorkerMain {
    private WorkerMain() {}

    public static void main(String[] args) throws Exception {
        Path directory = Path.of(environment("MNIST_DIR", "data/mnist"));
        MnistDataset training = MnistDataset.load(directory, true);
        MnistDataset testing = MnistDataset.load(directory, false);
        if (training.size() != 60000 || testing.size() != 10000) {
            throw new IllegalArgumentException("Expected MNIST train/test counts 60000/10000");
        }
        int port = Integer.parseInt(environment("WORKER_PORT", "50051"));
        String address = environment("WORKER_ADDRESS", "localhost:" + port);
        String coordinator = environment("COORDINATOR_ADDRESS", "localhost:50050");

        Server server = ServerBuilder.forPort(port)
                .maxInboundMessageSize(32 * 1024 * 1024)
                .addService(new WorkerService(training, testing))
                .build()
                .start();
        ManagedChannel channel = ManagedChannelBuilder.forTarget(coordinator).usePlaintext().build();
        Runtime.getRuntime().addShutdownHook(new Thread(() -> {
            channel.shutdownNow();
            server.shutdownNow();
        }));
        System.out.printf("Java worker listening on %d, MNIST %d/%d%n", port, training.size(), testing.size());
        try {
            register(channel, address);
            server.awaitTermination();
        } finally {
            channel.shutdownNow();
            server.shutdownNow();
        }
    }

    private static void register(ManagedChannel channel, String address) throws InterruptedException {
        var client = CoordinatorGrpc.newBlockingStub(channel);
        while (!channel.isShutdown()) {
            try {
                var response = client.withDeadlineAfter(2, TimeUnit.SECONDS).registerNode(
                        RegisterNodeRequest.newBuilder().setAddress(address).build());
                System.out.println("Registered as node " + response.getNodeId());
                return;
            } catch (StatusRuntimeException failure) {
                System.err.println("Registration failed: " + failure.getStatus() + "; retrying");
                Thread.sleep(1000);
            }
        }
    }

    private static String environment(String key, String fallback) {
        return System.getenv().getOrDefault(key, fallback);
    }
}
