package ru.guap.training.worker;

import org.junit.jupiter.api.Test;
import ru.guap.training.grpc.ComputeGradientsRequest;
import ru.guap.training.grpc.CoordinatorGrpc;
import ru.guap.training.grpc.WorkerGrpc;

import static org.junit.jupiter.api.Assertions.assertEquals;

class GrpcContractTest {
    @Test
    void generatesMessagesAndBothGrpcServicesFromTheSharedSchema() throws Exception {
        var request = ComputeGradientsRequest.newBuilder().addSampleIndices(42).build();
        assertEquals(request, ComputeGradientsRequest.parseFrom(request.toByteArray()));
        assertEquals(5, ComputeGradientsRequest.SAMPLE_INDICES_FIELD_NUMBER);
        assertEquals("training.v1.Worker/ComputeGradients", WorkerGrpc.getComputeGradientsMethod().getFullMethodName());
        assertEquals("training.v1.Coordinator/RegisterNode", CoordinatorGrpc.getRegisterNodeMethod().getFullMethodName());
    }
}
