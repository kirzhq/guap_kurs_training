package ru.guap.training.worker.math;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SoftmaxCrossEntropyTest {
    @Test
    void uniformPredictionHasLossLogTen() {
        assertEquals(Math.log(10.0), SoftmaxCrossEntropy.loss(new double[10], 7), 1e-12);
    }

    @Test
    void usesTheProbabilityOfTheTargetClass() {
        double[] logits = {Math.log(2.0), Math.log(3.0), Math.log(5.0)};
        assertEquals(-Math.log(0.3), SoftmaxCrossEntropy.loss(logits, 1), 1e-12);
    }

    @Test
    void staysFiniteForLargeLogitsAndVeryUnlikelyTargets() {
        assertEquals(Math.log1p(Math.exp(-2.0)),
                SoftmaxCrossEntropy.loss(new double[]{1000.0, 998.0}, 0), 1e-12);
        assertEquals(2000.0,
                SoftmaxCrossEntropy.loss(new double[]{1000.0, -1000.0}, 1), 1e-12);
        assertTrue(SoftmaxCrossEntropy.loss(new double[]{0.0, -40.0}, 0) > 0.0);
    }

    @Test
    void rejectsAnInvalidClassAndNonFiniteLogits() {
        assertThrows(IllegalArgumentException.class, () -> SoftmaxCrossEntropy.loss(new double[0], 0));
        assertThrows(IllegalArgumentException.class, () -> SoftmaxCrossEntropy.loss(new double[]{1.0}, -1));
        assertThrows(IllegalArgumentException.class, () -> SoftmaxCrossEntropy.loss(new double[]{1.0}, 1));
        assertThrows(IllegalArgumentException.class, () -> SoftmaxCrossEntropy.loss(new double[]{0.0, Double.NaN}, 0));
        assertThrows(IllegalArgumentException.class,
                () -> SoftmaxCrossEntropy.loss(new double[]{Double.POSITIVE_INFINITY}, 0));
    }
}
