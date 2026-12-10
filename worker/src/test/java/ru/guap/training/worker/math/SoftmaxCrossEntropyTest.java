package ru.guap.training.worker.math;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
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

    @Test
    void gradientMatchesCentralDifferences() {
        double[] logits = {0.7, -1.2, 2.4};
        double step = 1e-5;
        double[] gradient = SoftmaxCrossEntropy.gradient(logits, 1);

        for (int index = 0; index < logits.length; index++) {
            double[] left = logits.clone();
            double[] right = logits.clone();
            left[index] -= step;
            right[index] += step;
            double approximation = (SoftmaxCrossEntropy.loss(right, 1)
                    - SoftmaxCrossEntropy.loss(left, 1)) / (2 * step);
            assertEquals(approximation, gradient[index], 1e-9);
        }
        assertArrayEquals(new double[]{0.7, -1.2, 2.4}, logits, 0.0);
    }

    @Test
    void gradientRetainsSmallDerivativesForAConfidentPrediction() {
        double tail = Math.exp(-40.0);
        double[] logits = {1000.0, 960.0};

        assertArrayEquals(new double[]{-tail, tail},
                SoftmaxCrossEntropy.gradient(logits, 0), 1e-30);
        assertArrayEquals(new double[]{1.0, -1.0},
                SoftmaxCrossEntropy.gradient(logits, 1), 1e-15);
    }
}
