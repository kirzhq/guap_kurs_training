package ru.guap.training.worker.math;

import java.util.Objects;

public final class SoftmaxCrossEntropy {
    private SoftmaxCrossEntropy() {
    }

    /** Returns the cross-entropy of one prediction from its logits before softmax. */
    public static double loss(double[] logits, int targetClass) {
        Objects.requireNonNull(logits, "logits");
        if (targetClass < 0 || targetClass >= logits.length) {
            throw new IllegalArgumentException("targetClass must index an element of logits");
        }

        int maxIndex = 0;
        for (int index = 0; index < logits.length; index++) {
            if (!Double.isFinite(logits[index])) {
                throw new IllegalArgumentException("logits must be finite");
            }
            if (logits[index] > logits[maxIndex]) {
                maxIndex = index;
            }
        }

        double max = logits[maxIndex];
        double remainingExponents = 0.0;
        for (int index = 0; index < logits.length; index++) {
            if (index != maxIndex) {
                remainingExponents += Math.exp(logits[index] - max);
            }
        }
        // The omitted maximum contributes exactly one to the sum of exponents.
        return (max - logits[targetClass]) + Math.log1p(remainingExponents);
    }
}
