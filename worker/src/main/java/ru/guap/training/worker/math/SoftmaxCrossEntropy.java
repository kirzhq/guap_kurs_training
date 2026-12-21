package ru.guap.training.worker.math;

import java.util.Objects;

public final class SoftmaxCrossEntropy {
    private SoftmaxCrossEntropy() {
    }

    /** Returns the cross-entropy of one prediction from its logits before softmax. */
    public static double loss(double[] logits, int targetClass) {
        int maxIndex = validateAndFindMaxIndex(logits, targetClass);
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

    /** Returns the derivative of one example's loss with respect to each logit. */
    public static double[] gradient(double[] logits, int targetClass) {
        int maxIndex = validateAndFindMaxIndex(logits, targetClass);
        double max = logits[maxIndex];
        double[] gradient = new double[logits.length];

        double otherExponents = 0.0;
        for (int index = 0; index < logits.length; index++) {
            if (index != targetClass) {
                gradient[index] = Math.exp(logits[index] - max);
                otherExponents += gradient[index];
            }
        }

        double total = otherExponents + Math.exp(logits[targetClass] - max);
        // Using the other classes avoids cancellation when the target probability rounds to one.
        gradient[targetClass] = -otherExponents;
        for (int index = 0; index < gradient.length; index++) {
            gradient[index] /= total;
        }
        return gradient;
    }

    private static int validateAndFindMaxIndex(double[] logits, int targetClass) {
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
        return maxIndex;
    }
}
