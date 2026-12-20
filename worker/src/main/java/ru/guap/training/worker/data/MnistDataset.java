package ru.guap.training.worker.data;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.zip.GZIPInputStream;

public final class MnistDataset {
    public static final int INPUTS = 784;
    public static final int CLASSES = 10;
    private static final int IMAGE_MAGIC = 2051;
    private static final int LABEL_MAGIC = 2049;

    private final byte[][] images;
    private final byte[] labels;

    private MnistDataset(byte[][] images, byte[] labels) {
        this.images = images;
        this.labels = labels;
    }

    public static MnistDataset load(Path directory, boolean train) throws IOException {
        String prefix = train ? "train" : "t10k";
        try (DataInputStream images = open(directory, prefix + "-images-idx3-ubyte");
             DataInputStream labels = open(directory, prefix + "-labels-idx1-ubyte")) {
            if (images.readInt() != IMAGE_MAGIC || labels.readInt() != LABEL_MAGIC) {
                throw new IOException("Invalid MNIST IDX file magic number");
            }
            int count = images.readInt();
            int labelCount = labels.readInt();
            int rows = images.readInt();
            int columns = images.readInt();
            if (count != labelCount || count <= 0 || count > 60000 || rows != 28 || columns != 28) {
                throw new IOException("Invalid MNIST dimensions or image/label count");
            }

            byte[][] pixels = new byte[count][INPUTS];
            byte[] classes = new byte[count];
            for (int index = 0; index < count; index++) {
                images.readFully(pixels[index]);
                int label = labels.readUnsignedByte();
                if (label >= CLASSES) {
                    throw new IOException("Invalid MNIST label at index " + index);
                }
                classes[index] = (byte) label;
            }
            if (images.read() != -1 || labels.read() != -1) {
                throw new IOException("Unexpected trailing bytes in MNIST dataset");
            }
            return new MnistDataset(pixels, classes);
        }
    }

    private static DataInputStream open(Path directory, String name) throws IOException {
        Path raw = directory.resolve(name);
        if (Files.isRegularFile(raw)) {
            return new DataInputStream(new BufferedInputStream(Files.newInputStream(raw)));
        }
        InputStream compressed = Files.newInputStream(directory.resolve(name + ".gz"));
        try {
            return new DataInputStream(new BufferedInputStream(new GZIPInputStream(compressed)));
        } catch (IOException failure) {
            compressed.close();
            throw failure;
        }
    }

    public int size() {
        return labels.length;
    }

    public int label(int index) {
        return Byte.toUnsignedInt(labels[index]);
    }

    public double[] pixels(int index) {
        byte[] image = images[index];
        double[] normalized = new double[INPUTS];
        for (int pixel = 0; pixel < INPUTS; pixel++) {
            normalized[pixel] = Byte.toUnsignedInt(image[pixel]) / 255.0;
        }
        return normalized;
    }
}
