# guap_kurs_training

## Java-воркер

Для сборки модуля `worker` нужны JDK 21 или новее и Maven.

- `make proto-java` генерирует сообщения и gRPC-классы в `worker/target/generated-sources/protobuf` из `proto/gradflow.proto`.
- `mvn -f worker/pom.xml test` генерирует классы, компилирует модуль и запускает тесты.

Для классификации MNIST `SoftmaxCrossEntropy.loss(logits, targetClass)` вычисляет
категориальную кросс-энтропию для одного примера по выходам сети до softmax.
Значение равно `logsumexp(logits) - logits[targetClass]`. В `ComputeGradients`
усредняют значения по своей части батча, а в `Evaluate` по тестовой выборке.
