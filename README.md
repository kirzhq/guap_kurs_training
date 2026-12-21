# guap_kurs_training

## Java-воркер

Для сборки модуля `worker` нужны JDK 21 или новее и Maven.

- `make proto-java` генерирует сообщения и gRPC-классы в `worker/target/generated-sources/protobuf` из `proto/gradflow.proto`.
- `mvn -f worker/pom.xml test` генерирует классы, компилирует модуль и запускает тесты.

Для классификации MNIST `SoftmaxCrossEntropy.loss(logits, targetClass)` вычисляет
категориальную кросс-энтропию для одного примера по выходам сети до softmax.
Значение равно `logsumexp(logits) - logits[targetClass]`. В `ComputeGradients`
усредняют значения по своей части батча, а в `Evaluate` по тестовой выборке.

### Запуск настоящего Java-воркера

Из корня репозитория загрузи стандартные IDX-файлы MNIST и собери исполняемый JAR:

```bash
./scripts/download-mnist.sh
mvn -f worker/pom.xml clean package
```

Запуск на локальной машине (после запуска Go-координатора):

```bash
java -jar worker/target/gradflow-worker-0.1.0-SNAPSHOT-all.jar
```

Узел автоматически регистрируется на координаторе, принимает его текущие веса,
выполняет прямой проход, вычисляет средние градиенты обратным дифференцированием
и возвращает их по gRPC. На тестовой части MNIST он измеряет loss/accuracy;
для Recognize возвращает вероятности всех десяти цифр.

Переменные окружения:

| Переменная | По умолчанию |
| --- | --- |
| `COORDINATOR_ADDRESS` | `localhost:50050` |
| `WORKER_PORT` | `50051` |
| `WORKER_ADDRESS` | `localhost:<WORKER_PORT>` |
| `MNIST_DIR` | `data/mnist` |

Для второго локального воркера запусти тот же JAR с `WORKER_PORT=50052`.
Все узлы должны использовать одинаковые файлы MNIST.

### Панель управления

```bash
cd frontend
npm ci
npm run dev
```

Интерфейс доступен по адресу http://127.0.0.1:5173. По умолчанию запросы REST
и WebSocket проксируются к координатору на порту 8080. При необходимости
укажи `GRADFLOW_API_TARGET` для прокси или `VITE_API_BASE` для прямого доступа
к другому API. Для проверки проекта доступны `npm run build` и `go test ./...`.

### Запуск всех компонентов через Docker Compose

```bash
./scripts/download-mnist.sh
docker compose up --build
```

В интерфейсе http://127.0.0.1:5173 можно создать эксперимент, выбрав до двух
узлов. API координатора доступен на http://127.0.0.1:8080.
