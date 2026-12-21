FROM maven:3.9-eclipse-temurin-21 AS build
WORKDIR /app
COPY proto/ proto/
COPY worker/pom.xml worker/pom.xml
COPY worker/src/ worker/src/
RUN mvn -B -f worker/pom.xml package -DskipTests

FROM eclipse-temurin:21-jre
WORKDIR /app
COPY --from=build /app/worker/target/gradflow-worker-*-all.jar worker.jar
ENTRYPOINT ["java", "-jar", "/app/worker.jar"]
