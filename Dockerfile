FROM golang:1.26 AS build
WORKDIR /app
COPY go.mod go.sum ./
RUN go mod download
COPY cmd/ cmd/
COPY internal/ internal/
COPY pb/ pb/
RUN CGO_ENABLED=0 go build -o /coordinator ./cmd/coordinator

FROM debian:bookworm-slim
COPY --from=build /coordinator /usr/local/bin/coordinator
ENTRYPOINT ["coordinator"]
