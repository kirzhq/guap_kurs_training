.PHONY: proto proto-java build

proto:
	mkdir -p pb
	protoc -I proto \
		--go_out=pb --go_opt=paths=source_relative \
		--go-grpc_out=pb --go-grpc_opt=paths=source_relative \
		proto/gradflow.proto

proto-java:
	mvn -f worker/pom.xml generate-sources

build:
	go build ./...
