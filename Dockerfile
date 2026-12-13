# Multi-stage CPU-only Rust ONNX Runtime container for small-mrz-rs
FROM rust:1.88-slim AS builder
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends pkg-config libssl-dev \
    && rm -rf /var/lib/apt/lists/*
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo build --release

FROM debian:bookworm-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /app/target/release/small-mrz-rs /app/small-mrz-rs
COPY --from=builder /app/target/release/libonnxruntime*.so* /usr/local/lib/
RUN ldconfig
COPY models ./models
ENV PORT=8080 MRZ_ORT_THREADS=2 \
    MRZ_DETECTOR_MODEL=/app/models/detector/mrz_yolo11n.onnx \
    MRZ_RECOGNIZER_MODEL=/app/models/recognizer/mrz_crnn.onnx
EXPOSE 8080
CMD ["/app/small-mrz-rs"]
