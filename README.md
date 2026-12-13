# small-mrz-rs

**High-throughput Rust ONNX Runtime + Axum server for [small-mrz](https://github.com/ManmohanMehra/small-mrz) — CPU-first MRZ detection, CRNN+CTC recognition, and deterministic ICAO 9303 validation (TD1, TD2, TD3).**

Built as a companion systems-engineering server for the Python/PyPI [`small-mrz`](https://pypi.org/project/small-mrz/) package, using the exact same `15.9 MB` ONNX models (`mrz_yolo11n.onnx` + `mrz_crnn.onnx`) with zero Python runtime or GIL.

---

## Benchmarks: Rust (`small-mrz-rs`) vs. Python (`small-mrz`)

Measured on Apple Silicon CPU (`MRZ_ORT_THREADS=2`, same ONNX models, Dutch TD3 passport specimen, 40 sequential + 40 concurrent requests across 4 workers):

| Metric | Python (`FastAPI + onnxruntime`) | Rust (`axum + ort`) | Improvement |
|---|---:|---:|---:|
| **Sequential Mean Latency** | `47.73 ms` (`p95: 48.27 ms`) | **`20.67 ms`** (`p95: 20.91 ms`) | **2.31x faster** |
| **Sequential Throughput** | `20.95 RPS` | **`48.38 RPS`** | **2.31x higher** |
| **4-Worker Concurrent RPS** | `20.92 RPS` (`p95: 202.92 ms`) | **`78.95 RPS`** (`p95: 53.24 ms`) | **3.77x higher** |
| **Idle Memory (RSS)** | `129.1 MB` | **`82.2 MB`** | **36% less RAM** |
| **Peak Memory Under Load** | `320.9 MB` | **`198.8 MB`** | **38% less RAM** |

---

## Features

- **Pure Rust + ONNX Runtime (`ort`):** YOLO11n detection, morphological blackhat+Otsu stroke extraction, coarse-to-fine skew deskewing, 2/3-line projection segmentation, and CRNN+BiLSTM+CTC greedy decoding.
- **Deterministic ICAO 9303 validation:** TD1 (3×30), TD2 (2×36), and TD3 (2×44) check digits (`7-3-1`), filler-length alignment, and traceable numeric OCR repair while preserving `raw_lines`.
- **Both HTTP API & CLI:** Built-in `axum` REST server (`GET /health`, `POST /v1/mrz`) and single-image CLI (`--image`).

---

## Quickstart

```bash
cargo build --release
```

### 1. Single-Image CLI
```bash
./target/release/small-mrz-rs --image path/to/passport.jpg
```

### 2. HTTP Server (`axum`)
```bash
PORT=8080 MRZ_ORT_THREADS=2 ./target/release/small-mrz-rs
```

```bash
curl -X POST http://127.0.0.1:8080/v1/mrz -F "file=@path/to/passport.jpg"
```

### 3. Tests
```bash
cargo test
```

### 4. Docker
```bash
docker build -t small-mrz-rs .
docker run -p 8080:8080 small-mrz-rs
```

## License

MIT — see [LICENSE](LICENSE).
