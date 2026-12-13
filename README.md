# small-mrz-rs

[![Crates.io](https://img.shields.io/crates/v/small-mrz-rs?color=orange)](https://crates.io/crates/small-mrz-rs)
[![Python Package](https://img.shields.io/badge/Python%20%2F%20PyPI-small--mrz-blue)](https://github.com/ManmohanMehra/small-mrz)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**High-throughput Rust ONNX Runtime + Axum server for [small-mrz](https://github.com/ManmohanMehra/small-mrz) — CPU-first MRZ detection, CRNN+CTC recognition, and deterministic ICAO 9303 validation (TD1, TD2, TD3).**

Built as a companion systems-engineering server for the Python/PyPI [`small-mrz`](https://pypi.org/project/small-mrz/) package, using the exact same `15.9 MB` ONNX models (`mrz_yolo11n.onnx` + `mrz_crnn.onnx`) with zero Python runtime or GIL.

---

## What is an MRZ?

The **Machine Readable Zone (MRZ)** is the 2–3 line monospaced text block at the bottom of passports, ID cards, and travel documents defined by **ICAO Doc 9303** (printed in OCR-B):

| Format | Typical Application | Layout |
|---|---|---|
| **TD1** | National ID cards, residence permits | 3 lines × 30 characters |
| **TD2** | Certain official travel documents | 2 lines × 36 characters |
| **TD3** | Passports | 2 lines × 44 characters |

Key numeric fields (**document number**, **date of birth**, **expiry date**) carry individual `7-3-1` mod-10 check digits, plus a **composite check digit** across combined fields (name and nationality do not have individual check digits). Check-digit validation is an error-detection mechanism confirming mathematical consistency with ICAO 9303 rules, not a guarantee of OCR perfection or document authenticity.

`small-mrz-rs` runs detection, morphological deskew/segmentation, CRNN+CTC OCR, and ICAO 9303 validation in pure Rust + ONNX Runtime in **~20.7 ms** on CPU.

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

### Install from crates.io (auto-caches ONNX models on first run)
```bash
cargo install small-mrz-rs
small-mrz-rs --image path/to/passport.jpg
```

### Or Use as a Rust Library
```bash
cargo add small-mrz-rs
```
```rust
use small_mrz_rs::{resolve_model_paths, MrzPipeline};

let (det, rec) = resolve_model_paths()?;
let pipeline = MrzPipeline::new(&det, &rec, 2)?;
let result = pipeline.process_bytes(&std::fs::read("passport.jpg")?, None)?;
println!("valid={} format={:?}", result.valid, result.regions.first().map(|r| &r.parse.mrz_format));
```

### HTTP Server (`axum`) + Built-in Web UI
```bash
PORT=7860 MRZ_ORT_THREADS=2 small-mrz-rs
# Open http://127.0.0.1:7860 in your browser, or call the REST API:
curl -X POST http://127.0.0.1:7860/v1/mrz -F "file=@path/to/passport.jpg"
```

### Tests
```bash
cargo test
```

### Docker
```bash
docker build -t small-mrz-rs .
docker run -p 7860:7860 small-mrz-rs
```

## License

MIT — see [LICENSE](LICENSE).
