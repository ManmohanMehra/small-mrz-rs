//! `small-mrz-rs`: Lightweight CPU-first ONNX Runtime MRZ detector, CRNN+CTC recognizer,
//! and deterministic ICAO 9303 parser/validator (TD1, TD2, TD3).

pub mod detector;
pub mod icao;
pub mod models;
pub mod pipeline;
pub mod recognizer;
pub mod rectify;

pub use icao::{parse_mrz, MrzFields, ParseResult};
pub use models::resolve_model_paths;
pub use pipeline::{MrzPipeline, PipelineResponse, RegionOutput, StageTimingsMs};
