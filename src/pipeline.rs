//! End-to-end Rust MRZ pipeline connecting Detector, Rectification, Recognizer, and ICAO 9303.

use crate::detector::{MrzBox, MrzDetector};
use crate::icao::{parse_mrz, ParseResult};
use crate::recognizer::MrzRecognizer;
use crate::rectify::{crop_mrz_gray, deskew_gray, segment_lines};
use anyhow::{Context, Result};
use serde::Serialize;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

#[derive(Debug, Clone, Serialize)]
pub struct StageTimingsMs {
    pub preprocess_ms: f64,
    pub detection_ms: f64,
    pub rectification_ms: f64,
    pub recognition_ms: f64,
    pub validation_ms: f64,
    pub total_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct RegionOutput {
    pub detection: MrzBox,
    pub raw_lines: Vec<String>,
    pub recognition_confidence: f32,
    pub parse: ParseResult,
}

#[derive(Debug, Clone, Serialize)]
pub struct PipelineResponse {
    pub mrz_detected: bool,
    pub valid: bool,
    pub regions: Vec<RegionOutput>,
    pub timings_ms: StageTimingsMs,
}

pub struct MrzPipeline {
    detector: Mutex<MrzDetector>,
    recognizer: Mutex<MrzRecognizer>,
}

impl MrzPipeline {
    pub fn new(detector_path: &Path, recognizer_path: &Path, num_threads: usize) -> Result<Self> {
        let env = ort::init()
            .with_name("small-mrz-rs")
            .build()
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(Self {
            detector: Mutex::new(MrzDetector::new(&env, detector_path, 0.25, num_threads)?),
            recognizer: Mutex::new(MrzRecognizer::new(&env, recognizer_path, num_threads)?),
        })
    }

    pub fn process_bytes(&self, bytes: &[u8], conf_override: Option<f32>) -> Result<PipelineResponse> {
        let t0 = Instant::now();

        let t_pre = Instant::now();
        let img = image::load_from_memory(bytes)
            .context("Failed to decode input image bytes")?
            .to_rgb8();
        let preprocess_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

        let t_det = Instant::now();
        let boxes = self
            .detector
            .lock()
            .expect("detector mutex poisoned")
            .detect(&img, conf_override)?;
        let detection_ms = t_det.elapsed().as_secs_f64() * 1000.0;

        let mut rect_ms = 0.0;
        let mut rec_ms = 0.0;
        let mut val_ms = 0.0;
        let mut regions = Vec::with_capacity(boxes.len());

        for b in boxes {
            let t_rect = Instant::now();
            let crop = crop_mrz_gray(&img, b.bbox_xyxy);
            let (leveled, _skew_deg) = deskew_gray(&crop);
            let lines = segment_lines(&leveled, None);
            rect_ms += t_rect.elapsed().as_secs_f64() * 1000.0;

            let t_rec = Instant::now();
            let mut rec = self
                .recognizer
                .lock()
                .expect("recognizer mutex poisoned")
                .recognize(&lines)?;
            rec_ms += t_rec.elapsed().as_secs_f64() * 1000.0;

            let t_val = Instant::now();
            let mut parsed = parse_mrz(&rec.raw_lines);
            // Zero-extra-inference 3->2 line fallback for tilted TD3 boxes.
            if !parsed.valid && rec.raw_lines.len() == 3 {
                for (s, e) in [(1usize, 3usize), (0, 2)] {
                    let cand = parse_mrz(&rec.raw_lines[s..e]);
                    if cand.valid {
                        rec.raw_lines = rec.raw_lines[s..e].to_vec();
                        parsed = cand;
                        break;
                    }
                }
            }
            val_ms += t_val.elapsed().as_secs_f64() * 1000.0;

            // Borderline aspect-ratio safety net (3.6..7.2): try alternate 2-vs-3 split.
            let aspect = leveled.width() as f32 / leveled.height().max(1) as f32;
            if !parsed.valid && (3.6..=7.2).contains(&aspect) {
                let alt_n = if lines.len() == 2 { 3 } else { 2 };
                let t_alt_rect = Instant::now();
                let alt_lines = segment_lines(&leveled, Some(alt_n));
                rect_ms += t_alt_rect.elapsed().as_secs_f64() * 1000.0;

                let t_alt_rec = Instant::now();
                let alt_rec = self
                    .recognizer
                    .lock()
                    .expect("recognizer mutex poisoned")
                    .recognize(&alt_lines)?;
                rec_ms += t_alt_rec.elapsed().as_secs_f64() * 1000.0;

                let t_alt_val = Instant::now();
                let alt_parsed = parse_mrz(&alt_rec.raw_lines);
                val_ms += t_alt_val.elapsed().as_secs_f64() * 1000.0;

                let prim_ok = parsed.checksums.values().filter(|&&v| v).count();
                let alt_ok = alt_parsed.checksums.values().filter(|&&v| v).count();
                if alt_parsed.valid || (!parsed.valid && alt_ok > prim_ok) {
                    rec = alt_rec;
                    parsed = alt_parsed;
                }
            }

            regions.push(RegionOutput {
                detection: b,
                raw_lines: rec.raw_lines,
                recognition_confidence: rec.mean_confidence,
                parse: parsed,
            });
        }

        let mrz_detected = !regions.is_empty();
        let valid = regions.iter().any(|r| r.parse.valid);
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;

        Ok(PipelineResponse {
            mrz_detected,
            valid,
            regions,
            timings_ms: StageTimingsMs {
                preprocess_ms: (preprocess_ms * 100.0).round() / 100.0,
                detection_ms: (detection_ms * 100.0).round() / 100.0,
                rectification_ms: (rect_ms * 100.0).round() / 100.0,
                recognition_ms: (rec_ms * 100.0).round() / 100.0,
                validation_ms: (val_ms * 100.0).round() / 100.0,
                total_ms: (total_ms * 100.0).round() / 100.0,
            },
        })
    }
}
