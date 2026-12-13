//! CRNN + BiLSTM + CTC ONNX MRZ recognizer (`[B, 1, 48, 576]` -> `[B, 144, 38]`).

use crate::rectify::{normalize_line_to_tensor, LINE_HEIGHT, LINE_WIDTH};
use anyhow::{anyhow, Result};
use image::GrayImage;
use ort::{environment::Environment, session::Session, value::Tensor};
use std::path::Path;

const VOCAB: &[u8] = b"\00123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ<";

pub struct RecognitionResult {
    pub raw_lines: Vec<String>,
    pub mean_confidence: f32,
}

pub struct MrzRecognizer {
    session: Session,
}

impl MrzRecognizer {
    pub fn new(env: &Environment, model_path: &Path, num_threads: usize) -> Result<Self> {
        let session = Session::builder(env)
            .map_err(|e| anyhow!("{e}"))?
            .with_intra_threads(num_threads.max(1))
            .map_err(|e| anyhow!("{e}"))?
            .with_inter_threads(1)
            .map_err(|e| anyhow!("{e}"))?
            .commit_from_file(model_path)
            .map_err(|e| anyhow!("Failed to load recognizer ONNX {}: {e}", model_path.display()))?;
        Ok(Self { session })
    }

    pub fn recognize(&mut self, lines: &[GrayImage]) -> Result<RecognitionResult> {
        if lines.is_empty() {
            return Ok(RecognitionResult {
                raw_lines: vec![],
                mean_confidence: 0.0,
            });
        }
        let batch = lines.len();
        let mut flat = Vec::with_capacity(batch * (LINE_HEIGHT * LINE_WIDTH) as usize);
        for line in lines {
            flat.extend(normalize_line_to_tensor(line));
        }

        let tensor = Tensor::from_array(([batch, 1, LINE_HEIGHT as usize, LINE_WIDTH as usize], flat))?;
        let outputs = self.session.run(ort::inputs!["input" => tensor])?;
        let (shape, logits) = outputs[0].try_extract_tensor::<f32>()?;

        // Expected shape: [B, T=144, C=38]
        let steps = shape[1] as usize;
        let classes = shape[2] as usize;

        let mut raw_lines = Vec::with_capacity(batch);
        let mut conf_sum = 0.0f32;
        for b in 0..batch {
            let mut prev = 0usize;
            let mut text = String::with_capacity(44);
            let mut line_conf = 0.0f32;
            let mut chars = 0usize;

            for t in 0..steps {
                let offset = (b * steps + t) * classes;
                let row = &logits[offset..offset + classes];
                let (best_idx, &best_val) = row
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap_or((0, &0.0));

                if best_idx != 0 && best_idx != prev && best_idx < VOCAB.len() {
                    text.push(VOCAB[best_idx] as char);
                    // Softmax probability for the emitted character
                    let denom: f32 = row.iter().map(|&x| (x - best_val).exp()).sum();
                    line_conf += 1.0 / denom.max(1e-6);
                    chars += 1;
                }
                prev = best_idx;
            }
            if chars > 0 {
                conf_sum += line_conf / (chars as f32);
            }
            raw_lines.push(text);
        }

        Ok(RecognitionResult {
            raw_lines,
            mean_confidence: conf_sum / (batch as f32),
        })
    }
}
