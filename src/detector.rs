//! YOLO11n ONNX MRZ detector (`[1, 3, 640, 640]` -> `[1, 5, 8400]`) with letterbox + NMS.

use anyhow::{anyhow, Result};
use image::{imageops::FilterType, Rgb, RgbImage};
use ort::{environment::Environment, session::Session, value::Tensor};
use serde::Serialize;
use std::path::Path;

const INPUT_SIZE: u32 = 640;

#[derive(Debug, Clone, Serialize)]
pub struct MrzBox {
    pub bbox_xyxy: [f32; 4],
    pub confidence: f32,
}

pub struct MrzDetector {
    session: Session,
    conf_threshold: f32,
    iou_threshold: f32,
}

impl MrzDetector {
    pub fn new(env: &Environment, model_path: &Path, conf_threshold: f32, num_threads: usize) -> Result<Self> {
        let session = Session::builder(env)
            .map_err(|e| anyhow!("{e}"))?
            .with_intra_threads(num_threads.max(1))
            .map_err(|e| anyhow!("{e}"))?
            .with_inter_threads(1)
            .map_err(|e| anyhow!("{e}"))?
            .commit_from_file(model_path)
            .map_err(|e| anyhow!("Failed to load detector ONNX {}: {e}", model_path.display()))?;
        Ok(Self {
            session,
            conf_threshold,
            iou_threshold: 0.45,
        })
    }

    pub fn detect(&mut self, rgb: &RgbImage, conf_override: Option<f32>) -> Result<Vec<MrzBox>> {
        let (orig_w, orig_h) = (rgb.width() as f32, rgb.height() as f32);
        let scale = (INPUT_SIZE as f32 / orig_w).min(INPUT_SIZE as f32 / orig_h);
        let new_w = (orig_w * scale).round().max(1.0) as u32;
        let new_h = (orig_h * scale).round().max(1.0) as u32;
        let pad_x = (INPUT_SIZE - new_w) / 2;
        let pad_y = (INPUT_SIZE - new_h) / 2;

        let resized = image::imageops::resize(rgb, new_w, new_h, FilterType::Triangle);
        let mut canvas = RgbImage::from_pixel(INPUT_SIZE, INPUT_SIZE, Rgb([114, 114, 114]));
        image::imageops::overlay(&mut canvas, &resized, pad_x as i64, pad_y as i64);

        let plane = (INPUT_SIZE * INPUT_SIZE) as usize;
        let mut input = vec![0.0f32; 3 * plane];
        let raw = canvas.as_raw();
        for i in 0..plane {
            input[i] = raw[i * 3] as f32 / 255.0;
            input[plane + i] = raw[i * 3 + 1] as f32 / 255.0;
            input[2 * plane + i] = raw[i * 3 + 2] as f32 / 255.0;
        }

        let tensor = Tensor::from_array(([1usize, 3, INPUT_SIZE as usize, INPUT_SIZE as usize], input))?;
        let outputs = self.session.run(ort::inputs!["images" => tensor])?;
        let (shape, data) = outputs[0].try_extract_tensor::<f32>()?;

        // Expected shape: [1, 5, 8400] -> rows are [cx, cy, w, h, score].
        let anchors = shape[2] as usize;
        let conf_th = conf_override.unwrap_or(self.conf_threshold);
        let mut candidates: Vec<MrzBox> = Vec::new();
        for a in 0..anchors {
            let score = data[4 * anchors + a];
            if score < conf_th {
                continue;
            }
            let cx = data[a];
            let cy = data[anchors + a];
            let bw = data[2 * anchors + a];
            let bh = data[3 * anchors + a];

            let x1 = ((cx - bw * 0.5 - pad_x as f32) / scale).clamp(0.0, orig_w);
            let y1 = ((cy - bh * 0.5 - pad_y as f32) / scale).clamp(0.0, orig_h);
            let x2 = ((cx + bw * 0.5 - pad_x as f32) / scale).clamp(0.0, orig_w);
            let y2 = ((cy + bh * 0.5 - pad_y as f32) / scale).clamp(0.0, orig_h);
            if x2 > x1 + 4.0 && y2 > y1 + 4.0 {
                candidates.push(MrzBox {
                    bbox_xyxy: [x1, y1, x2, y2],
                    confidence: score,
                });
            }
        }

        Ok(nms(candidates, self.iou_threshold))
    }
}

fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = a[2].min(b[2]);
    let iy2 = a[3].min(b[3]);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    inter / (area_a + area_b - inter + 1e-6)
}

fn nms(mut boxes: Vec<MrzBox>, iou_th: f32) -> Vec<MrzBox> {
    boxes.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    let mut kept: Vec<MrzBox> = Vec::new();
    for cand in boxes {
        if kept.iter().all(|k| iou(k.bbox_xyxy, cand.bbox_xyxy) <= iou_th) {
            kept.push(cand);
        }
    }
    kept
}
