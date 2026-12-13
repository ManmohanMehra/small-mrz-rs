//! Model path resolution with automatic one-time download into `~/.cache/small-mrz-rs/models/`.

use anyhow::{Context, Result};
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};

const DETECTOR_REL: &str = "models/detector/mrz_yolo11n.onnx";
const RECOGNIZER_REL: &str = "models/recognizer/mrz_crnn.onnx";

const DETECTOR_URL: &str =
    "https://raw.githubusercontent.com/ManmohanMehra/small-mrz-rs/main/models/detector/mrz_yolo11n.onnx";
const RECOGNIZER_URL: &str =
    "https://raw.githubusercontent.com/ManmohanMehra/small-mrz-rs/main/models/recognizer/mrz_crnn.onnx";

fn cache_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        return PathBuf::from(xdg).join("small-mrz-rs");
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".cache").join("small-mrz-rs");
    }
    std::env::temp_dir().join("small-mrz-rs")
}

fn ensure_file(dest: &Path, url: &str) -> Result<()> {
    if dest.is_file() {
        return Ok(());
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create cache dir {}", parent.display()))?;
    }
    eprintln!("Downloading ONNX model to {} ...", dest.display());
    let mut resp = ureq::get(url)
        .call()
        .with_context(|| format!("Failed to download {url}"))?;
    let tmp = dest.with_extension("onnx.part");
    {
        let mut out = File::create(&tmp)?;
        let mut reader = resp.body_mut().as_reader();
        io::copy(&mut reader, &mut out)?;
    }
    fs::rename(&tmp, dest)?;
    Ok(())
}

/// Resolve detector & recognizer ONNX paths:
/// 1. Explicit env vars (`MRZ_DETECTOR_MODEL` / `MRZ_RECOGNIZER_MODEL`) if set
/// 2. Local `./models/...` if running inside a cloned repo or Docker container
/// 3. Auto-download once into `~/.cache/small-mrz-rs/models/...`
pub fn resolve_model_paths() -> Result<(PathBuf, PathBuf)> {
    let env_det = std::env::var("MRZ_DETECTOR_MODEL").ok().map(PathBuf::from);
    let env_rec = std::env::var("MRZ_RECOGNIZER_MODEL").ok().map(PathBuf::from);
    if let (Some(d), Some(r)) = (env_det, env_rec) {
        return Ok((d, r));
    }

    let local_det = PathBuf::from(DETECTOR_REL);
    let local_rec = PathBuf::from(RECOGNIZER_REL);
    if local_det.is_file() && local_rec.is_file() {
        return Ok((local_det, local_rec));
    }

    let base = cache_dir();
    let det = base.join(DETECTOR_REL);
    let rec = base.join(RECOGNIZER_REL);
    ensure_file(&det, DETECTOR_URL)?;
    ensure_file(&rec, RECOGNIZER_URL)?;
    Ok((det, rec))
}
