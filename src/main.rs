//! Axum HTTP server (`GET /`, `GET /health`, `POST /v1/mrz`) + single-image CLI mode.

mod detector;
mod icao;
mod pipeline;
mod recognizer;
mod rectify;

use axum::{
    extract::{Multipart, Path as AxumPath, State},
    http::{header, StatusCode},
    response::{Html, IntoResponse},
    routing::{get, post},
    Json, Router,
};
use pipeline::MrzPipeline;
use serde_json::json;
use std::path::PathBuf;
use std::sync::Arc;

const INDEX_HTML: &str = include_str!("index.html");

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let det_path = PathBuf::from(
        std::env::var("MRZ_DETECTOR_MODEL")
            .unwrap_or_else(|_| "models/detector/mrz_yolo11n.onnx".into()),
    );
    let rec_path = PathBuf::from(
        std::env::var("MRZ_RECOGNIZER_MODEL")
            .unwrap_or_else(|_| "models/recognizer/mrz_crnn.onnx".into()),
    );
    let threads: usize = std::env::var("MRZ_ORT_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);

    let pipeline = Arc::new(MrzPipeline::new(&det_path, &rec_path, threads)?);

    // Quick CLI mode: `small-mrz-rs --image path/to/passport.jpg`
    if let Some(pos) = args.iter().position(|a| a == "--image") {
        let img_path = args.get(pos + 1).expect("Provide path after --image");
        let bytes = std::fs::read(img_path)?;
        let res = pipeline.process_bytes(&bytes, None)?;
        println!("{}", serde_json::to_string_pretty(&res)?);
        return Ok(());
    }

    let port: u16 = std::env::var("PORT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(7860);

    let app = Router::new()
        .route("/", get(index_handler))
        .route("/health", get(health))
        .route("/samples/{name}", get(sample_handler))
        .route("/v1/mrz", post(extract_mrz_handler))
        .with_state(pipeline);

    let addr = format!("0.0.0.0:{port}");
    println!("small-mrz-rs listening on http://{addr}");
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

async fn index_handler() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn sample_handler(AxumPath(name): AxumPath<String>) -> impl IntoResponse {
    // Allowlist strictly plain specimen filenames to prevent path traversal.
    if !matches!(
        name.as_str(),
        "specimen_td3_valid.jpg"
            | "specimen_td1_valid.jpg"
            | "specimen_td1_invalid.jpg"
            | "specimen_non_mrz.jpg"
    ) {
        return (StatusCode::NOT_FOUND, [(header::CONTENT_TYPE, "text/plain")], Vec::new());
    }
    let path = PathBuf::from("samples").join(&name);
    match std::fs::read(&path) {
        Ok(bytes) => (StatusCode::OK, [(header::CONTENT_TYPE, "image/jpeg")], bytes),
        Err(_) => (StatusCode::NOT_FOUND, [(header::CONTENT_TYPE, "text/plain")], Vec::new()),
    }
}

async fn health() -> impl IntoResponse {
    Json(json!({
        "status": "ok",
        "runtime": "rust-ort-axum",
        "detector": "mrz_yolo11n.onnx",
        "recognizer": "mrz_crnn.onnx"
    }))
}

async fn extract_mrz_handler(
    State(pipeline): State<Arc<MrzPipeline>>,
    mut multipart: Multipart,
) -> impl IntoResponse {
    while let Ok(Some(field)) = multipart.next_field().await {
        if field.name() == Some("file") {
            let bytes = match field.bytes().await {
                Ok(b) => b,
                Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"detail": e.to_string()}))),
            };
            let p = Arc::clone(&pipeline);
            let res = tokio::task::spawn_blocking(move || p.process_bytes(&bytes, None)).await;
            return match res {
                Ok(Ok(out)) => (StatusCode::OK, Json(json!(out))),
                Ok(Err(e)) => (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({"detail": e.to_string()}))),
                Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"detail": e.to_string()}))),
            };
        }
    }
    (StatusCode::BAD_REQUEST, Json(json!({"detail": "Missing multipart 'file' field."})))
}
