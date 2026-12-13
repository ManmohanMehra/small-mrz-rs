//! Axum HTTP server (`GET /health`, `POST /v1/mrz`) + single-image CLI mode.

mod detector;
mod icao;
mod pipeline;
mod recognizer;
mod rectify;

use axum::{
    extract::{Multipart, State},
    http::StatusCode,
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use pipeline::MrzPipeline;
use serde_json::json;
use std::path::PathBuf;
use std::sync::Arc;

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
        .unwrap_or(8080);

    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/mrz", post(extract_mrz_handler))
        .with_state(pipeline);

    let addr = format!("127.0.0.1:{port}");
    println!("small-mrz-rs listening on http://{addr}");
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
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
