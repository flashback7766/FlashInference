use flashmoe_core::tokenizer::Tokenizer;
use std::sync::Mutex;

mod chat;
mod engine;
mod models;
mod prompt_cache;
mod status;

use anyhow::Result;
use axum::Json;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use clap::Parser;
use models::ModelInfo;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};
use tower_http::cors::CorsLayer;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(name = "flashmoe-server", version, about = "FlashMoE local control plane")]
struct Args {
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8035)]
    port: u16,
    #[arg(long, env = "FLASHMOE_MODELS_DIR")]
    models_dir: Option<PathBuf>,
    /// Unload the active model after this many seconds of inactivity (0 disables)
    #[arg(long, default_value_t = 1800, env = "FLASHMOE_IDLE_UNLOAD_SECS")]
    idle_unload_secs: u64,
    /// Maximum context length cap (tokens)
    #[arg(long, default_value_t = 32_768, env = "FLASHMOE_MAX_CTX")]
    max_ctx: usize,
}

pub struct AppState {
    pub models: RwLock<Vec<ModelInfo>>,
    pub loaded: RwLock<Option<String>>,
    pub engine: Mutex<Option<engine::EngineHandle>>,
    pub tokenizer: RwLock<Option<std::sync::Arc<Tokenizer>>>,
    pub load_lock: Mutex<()>,
    pub models_dir: PathBuf,
    pub max_ctx: usize,
    pub started: Instant,
    pub last_activity_ms: AtomicU64,
    pub active_requests: AtomicUsize,
}

impl AppState {
    pub fn touch_activity(&self) {
        let ms = self.started.elapsed().as_millis() as u64;
        self.last_activity_ms.store(ms, Ordering::Release);
    }

    pub fn idle_elapsed(&self) -> Duration {
        let now_ms = self.started.elapsed().as_millis() as u64;
        let last_ms = self.last_activity_ms.load(Ordering::Acquire);
        Duration::from_millis(now_ms.saturating_sub(last_ms))
    }
}

pub struct ActiveRequestGuard {
    state: Arc<AppState>,
}

impl ActiveRequestGuard {
    pub fn acquire(state: &Arc<AppState>) -> Self {
        state.active_requests.fetch_add(1, Ordering::AcqRel);
        state.touch_activity();
        Self {
            state: state.clone(),
        }
    }
}

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        self.state.touch_activity();
        self.state.active_requests.fetch_sub(1, Ordering::AcqRel);
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();
    let models_dir = args.models_dir.unwrap_or_else(default_models_dir);
    let scanned = models::scan_models(&models_dir);
    tracing::info!(
        "scanned {} models in {}",
        scanned.len(),
        models_dir.display()
    );

    let state = Arc::new(AppState {
        models: RwLock::new(scanned),
        loaded: RwLock::new(None),
        engine: Mutex::new(None),
        tokenizer: RwLock::new(None),
        load_lock: Mutex::new(()),
        models_dir,
        max_ctx: args.max_ctx,
        started: Instant::now(),
        last_activity_ms: AtomicU64::new(0),
        active_requests: AtomicUsize::new(0),
    });

    if args.idle_unload_secs > 0 {
        let idle_state = state.clone();
        let idle_limit = Duration::from_secs(args.idle_unload_secs);
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(5));
            loop {
                ticker.tick().await;
                if idle_state.active_requests.load(Ordering::Acquire) > 0 {
                    continue;
                }
                if idle_state.loaded.read().unwrap().is_none() {
                    continue;
                }
                if idle_state.idle_elapsed() < idle_limit {
                    continue;
                }
                let task_state = idle_state.clone();
                let _ = tokio::task::spawn_blocking(move || {
                    let Ok(_guard) = task_state.load_lock.try_lock() else {
                        return;
                    };
                    if task_state.active_requests.load(Ordering::Acquire) > 0
                        || task_state.idle_elapsed() < idle_limit
                    {
                        return;
                    }
                    let engine = task_state.engine.lock().unwrap().take();
                    *task_state.tokenizer.write().unwrap() = None;
                    *task_state.loaded.write().unwrap() = None;
                    if let Some(engine) = engine {
                        tracing::info!(
                            "unloading {} after {}s of inactivity",
                            engine.model_id,
                            idle_limit.as_secs()
                        );
                        engine.shutdown();
                    }
                })
                .await;
            }
        });
    }

    let app = Router::new()
        .route("/health", get(health))
        .route("/api/models", get(list_models))
        .route("/api/models/scan", post(scan_models_handler))
        .route("/api/models/{id}/load", post(load_model))
        .route("/api/models/unload", post(unload_model))
        .route("/api/status", get(status_handler))
        .route("/v1/models", get(openai_models))
        .route("/v1/chat/completions", post(chat::completions))
        .with_state(state)
        .layer(CorsLayer::permissive());

    let listener = tokio::net::TcpListener::bind((args.host.as_str(), args.port)).await?;
    tracing::info!("listening on http://{}:{}", args.host, args.port);
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

async fn health() -> &'static str {
    "ok"
}

async fn list_models(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(models_response(&state, false))
}

async fn scan_models_handler(State(state): State<Arc<AppState>>) -> Json<Value> {
    let found = models::scan_models(&state.models_dir);
    tracing::info!("rescan: {} models", found.len());
    *state.models.write().unwrap() = found;
    Json(models_response(&state, true))
}

fn models_response(state: &Arc<AppState>, scanned: bool) -> Value {
    let loaded = state.loaded.read().unwrap().clone();
    let mut models = state.models.read().unwrap().clone();
    for model in &mut models {
        model.loaded = loaded.as_deref() == Some(model.id.as_str());
    }
    json!({
        "root": state.models_dir.to_string_lossy(),
        "scanned": scanned,
        "models": models
    })
}

async fn load_model(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Response {
    let path = {
        let models = state.models.read().unwrap();
        match models.iter().find(|model| model.id == id || model.file_name == id) {
            Some(model) => (model.id.clone(), PathBuf::from(&model.path)),
            None => {
                return (
                    StatusCode::NOT_FOUND,
                    Json(json!({ "error": "model not found", "id": id })),
                )
                    .into_response();
            }
        }
    };

    let task_state = state.clone();
    let (canonical_id, path) = path;
    let result = tokio::task::spawn_blocking(move || {
        load_engine_blocking(&task_state, &canonical_id, &path)
    })
    .await;

    match result {
        Ok(Ok(model)) => Json(json!({
            "state": "loaded",
            "model": model,
            "engine_ready": true
        }))
        .into_response(),
        Ok(Err(error)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": "model load failed", "detail": error })),
        )
            .into_response(),
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": "load task panicked", "detail": error.to_string() })),
        )
            .into_response(),
    }
}

fn find_model_entry(state: &Arc<AppState>, requested: Option<&str>) -> Option<(String, PathBuf)> {
    let lookup = |models: &[ModelInfo]| -> Option<(String, PathBuf)> {
        match requested {
            None | Some("flashmoe") => models
                .first()
                .map(|m| (m.id.clone(), PathBuf::from(&m.path))),
            Some(req) => models
                .iter()
                .find(|m| m.id == req || m.file_name == req)
                .map(|m| (m.id.clone(), PathBuf::from(&m.path))),
        }
    };
    if let Some(found) = lookup(&state.models.read().unwrap()) {
        return Some(found);
    }
    let rescanned = models::scan_models(&state.models_dir);
    let found = lookup(&rescanned);
    *state.models.write().unwrap() = rescanned;
    found
}

pub async fn ensure_model_loaded(
    state: &Arc<AppState>,
    requested: Option<&str>,
) -> std::result::Result<(engine::EngineClient, Arc<Tokenizer>), (StatusCode, String)> {
    {
        let engine = state.engine.lock().unwrap();
        let tokenizer = state.tokenizer.read().unwrap().clone();
        if let (Some(engine), Some(tokenizer)) = (engine.as_ref(), tokenizer) {
            let matches = match requested {
                None | Some("flashmoe") => true,
                Some(req) => {
                    engine.model_id == req
                        || state
                            .models
                            .read()
                            .unwrap()
                            .iter()
                            .any(|m| (m.id == req || m.file_name == req) && m.id == engine.model_id)
                }
            };
            if matches {
                return Ok((engine.client(), tokenizer));
            }
        }
    }

    let Some((canonical_id, path)) = find_model_entry(state, requested) else {
        let msg = match requested {
            Some(req) => format!("model '{req}' not found"),
            None => "no models available to load".to_string(),
        };
        return Err((StatusCode::NOT_FOUND, msg));
    };

    let task_state = state.clone();
    let load_res = tokio::task::spawn_blocking(move || {
        load_engine_blocking(&task_state, &canonical_id, &path)
    })
    .await;

    match load_res {
        Ok(Ok(_)) => {
            let engine = state.engine.lock().unwrap();
            let tokenizer = state.tokenizer.read().unwrap().clone();
            match (engine.as_ref(), tokenizer) {
                (Some(engine), Some(tokenizer)) => Ok((engine.client(), tokenizer)),
                _ => Err((
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "model loaded but engine is unavailable".to_string(),
                )),
            }
        }
        Ok(Err(error)) => Err((StatusCode::INTERNAL_SERVER_ERROR, error)),
        Err(error) => Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("load task panicked: {error}"),
        )),
    }
}

pub fn load_engine_blocking(
    state: &Arc<AppState>,
    id: &str,
    path: &std::path::Path,
) -> std::result::Result<String, String> {
    let _guard = state.load_lock.lock().unwrap();

    if state.loaded.read().unwrap().as_deref() == Some(id) && state.engine.lock().unwrap().is_some() {
        state.touch_activity();
        return Ok(id.to_string());
    }

    // Free the previous model first.  Two 17.5 GiB copies do not fit in 29 GiB
    // and the second allocation would trigger the OOM killer.
    if let Some(engine) = state.engine.lock().unwrap().take() {
        tracing::info!("unloading {} before loading {id}", engine.model_id);
        engine.shutdown();
    }
    *state.tokenizer.write().unwrap() = None;
    *state.loaded.write().unwrap() = None;

    let file = flashmoe_core::gguf::GgufFile::open(path)
        .map_err(|error| format!("{error:#}"))?;
    let tokenizer = Tokenizer::from_gguf(&file).map_err(|error| format!("{error:#}"))?;
    drop(file);
    let tokenizer = std::sync::Arc::new(tokenizer);
    let ctx = engine::model_context_length(path, state.max_ctx);

    tracing::info!("loading {id} with {ctx}-token context");
    let handle = engine::EngineHandle::spawn(
        id.to_string(),
        path.to_path_buf(),
        ctx,
        tokenizer.clone(),
    )
    .map_err(|error| format!("{error:#}"))?;

    *state.tokenizer.write().unwrap() = Some(tokenizer);
    *state.engine.lock().unwrap() = Some(handle);
    *state.loaded.write().unwrap() = Some(id.to_string());
    state.touch_activity();
    tracing::info!("{id} is ready");
    Ok(id.to_string())
}

async fn unload_model(State(state): State<Arc<AppState>>) -> Json<Value> {
    let task_state = state.clone();
    let _ = tokio::task::spawn_blocking(move || {
        let engine = task_state.engine.lock().unwrap().take();
        *task_state.tokenizer.write().unwrap() = None;
        *task_state.loaded.write().unwrap() = None;
        if let Some(engine) = engine {
            engine.shutdown();
        }
    })
    .await;
    Json(json!({ "state": "unloaded", "engine_ready": false }))
}

async fn status_handler(State(state): State<Arc<AppState>>) -> Json<status::Status> {
    let loaded = state.loaded.read().unwrap().clone();
    let ready = state.engine.lock().unwrap().is_some();
    Json(status::collect(loaded, state.started, ready))
}

async fn openai_models(State(state): State<Arc<AppState>>) -> Json<Value> {
    let loaded = state.loaded.read().unwrap().clone();
    let ready = state.engine.lock().unwrap().is_some();
    let models = state.models.read().unwrap().clone();
    let data: Vec<Value> = models
        .iter()
        .map(|model| {
            let mut params = Vec::new();
            if model.reasoning {
                params.push("reasoning");
                if !model.reasoning_efforts.is_empty() {
                    params.push("reasoning_effort");
                }
                params.push("include_reasoning");
            }
            params.extend_from_slice(&[
                "tools",
                "tool_choice",
                "temperature",
                "top_p",
                "max_tokens",
                "seed",
                "stream",
            ]);
            let reasoning_obj = if model.reasoning {
                json!({
                    "supported": true,
                    "allowed_options": model.reasoning_efforts,
                    "supported_efforts": model.reasoning_efforts
                })
            } else {
                json!(false)
            };
            json!({
                "id": model.id,
                "object": "model",
                "created": 0,
                "owned_by": "flashmoe",
                "context_length": model.context_length,
                "reasoning": reasoning_obj,
                "reasoning_efforts": model.reasoning_efforts,
                "capabilities": {
                    "reasoning": model.reasoning,
                    "reasoning_effort": !model.reasoning_efforts.is_empty(),
                    "reasoning_efforts": model.reasoning_efforts,
                    "vision": model.vision,
                    "tools": true
                },
                "supported_parameters": params,
                "meta": {
                    "name": model.name,
                    "arch": model.arch,
                    "quant": model.quant,
                    "vision": model.vision,
                    "reasoning": model.reasoning,
                    "reasoning_efforts": model.reasoning_efforts,
                    "loaded": loaded.as_deref() == Some(model.id.as_str()),
                    "engine_ready": ready
                }
            })
        })
        .collect();
    Json(json!({ "object": "list", "data": data }))
}

fn default_models_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default()
        .join("ai-models")
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    tracing::info!("shutting down");
}
