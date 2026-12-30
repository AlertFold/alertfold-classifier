use std::{sync::Arc, time::Duration};

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    routing::{get, post},
};
use serde::{Deserialize, Serialize};
use tokio::{
    sync::{Mutex, Semaphore},
    time::timeout,
};

use crate::{Classifier, NoText};

/// An alert is far smaller, and the model only reads its first words.
const LARGEST_BODY: usize = 256 * 1024;
/// AlertFold stops waiting soon after this, so a later answer is of no use.
const LONGEST_WAIT: Duration = Duration::from_millis(200);
const MOST_WAITING: usize = 64;

#[derive(Clone)]
struct Service {
    classifier: Arc<Mutex<Classifier>>,
    waiting: Arc<Semaphore>,
    model: Arc<str>,
}

#[derive(Deserialize)]
struct Request {
    title: String,
    #[serde(default)]
    summary: String,
}

#[derive(Serialize)]
struct Response {
    nature: String,
    probability: f32,
    model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    kind_probability: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
}

/// `model` is the name that answers give.
pub fn router(classifier: Classifier, model: &str) -> Router {
    Router::new()
        .route("/healthz", get(async || "ok"))
        .route("/v1/classify", post(classify))
        .layer(DefaultBodyLimit::max(LARGEST_BODY))
        .with_state(Service {
            classifier: Arc::new(Mutex::new(classifier)),
            waiting: Arc::new(Semaphore::new(MOST_WAITING)),
            model: model.into(),
        })
}

async fn classify(
    State(service): State<Service>,
    Json(request): Json<Request>,
) -> Result<Json<Response>, (StatusCode, &'static str)> {
    let no_text = (StatusCode::UNPROCESSABLE_ENTITY, "the alert has no text");
    if request.title.trim().is_empty() && request.summary.trim().is_empty() {
        return Err(no_text);
    }
    let busy = (StatusCode::SERVICE_UNAVAILABLE, "too many alerts at once");
    let _place = service.waiting.try_acquire().map_err(|_| busy)?;
    let mut classifier = timeout(LONGEST_WAIT, service.classifier.lock_owned())
        .await
        .map_err(|_| busy)?;
    let answer =
        tokio::task::spawn_blocking(move || classifier.classify(&request.title, &request.summary))
            .await;
    match answer {
        Ok(Ok(answer)) => Ok(Json(Response {
            nature: answer.nature,
            probability: answer.probability,
            model: service.model.to_string(),
            kind: answer.kind,
            kind_probability: answer.kind_probability,
            temperature: answer.temperature,
        })),
        // Only escape codes, for example.
        Ok(Err(error)) if error.is::<NoText>() => Err(no_text),
        Ok(Err(error)) => {
            tracing::error!(%error, "the model failed");
            Err((StatusCode::INTERNAL_SERVER_ERROR, "the model failed"))
        }
        Err(error) => {
            tracing::error!(%error, "the model stopped");
            Err((StatusCode::INTERNAL_SERVER_ERROR, "the model failed"))
        }
    }
}
