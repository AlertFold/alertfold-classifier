//! These need the model in models/small: README.md says how to train it.

use std::path::Path;

use alertfold_classifier::{Classifier, router};
use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
use serde::Deserialize;
use serde_json::{Value, json};
use tower::ServiceExt;

const MODEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/models/small");

fn classifier() -> Classifier {
    Classifier::load(Path::new(MODEL)).expect("models/small has to be there")
}

#[derive(Deserialize)]
struct Expected {
    text: String,
    probabilities: Vec<f32>,
}

#[test]
fn gives_what_python_gave() {
    let file = std::fs::read(Path::new(MODEL).join("expected.json")).unwrap();
    let expected: Vec<Expected> = serde_json::from_slice(&file).unwrap();
    assert!(expected.len() >= 40);
    let mut classifier = classifier();
    for Expected {
        text,
        probabilities,
    } in expected
    {
        let ours = classifier.probabilities(&text).unwrap();
        for (ours, theirs) in ours.iter().zip(&probabilities) {
            assert!(
                (ours - theirs).abs() < 0.001,
                "{text}: {ours} is not {theirs}"
            );
        }
    }
}

#[test]
fn reads_only_the_start_of_a_long_text() {
    let long = "disk almost full ".repeat(5_000);
    let answer = classifier()
        .classify("NodeFilesystemAlmostOutOfSpace", &long)
        .unwrap();
    assert!((0.0..=1.0).contains(&answer.probability));
}

async fn ask(app: Router, body: String) -> (StatusCode, Vec<u8>) {
    let request = Request::post("/v1/classify")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body))
        .unwrap();
    let response = app.oneshot(request).await.unwrap();
    let status = response.status();
    (
        status,
        to_bytes(response.into_body(), 1 << 20)
            .await
            .unwrap()
            .to_vec(),
    )
}

#[tokio::test]
async fn answers_over_http() {
    let app = router(classifier(), "small");
    let alert = json!({"title": "New release: traefik v3.8.2", "summary": "", "labels": {"ignored": "yes"}});
    let (status, body) = ask(app.clone(), alert.to_string()).await;
    assert_eq!(status, StatusCode::OK);
    let answer: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(answer["nature"], "update");
    assert_eq!(answer["model"], "small");
    assert!(answer["probability"].as_f64().unwrap() > 0.8);

    let health = app
        .oneshot(Request::get("/healthz").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(health.status(), StatusCode::OK);
}

#[tokio::test]
async fn refuses_what_it_cannot_read() {
    let app = router(classifier(), "small");
    let empty = json!({"title": " ", "summary": ""}).to_string();
    assert_eq!(
        ask(app.clone(), empty).await.0,
        StatusCode::UNPROCESSABLE_ENTITY
    );
    let no_title = json!({"summary": "x"}).to_string();
    assert_eq!(
        ask(app.clone(), no_title).await.0,
        StatusCode::UNPROCESSABLE_ENTITY
    );
    assert_eq!(
        ask(app.clone(), "{".into()).await.0,
        StatusCode::BAD_REQUEST
    );
    let huge = json!({"title": "x".repeat(300 * 1024)}).to_string();
    assert_eq!(ask(app, huge).await.0, StatusCode::PAYLOAD_TOO_LARGE);
}

#[tokio::test]
async fn turns_away_what_would_wait_too_long() {
    let app = router(classifier(), "small");
    let body = json!({"title": "Disk full", "summary": "word ".repeat(200)}).to_string();
    let asked: Vec<_> = (0..200)
        .map(|_| tokio::spawn(ask(app.clone(), body.clone())))
        .collect();
    let mut answered = 0;
    let mut refused = 0;
    for one in asked {
        match one.await.unwrap().0 {
            StatusCode::OK => answered += 1,
            StatusCode::SERVICE_UNAVAILABLE => refused += 1,
            other => panic!("{other}"),
        }
    }
    assert!(
        answered > 0 && refused > 0,
        "{answered} answered, {refused} refused"
    );
}
