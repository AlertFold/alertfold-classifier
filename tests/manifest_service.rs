//! End-to-end verification of `manifest.json` loading, temperature scaling, thresholds, and HTTP API.

use std::path::Path;

use alertfold_classifier::{Classifier, CorrelatorConfig, Manifest, router};
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
use serde::Deserialize;
use serde_json::{Value, json};
use tower::ServiceExt;

const BUNDLE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/onnx_artifacts/ettin17m_v2");

#[derive(Deserialize)]
struct ExpectedRow {
    text: String,
    dedup_emb: Vec<f32>,
    issue_emb: Vec<f32>,
    kind_probs: Vec<f32>,
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

/// Exact identity: softmax(logits / T) == normalize(softmax(logits) ^ (1 / T)).
fn rescale_probs(raw_probs: &[f32], temperature: f32) -> Vec<f32> {
    let inv_t = 1.0_f64 / f64::from(temperature);
    let pows: Vec<f64> = raw_probs
        .iter()
        .map(|&p| f64::from(p.max(1e-30)).powf(inv_t))
        .collect();
    let sum: f64 = pows.iter().sum::<f64>().max(1e-30);
    pows.iter().map(|&v| (v / sum) as f32).collect()
}

#[test]
fn parses_manifest_aliases_and_validates_temperature() {
    let alias_json = json!({
        "model_name": "test-encoder",
        "nature_labels": ["outage", "none"],
        "kind_labels": ["down", "other"],
        "kind_to_nature": {"down": "outage", "other": "none"},
        "dedup_val_thr": 0.71,
        "issue_val_thr": 0.34
    });
    let m: Manifest = serde_json::from_value(alias_json).expect("alias manifest parses");
    m.validate().expect("valid manifest");
    assert_eq!(m.dedup_threshold, 0.71);
    assert_eq!(m.issue_threshold, 0.34);
    assert_eq!(m.kind_temperature, 1.0);

    let cfg = CorrelatorConfig::from_manifest(&m, 3600, 900, 0.005);
    assert_eq!(cfg.dedup_threshold, 0.71);
    assert_eq!(cfg.issue_threshold, 0.34);

    let mut bad = m;
    bad.kind_temperature = 0.0;
    assert!(bad.validate().is_err());
    bad.kind_temperature = -0.5;
    assert!(bad.validate().is_err());
    bad.kind_temperature = f32::NAN;
    assert!(bad.validate().is_err());
}

#[test]
fn validates_manifest_kind_to_nature_mappings() {
    let base_json = json!({
        "model_name": "test-encoder",
        "nature_labels": ["outage", "none"],
        "kind_labels": ["down", "other"],
        "kind_to_nature": {"down": "outage", "other": "none"},
        "dedup_threshold": 0.5,
        "issue_threshold": 0.2
    });
    let mut missing_kind: Manifest =
        serde_json::from_value(base_json.clone()).expect("base manifest parses");
    missing_kind.kind_to_nature.remove("down");
    let err = missing_kind.validate().expect_err("missing kind should fail");
    assert!(
        err.to_string().contains("down"),
        "expected missing kind name in error, got: {err}"
    );

    let mut unknown_nature: Manifest =
        serde_json::from_value(base_json).expect("base manifest parses");
    unknown_nature
        .kind_to_nature
        .insert("down".to_owned(), "nonexistent".to_owned());
    let err = unknown_nature
        .validate()
        .expect_err("unknown nature should fail");
    assert!(
        err.to_string().contains("nonexistent"),
        "expected unknown nature name in error, got: {err}"
    );
}

#[test]
fn loads_ettin17m_v2_manifest_and_matches_temperature_scaled_expected() {
    let bundle = Path::new(BUNDLE);
    assert!(bundle.join("manifest.json").exists(), "bundle missing");

    let mut clf = Classifier::load(bundle).expect("load manifest bundle");
    assert_eq!(clf.model_file(), "model-gather-i8.onnx");

    let manifest = clf.manifest().expect("manifest present").clone();
    assert!((manifest.kind_temperature - 0.9334).abs() < 1e-4);
    assert!((manifest.dedup_threshold - 0.3462).abs() < 1e-4);
    assert!((manifest.issue_threshold - 0.2043).abs() < 1e-4);

    let corr_cfg = clf
        .correlator_config(3600, 900, 0.005)
        .expect("correlator config");
    assert_eq!(corr_cfg.dedup_threshold, manifest.dedup_threshold);
    assert_eq!(corr_cfg.issue_threshold, manifest.issue_threshold);

    let expected: Vec<ExpectedRow> =
        serde_json::from_slice(&std::fs::read(bundle.join("expected.json")).unwrap()).unwrap();
    assert!(expected.len() >= 40);

    let mut max_kind_diff = 0.0_f32;
    let mut min_dedup_cos = 1.0_f64;
    let mut min_issue_cos = 1.0_f64;
    for row in &expected {
        let full = clf.infer_full(&row.text).expect("infer_full");
        min_dedup_cos = min_dedup_cos.min(cosine(&full.dedup_emb, &row.dedup_emb));
        min_issue_cos = min_issue_cos.min(cosine(&full.issue_emb, &row.issue_emb));

        let scaled_expected = rescale_probs(&row.kind_probs, manifest.kind_temperature);
        for (&ours, &theirs) in full.kind_probs.iter().zip(&scaled_expected) {
            max_kind_diff = max_kind_diff.max((ours - theirs).abs());
        }
        let nat_sum: f32 = full.nature_probs.iter().sum();
        assert!((nat_sum - 1.0).abs() < 1e-4, "nature_probs sum={nat_sum}");
    }

    assert!(min_dedup_cos > 0.9999, "min_dedup_cos={min_dedup_cos}");
    assert!(min_issue_cos > 0.9999, "min_issue_cos={min_issue_cos}");
    assert!(max_kind_diff < 5e-4, "max_kind_diff={max_kind_diff}");

    // Confirm Classifier::probabilities returns calibrated nature_probs matching infer_full.
    let p_nat = clf.probabilities(&expected[0].text).expect("probabilities");
    let full0 = clf.infer_full(&expected[0].text).expect("infer_full");
    for (&a, &b) in p_nat.iter().zip(&full0.nature_probs) {
        assert!((a - b).abs() < 1e-6);
    }

    // Confirm explicit model filename override works when fp32 weights are present.
    if bundle.join("model-fp32.onnx").exists() {
        let fp32 = Classifier::load_with_model_file(bundle, Some("model-fp32.onnx"))
            .expect("load fp32 override");
        assert_eq!(fp32.model_file(), "model-fp32.onnx");
    }
}

#[tokio::test]
async fn serves_calibrated_ettin17m_v2_predictions_over_http() {
    let clf = Classifier::load(Path::new(BUNDLE)).expect("load manifest bundle");
    let app = router(clf, "ettin17m_v2");

    let health = app
        .clone()
        .oneshot(Request::get("/healthz").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(health.status(), StatusCode::OK);

    let payload = json!({
        "title": "Nightly backup failed on db-1",
        "summary": "exit code 1"
    });
    let req = Request::post("/v1/classify")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(payload.to_string()))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = to_bytes(resp.into_body(), 1 << 20).await.unwrap();
    let ans: Value = serde_json::from_slice(&body).unwrap();

    assert_eq!(ans["model"], "ettin17m_v2");
    assert!(ans["nature"].as_str().is_some_and(|s| !s.is_empty()));
    assert!(ans["kind"].as_str().is_some_and(|s| !s.is_empty()));
    let prob = ans["probability"].as_f64().unwrap();
    let kprob = ans["kind_probability"].as_f64().unwrap();
    let temp = ans["temperature"].as_f64().unwrap();
    assert!((0.0..=1.0).contains(&prob));
    assert!((0.0..=1.0).contains(&kprob));
    assert!((temp - 0.9334).abs() < 1e-4);
}

#[tokio::test]
async fn handles_empty_and_ansi_only_inputs_cleanly() {
    let mut clf = Classifier::load(Path::new(BUNDLE)).expect("load manifest bundle");
    let err_empty = clf.infer_full("   \n\t  ").expect_err("empty text should error");
    assert!(!err_empty.to_string().is_empty());

    let ansi_only = "\u{1b}[31m\u{1b}[1m\u{1b}[0m";
    let err_ansi = clf
        .infer_full(ansi_only)
        .expect_err("ANSI-only text should error after preprocessing");
    assert!(
        err_ansi.to_string().contains("no tokens"),
        "unexpected error: {err_ansi}"
    );

    let app = router(clf, "ettin17m_v2");
    let req_empty = Request::post("/v1/classify")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(json!({"title": "   ", "summary": ""}).to_string()))
        .unwrap();
    let resp_empty = app.clone().oneshot(req_empty).await.unwrap();
    assert_eq!(resp_empty.status(), StatusCode::UNPROCESSABLE_ENTITY);

    let req_ansi = Request::post("/v1/classify")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(json!({"title": ansi_only, "summary": ""}).to_string()))
        .unwrap();
    let resp_ansi = app.oneshot(req_ansi).await.unwrap();
    assert!(
        matches!(
            resp_ansi.status(),
            StatusCode::OK | StatusCode::UNPROCESSABLE_ENTITY | StatusCode::INTERNAL_SERVER_ERROR
        ),
        "unexpected status: {}",
        resp_ansi.status()
    );
}
