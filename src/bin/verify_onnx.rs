//! Rust ONNX parity & single-core latency gate for exported AlertFold multi-task bundles.
//!
//! Usage:
//!   OMP_NUM_THREADS=1 cargo run --release --bin verify_onnx -- \
//!     --bundle onnx_artifacts/ettin17m_v1 --model model-gather-i8.onnx

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use alertfold_classifier::{fit_token_ids, mask_message};
use ort::{ep, session::Session, value::Tensor};
use serde::{Deserialize, Serialize};
use tokenizers::{EncodeOptions, Tokenizer};

type Error = Box<dyn std::error::Error + Send + Sync>;

#[derive(Deserialize)]
struct Manifest {
    model_name: String,
    nature_labels: Vec<String>,
    kind_labels: Vec<String>,
    kind_to_nature: BTreeMap<String, String>,
    preprocess: PreprocessCfg,
}

#[derive(Deserialize)]
struct PreprocessCfg {
    max_length: usize,
    head_tokens: usize,
    tail_tokens: usize,
}

#[derive(Deserialize)]
struct ExpectedRow {
    text: String,
    dedup_emb: Vec<f32>,
    issue_emb: Vec<f32>,
    kind_probs: Vec<f32>,
    nature_probs: Vec<f32>,
}

#[derive(Serialize)]
struct LatencyStats {
    seq_len: usize,
    iters: usize,
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
}

#[derive(Serialize)]
struct VerifyReport {
    bundle: String,
    model: String,
    model_name: String,
    rows_checked: usize,
    tokenizer_mode: String,
    dedup_min_cos: f64,
    issue_min_cos: f64,
    max_norm_err: f64,
    max_kind_prob_diff: f64,
    max_nature_prob_diff: f64,
    /// `passed`, `failed`, or `skipped` when there was no tokenizer to compare with.
    parity: &'static str,
    parity_passed: bool,
    latency_48: LatencyStats,
    latency_256: LatencyStats,
    warnings: Vec<String>,
}

struct Args {
    bundle: PathBuf,
    model: String,
    bench_iters: usize,
    warmup: usize,
    min_cos: f64,
    max_prob_diff: f64,
    max_norm_err: f64,
    allow_missing_tokenizer: bool,
    out_json: Option<PathBuf>,
}

fn parse_args() -> Result<Args, Error> {
    let mut bundle: Option<PathBuf> = None;
    let mut model = "model-gather-i8.onnx".to_owned();
    let mut bench_iters: usize = 200;
    let mut warmup: usize = 15;
    let mut min_cos: f64 = 0.995;
    let mut max_prob_diff: f64 = 0.02;
    let mut max_norm_err: f64 = 1e-3;
    let mut allow_missing_tokenizer = false;
    let mut out_json: Option<PathBuf> = None;

    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--bundle" => bundle = Some(PathBuf::from(it.next().ok_or("missing --bundle value")?)),
            "--model" => model = it.next().ok_or("missing --model value")?,
            "--bench-iters" => bench_iters = it.next().ok_or("missing --bench-iters")?.parse()?,
            "--warmup" => warmup = it.next().ok_or("missing --warmup")?.parse()?,
            "--min-cos" => min_cos = it.next().ok_or("missing --min-cos")?.parse()?,
            "--max-prob-diff" => {
                max_prob_diff = it.next().ok_or("missing --max-prob-diff")?.parse()?;
            }
            "--max-norm-err" => max_norm_err = it.next().ok_or("missing --max-norm-err")?.parse()?,
            "--allow-missing-tokenizer" => allow_missing_tokenizer = true,
            "--out-json" => {
                out_json = Some(PathBuf::from(it.next().ok_or("missing --out-json value")?));
            }
            "-h" | "--help" => {
                println!(
                    "Usage: verify_onnx --bundle <dir> [--model model-gather-i8.onnx] \
                     [--bench-iters 200] [--warmup 15] [--min-cos 0.995] \
                     [--max-prob-diff 0.02] [--out-json path] [--allow-missing-tokenizer]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}").into()),
        }
    }

    Ok(Args {
        bundle: bundle.ok_or("--bundle is required")?,
        model,
        bench_iters,
        warmup,
        min_cos,
        max_prob_diff,
        max_norm_err,
        allow_missing_tokenizer,
        out_json,
    })
}

fn build_session(model_path: &Path) -> ort::Result<Session> {
    let environment = ort::init().with_telemetry(false).build()?;
    Session::builder(&environment)?
        .with_intra_threads(1)?
        .with_inter_threads(1)?
        .with_intra_op_spinning(false)?
        .with_memory_pattern(false)?
        .with_execution_providers([ep::CPU::default().with_arena_allocator(false).build()])?
        .commit_from_file(model_path)
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let highest = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let powers: Vec<f32> = logits.iter().map(|l| (l - highest).exp()).collect();
    let sum: f32 = powers.iter().sum::<f32>().max(1e-12);
    powers.iter().map(|p| p / sum).collect()
}

fn rollup_nature_probs(kind_probs: &[f32], manifest: &Manifest) -> Vec<f32> {
    let mut nat_probs = vec![0.0_f32; manifest.nature_labels.len()];
    for (k_idx, k_name) in manifest.kind_labels.iter().enumerate() {
        if let Some(n_name) = manifest.kind_to_nature.get(k_name)
            && let Some(n_idx) = manifest.nature_labels.iter().position(|x| x == n_name)
            && let Some(&p) = kind_probs.get(k_idx)
        {
            nat_probs[n_idx] += p;
        }
    }
    nat_probs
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

fn l2_norm_err(v: &[f32]) -> f64 {
    let sq: f64 = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    (sq.sqrt() - 1.0).abs()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).abs())
        .fold(0.0_f64, f64::max)
}

/// Checked before any metric: `zip` ignores missing values, and `max` and `min` ignore NaN.
fn check_outputs(
    dedup_emb: &[f32],
    issue_emb: &[f32],
    kind_logits: &[f32],
    row: &ExpectedRow,
) -> Result<(), Error> {
    for (name, output, expected) in [
        ("dedup_emb", dedup_emb, &row.dedup_emb),
        ("issue_emb", issue_emb, &row.issue_emb),
        ("kind_logits", kind_logits, &row.kind_probs),
    ] {
        if output.len() != expected.len() {
            let (got, want) = (output.len(), expected.len());
            return Err(format!("{name} has {got} values, expected.json has {want}").into());
        }
        if !output.iter().chain(expected).all(|v| v.is_finite()) {
            return Err(format!("{name} has a value that is not finite").into());
        }
    }
    Ok(())
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn benchmark_seq(
    session: &mut Session,
    seq_len: usize,
    warmup: usize,
    iters: usize,
) -> Result<LatencyStats, Error> {
    let ids = vec![10_i64; seq_len];
    let mask = vec![1_i64; seq_len];
    let shape = [1_usize, seq_len];

    for _ in 0..warmup {
        let _ = session.run(ort::inputs![
            "input_ids" => Tensor::from_array((shape, ids.clone()))?,
            "attention_mask" => Tensor::from_array((shape, mask.clone()))?,
        ])?;
    }

    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let _ = session.run(ort::inputs![
            "input_ids" => Tensor::from_array((shape, ids.clone()))?,
            "attention_mask" => Tensor::from_array((shape, mask.clone()))?,
        ])?;
        samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    Ok(LatencyStats {
        seq_len,
        iters,
        p50_ms: (percentile(&samples, 0.50) * 100.0).round() / 100.0,
        p95_ms: (percentile(&samples, 0.95) * 100.0).round() / 100.0,
        p99_ms: (percentile(&samples, 0.99) * 100.0).round() / 100.0,
    })
}

fn main() -> Result<(), Error> {
    let args = parse_args()?;
    let mut warnings: Vec<String> = Vec::new();
    match std::env::var("OMP_NUM_THREADS") {
        Ok(v) if v.trim() == "1" => {}
        Ok(v) => warnings.push(format!("OMP_NUM_THREADS={v} (expected 1 for single-core gate)")),
        Err(_) => warnings.push("OMP_NUM_THREADS is unset (set OMP_NUM_THREADS=1)".to_owned()),
    }

    let manifest_path = args.bundle.join("manifest.json");
    let expected_path = args.bundle.join("expected.json");
    let tok_path = args.bundle.join("tokenizer.json");
    let model_path = args.bundle.join(&args.model);

    let manifest: Manifest = serde_json::from_slice(&std::fs::read(&manifest_path)?)?;
    let expected: Vec<ExpectedRow> = serde_json::from_slice(&std::fs::read(&expected_path)?)?;
    if expected.is_empty() {
        return Err(format!("{} has no rows to compare", expected_path.display()).into());
    }
    let mut session = build_session(&model_path)?;

    let (tokenizer, tok_mode): (Option<Tokenizer>, String) = if tok_path.exists() {
        (Some(tokenizers::from_file(&tok_path)?), "tokenizer.json".to_owned())
    } else if args.allow_missing_tokenizer {
        warnings.push("tokenizer.json missing; ran latency + shape/norm check with synthetic IDs only".to_owned());
        (None, "synthetic-no-tokenizer".to_owned())
    } else {
        return Err(format!("missing {}", tok_path.display()).into());
    };

    let enc_opts = EncodeOptions::default().without_padding().without_truncation();
    let mut dedup_min_cos = 1.0_f64;
    let mut issue_min_cos = 1.0_f64;
    let mut max_norm = 0.0_f64;
    let mut max_kind_diff = 0.0_f64;
    let mut max_nature_diff = 0.0_f64;
    let mut rows_checked = 0_usize;

    for row in &expected {
        let masked = mask_message(&row.text);
        let ids: Vec<i64> = if let Some(ref tok) = tokenizer {
            let encode = |options: &EncodeOptions| -> Result<Vec<i64>, Error> {
                let encodings = tok.encode(masked.as_str(), options).wait()?;
                let enc = encodings.first().ok_or("empty encoding")?;
                Ok(enc.ids().iter().map(|&id| i64::from(id)).collect())
            };
            fit_token_ids(
                &encode(&enc_opts)?,
                &encode(&enc_opts.clone().with_add_special_tokens(false))?,
                manifest.preprocess.max_length,
                manifest.preprocess.head_tokens,
                manifest.preprocess.tail_tokens,
            )
        } else {
            let n = masked.split_whitespace().count().clamp(1, manifest.preprocess.max_length);
            vec![10_i64; n]
        };

        let shape = [1_usize, ids.len()];
        let mask = vec![1_i64; ids.len()];
        let outputs = session.run(ort::inputs![
            "input_ids" => Tensor::from_array((shape, ids))?,
            "attention_mask" => Tensor::from_array((shape, mask))?,
        ])?;

        let (_, dedup_emb) = outputs["dedup_emb"].try_extract_tensor::<f32>()?;
        let (_, issue_emb) = outputs["issue_emb"].try_extract_tensor::<f32>()?;
        let (_, kind_logits) = outputs["kind_logits"].try_extract_tensor::<f32>()?;

        check_outputs(dedup_emb, issue_emb, kind_logits, row)?;
        max_norm = max_norm.max(l2_norm_err(dedup_emb)).max(l2_norm_err(issue_emb));
        if tokenizer.is_some() {
            let kind_probs = softmax(kind_logits);
            let nat_probs = rollup_nature_probs(&kind_probs, &manifest);
            if nat_probs.len() != row.nature_probs.len() {
                return Err("expected.json and manifest.json don't have the same natures".into());
            }
            dedup_min_cos = dedup_min_cos.min(cosine(dedup_emb, &row.dedup_emb));
            issue_min_cos = issue_min_cos.min(cosine(issue_emb, &row.issue_emb));
            max_kind_diff = max_kind_diff.max(max_abs_diff(&kind_probs, &row.kind_probs));
            max_nature_diff = max_nature_diff.max(max_abs_diff(&nat_probs, &row.nature_probs));
        }
        rows_checked += 1;
    }

    let norm_ok = max_norm <= args.max_norm_err;
    let parity = if tokenizer.is_none() && norm_ok {
        "skipped"
    } else if norm_ok
        && dedup_min_cos >= args.min_cos
        && issue_min_cos >= args.min_cos
        && max_kind_diff <= args.max_prob_diff
        && max_nature_diff <= args.max_prob_diff
    {
        "passed"
    } else {
        "failed"
    };

    let lat48 = benchmark_seq(&mut session, 48, args.warmup, args.bench_iters)?;
    let lat256 = benchmark_seq(&mut session, 256, args.warmup, args.bench_iters)?;

    let report = VerifyReport {
        bundle: args.bundle.display().to_string(),
        model: args.model,
        model_name: manifest.model_name,
        rows_checked,
        tokenizer_mode: tok_mode,
        dedup_min_cos,
        issue_min_cos,
        max_norm_err: max_norm,
        max_kind_prob_diff: max_kind_diff,
        max_nature_prob_diff: max_nature_diff,
        parity,
        parity_passed: parity == "passed",
        latency_48: lat48,
        latency_256: lat256,
        warnings,
    };

    for w in &report.warnings {
        eprintln!("[WARN] {w}");
    }
    println!(
        "=== Rust ONNX Verify: {} ({}) ===",
        report.model, report.model_name
    );
    println!("  rows_checked         : {} ({})", report.rows_checked, report.tokenizer_mode);
    println!("  dedup_min_cos        : {:.6} (gate >= {:.4})", report.dedup_min_cos, args.min_cos);
    println!("  issue_min_cos        : {:.6} (gate >= {:.4})", report.issue_min_cos, args.min_cos);
    println!("  max_norm_err         : {:.6} (gate <= {:.6})", report.max_norm_err, args.max_norm_err);
    println!("  max_kind_prob_diff   : {:.6} (gate <= {:.4})", report.max_kind_prob_diff, args.max_prob_diff);
    println!("  max_nature_prob_diff : {:.6} (gate <= {:.4})", report.max_nature_prob_diff, args.max_prob_diff);
    println!(
        "  latency  48 tok      : p50={:.2}ms  p95={:.2}ms  p99={:.2}ms ({} iters)",
        report.latency_48.p50_ms, report.latency_48.p95_ms, report.latency_48.p99_ms, report.latency_48.iters
    );
    println!(
        "  latency 256 tok      : p50={:.2}ms  p95={:.2}ms  p99={:.2}ms ({} iters)",
        report.latency_256.p50_ms, report.latency_256.p95_ms, report.latency_256.p99_ms, report.latency_256.iters
    );
    println!("VERDICT: parity {}", report.parity);

    if let Some(out) = args.out_json {
        if let Some(parent) = out.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&out, serde_json::to_string_pretty(&report)? + "\n")?;
    }

    if report.parity == "failed" {
        return Err("numerical parity gate failed".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{ExpectedRow, check_outputs};

    #[test]
    fn refuses_outputs_that_the_metrics_would_ignore() {
        let row = ExpectedRow {
            text: String::new(),
            dedup_emb: vec![1.0, 0.0],
            issue_emb: vec![0.0, 1.0],
            kind_probs: vec![0.5, 0.5],
            nature_probs: vec![1.0],
        };
        let good = [1.0, 0.0];
        assert!(check_outputs(&good, &good, &good, &row).is_ok());
        for bad in [&[1.0, f32::NAN][..], &[f32::INFINITY, 0.0], &[1.0, 0.0, 0.0], &[1.0]] {
            assert!(check_outputs(bad, &good, &good, &row).is_err());
            assert!(check_outputs(&good, bad, &good, &row).is_err());
            assert!(check_outputs(&good, &good, bad, &row).is_err());
        }
    }
}
