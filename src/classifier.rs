use std::{collections::BTreeMap, path::Path};

use ort::{ep, session::Session, value::Tensor};
use serde::Deserialize;
use tokenizers::{EncodeOptions, Tokenizer, TruncationParams};

use crate::{
    correlator::{AlertInference, CorrelatorConfig, EMB_DIM},
    preprocess::{fit_token_ids, mask_message},
};

pub type Error = Box<dyn std::error::Error + Send + Sync>;

/// The request is at fault, not the model: nothing is left of the text to read.
#[derive(Debug)]
pub struct NoText;

impl std::fmt::Display for NoText {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the text gave no tokens after preprocessing")
    }
}

impl std::error::Error for NoText {}

fn default_proj_dim() -> usize {
    EMB_DIM
}

fn default_temperature() -> f32 {
    1.0
}

fn default_max_length() -> usize {
    256
}

fn default_head_tokens() -> usize {
    180
}

fn default_tail_tokens() -> usize {
    74
}

/// Preprocessing truncation parameters from `manifest.json`.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct PreprocessConfig {
    #[serde(default = "default_max_length")]
    pub max_length: usize,
    #[serde(default = "default_head_tokens")]
    pub head_tokens: usize,
    #[serde(default = "default_tail_tokens")]
    pub tail_tokens: usize,
}

impl Default for PreprocessConfig {
    fn default() -> Self {
        Self {
            max_length: default_max_length(),
            head_tokens: default_head_tokens(),
            tail_tokens: default_tail_tokens(),
        }
    }
}

/// Calibration and taxonomy metadata stored in `manifest.json` next to multi-head ONNX models.
#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Manifest {
    pub model_name: String,
    #[serde(default = "default_proj_dim")]
    pub proj_dim: usize,
    pub nature_labels: Vec<String>,
    pub kind_labels: Vec<String>,
    pub kind_to_nature: BTreeMap<String, String>,
    #[serde(alias = "dedup_val_thr")]
    pub dedup_threshold: f32,
    #[serde(alias = "issue_val_thr")]
    pub issue_threshold: f32,
    #[serde(default = "default_temperature")]
    pub kind_temperature: f32,
    #[serde(default)]
    pub preprocess: PreprocessConfig,
}

impl Manifest {
    /// Reads and validates a `manifest.json` file.
    pub fn load(path: &Path) -> Result<Self, Error> {
        let manifest: Self = serde_json::from_slice(&std::fs::read(path)?)?;
        manifest.validate()?;
        Ok(manifest)
    }

    pub fn validate(&self) -> Result<(), Error> {
        if !self.kind_temperature.is_finite() || self.kind_temperature <= 0.0 {
            return Err(format!(
                "invalid kind_temperature {}: must be finite and > 0",
                self.kind_temperature
            )
            .into());
        }
        if !self.dedup_threshold.is_finite() {
            return Err(format!("invalid dedup_threshold {}", self.dedup_threshold).into());
        }
        if !self.issue_threshold.is_finite() {
            return Err(format!("invalid issue_threshold {}", self.issue_threshold).into());
        }
        if self.nature_labels.is_empty() || self.kind_labels.is_empty() {
            return Err("manifest must define non-empty nature_labels and kind_labels".into());
        }
        for kind in &self.kind_labels {
            let nature = self.kind_to_nature.get(kind).ok_or_else(|| {
                format!("manifest kind_to_nature missing mapping for kind '{kind}'")
            })?;
            if !self.nature_labels.iter().any(|n| n == nature) {
                return Err(format!(
                    "manifest kind '{kind}' maps to unknown nature '{nature}' (not in nature_labels)"
                )
                .into());
            }
        }
        if self.proj_dim != EMB_DIM {
            return Err(format!(
                "manifest proj_dim {} does not match compiled EMB_DIM {}",
                self.proj_dim, EMB_DIM
            )
            .into());
        }
        Ok(())
    }

    pub fn correlator_config(
        &self,
        dedup_window_secs: i64,
        issue_window_secs: i64,
        decay_per_min: f32,
    ) -> CorrelatorConfig {
        CorrelatorConfig::from_manifest(self, dedup_window_secs, issue_window_secs, decay_per_min)
    }
}

/// `card.json`, which legacy `training/train.py` writes next to the model.
#[derive(Deserialize)]
struct Card {
    natures: Vec<String>,
    settings: Settings,
}

#[derive(Deserialize)]
struct Settings {
    length: usize,
}

enum ModelFormat {
    LegacyCard { natures: Vec<String> },
    MultiHead { manifest: Manifest },
}

pub struct Classifier {
    session: Session,
    tokenizer: Tokenizer,
    options: EncodeOptions,
    format: ModelFormat,
    model_file: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Answer {
    pub nature: String,
    pub probability: f32,
    pub kind: Option<String>,
    pub kind_probability: Option<f32>,
    pub temperature: Option<f32>,
}

/// Full multi-head inference output for classification and correlation.
#[derive(Debug, Clone, PartialEq)]
pub struct FullInference {
    pub nature: String,
    pub probability: f32,
    pub kind: String,
    pub kind_probability: f32,
    pub nature_probs: Vec<f32>,
    pub kind_probs: Vec<f32>,
    pub dedup_emb: [f32; EMB_DIM],
    pub issue_emb: [f32; EMB_DIM],
}

impl FullInference {
    pub fn into_alert_inference(self, raw_message: String, is_resolved: bool) -> AlertInference {
        AlertInference {
            raw_message,
            nature: self.nature,
            kind: self.kind,
            is_resolved,
            dedup_emb: self.dedup_emb,
            issue_emb: self.issue_emb,
        }
    }
}

impl Classifier {
    /// Reads either a multi-head bundle (`manifest.json` + `tokenizer.json` + `model-gather-i8.onnx` /
    /// `model-fp32.onnx` / `model.onnx`) or a legacy bundle (`card.json` + `tokenizer.json` + `model.onnx`).
    pub fn load(folder: &Path) -> Result<Self, Error> {
        Self::load_with_model_file(folder, None)
    }

    /// Same as [`Classifier::load`], optionally overriding the ONNX filename inside `folder`.
    pub fn load_with_model_file(folder: &Path, model_file: Option<&str>) -> Result<Self, Error> {
        let manifest_path = folder.join("manifest.json");
        if manifest_path.exists() {
            let manifest = Manifest::load(&manifest_path)?;
            let selected = select_multihead_model_file(folder, model_file)?;
            let model_path = folder.join(&selected);
            return Ok(Self {
                session: session(&model_path)?,
                tokenizer: tokenizers::from_file(folder.join("tokenizer.json"))?,
                options: EncodeOptions::default().without_padding().without_truncation(),
                format: ModelFormat::MultiHead { manifest },
                model_file: selected,
            });
        }

        let card: Card = serde_json::from_slice(&std::fs::read(folder.join("card.json"))?)?;
        let selected = model_file.unwrap_or("model.onnx").to_owned();
        let mut truncation = TruncationParams::default();
        truncation.max_length = card.settings.length;
        Ok(Self {
            session: session(&folder.join(&selected))?,
            tokenizer: tokenizers::from_file(folder.join("tokenizer.json"))?,
            options: EncodeOptions::default()
                .without_padding()
                .with_truncation(truncation),
            format: ModelFormat::LegacyCard {
                natures: card.natures,
            },
            model_file: selected,
        })
    }

    pub fn manifest(&self) -> Option<&Manifest> {
        match &self.format {
            ModelFormat::MultiHead { manifest } => Some(manifest),
            ModelFormat::LegacyCard { .. } => None,
        }
    }

    pub fn model_file(&self) -> &str {
        &self.model_file
    }

    pub fn correlator_config(
        &self,
        dedup_window_secs: i64,
        issue_window_secs: i64,
        decay_per_min: f32,
    ) -> Option<CorrelatorConfig> {
        self.manifest()
            .map(|m| m.correlator_config(dedup_window_secs, issue_window_secs, decay_per_min))
    }

    pub fn classify(&mut self, title: &str, summary: &str) -> Result<Answer, Error> {
        let joined = text(title, summary);
        match &self.format {
            ModelFormat::MultiHead { manifest } => {
                let temperature = manifest.kind_temperature;
                let full = self.infer_full(&joined)?;
                Ok(Answer {
                    nature: full.nature,
                    probability: full.probability,
                    kind: Some(full.kind),
                    kind_probability: Some(full.kind_probability),
                    temperature: Some(temperature),
                })
            }
            ModelFormat::LegacyCard { natures } => {
                let natures = natures.clone();
                let probabilities = self.probabilities(&joined)?;
                natures
                    .into_iter()
                    .zip(probabilities)
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(nature, probability)| Answer {
                        nature,
                        probability,
                        kind: None,
                        kind_probability: None,
                        temperature: None,
                    })
                    .ok_or_else(|| "the model has no natures".into())
            }
        }
    }

    /// Runs a full multi-head pass (`dedup_emb`, `issue_emb`, temperature-scaled `kind_probs`, rolled-up `nature_probs`).
    pub fn infer_full(&mut self, raw_text: &str) -> Result<FullInference, Error> {
        let manifest = match &self.format {
            ModelFormat::MultiHead { manifest } => manifest.clone(),
            ModelFormat::LegacyCard { .. } => {
                return Err("infer_full requires a manifest.json multi-head model bundle".into());
            }
        };

        let masked = mask_message(raw_text);
        if masked.trim().is_empty() {
            return Err(NoText.into());
        }
        let encode = |options: &EncodeOptions| -> Result<Vec<i64>, Error> {
            let encodings = self.tokenizer.encode(masked.as_str(), options).wait()?;
            let encoding = encodings.first().ok_or("the text gave no tokens")?;
            Ok(encoding.ids().iter().map(|&id| i64::from(id)).collect())
        };
        let ids = fit_token_ids(
            &encode(&self.options)?,
            &encode(&self.options.clone().with_add_special_tokens(false))?,
            manifest.preprocess.max_length,
            manifest.preprocess.head_tokens,
            manifest.preprocess.tail_tokens,
        );
        if ids.is_empty() {
            return Err(NoText.into());
        }
        let shape = [1, ids.len()];
        let mask = vec![1_i64; ids.len()];
        let outputs = self.session.run(ort::inputs![
            "input_ids" => Tensor::from_array((shape, ids))?,
            "attention_mask" => Tensor::from_array((shape, mask))?,
        ])?;

        let (_, dedup_slice) = outputs["dedup_emb"].try_extract_tensor::<f32>()?;
        let (_, issue_slice) = outputs["issue_emb"].try_extract_tensor::<f32>()?;
        let (_, kind_logits) = outputs["kind_logits"].try_extract_tensor::<f32>()?;

        if kind_logits.len() != manifest.kind_labels.len() {
            return Err("the model and its manifest.json don't have the same kind_labels".into());
        }
        let dedup_emb = to_emb_array(dedup_slice, "dedup_emb")?;
        let issue_emb = to_emb_array(issue_slice, "issue_emb")?;
        let kind_probs = softmax_with_temperature(kind_logits, manifest.kind_temperature);
        let nature_probs = rollup_nature_probs(&kind_probs, &manifest);

        let (kind, kind_probability) = manifest
            .kind_labels
            .iter()
            .zip(&kind_probs)
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(k, &p)| (k.clone(), p))
            .ok_or("the model has no kind_labels")?;
        let (nature, probability) = manifest
            .nature_labels
            .iter()
            .zip(&nature_probs)
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(n, &p)| (n.clone(), p))
            .ok_or("the model has no nature_labels")?;

        Ok(FullInference {
            nature,
            probability,
            kind,
            kind_probability,
            nature_probs,
            kind_probs,
            dedup_emb,
            issue_emb,
        })
    }

    /// One probability per nature, in the order of `manifest.json` (`nature_labels`) or `card.json` (`natures`).
    pub fn probabilities(&mut self, text: &str) -> Result<Vec<f32>, Error> {
        match &self.format {
            ModelFormat::MultiHead { .. } => Ok(self.infer_full(text)?.nature_probs),
            ModelFormat::LegacyCard { natures } => {
                let expected = natures.len();
                let encodings = self.tokenizer.encode(text, &self.options).wait()?;
                let encoding = encodings.first().ok_or("the text gave no tokens")?;
                let ids: Vec<i64> = encoding.ids().iter().map(|&id| i64::from(id)).collect();
                let shape = [1, ids.len()];
                let mask = vec![1_i64; ids.len()];
                let outputs = self.session.run(ort::inputs![
                    "input_ids" => Tensor::from_array((shape, ids))?,
                    "attention_mask" => Tensor::from_array((shape, mask))?,
                ])?;
                let (_, logits) = outputs["logits"].try_extract_tensor::<f32>()?;
                if logits.len() != expected {
                    return Err("the model and its card.json don't have the same natures".into());
                }
                Ok(softmax(logits))
            }
        }
    }
}

fn select_multihead_model_file(folder: &Path, override_name: Option<&str>) -> Result<String, Error> {
    if let Some(name) = override_name.map(str::trim).filter(|s| !s.is_empty()) {
        let candidate = folder.join(name);
        if !candidate.exists() {
            return Err(format!("model file not found: {}", candidate.display()).into());
        }
        return Ok(name.to_owned());
    }
    for candidate in ["model-gather-i8.onnx", "model-fp32.onnx", "model.onnx"] {
        if folder.join(candidate).exists() {
            return Ok(candidate.to_owned());
        }
    }
    Err(format!(
        "no ONNX model found in {} (expected model-gather-i8.onnx, model-fp32.onnx, or model.onnx)",
        folder.display()
    )
    .into())
}

fn to_emb_array(slice: &[f32], name: &str) -> Result<[f32; EMB_DIM], Error> {
    let arr: [f32; EMB_DIM] = slice
        .try_into()
        .map_err(|_| format!("{name} length {} does not match EMB_DIM {EMB_DIM}", slice.len()))?;
    Ok(arr)
}

fn session(model: &Path) -> ort::Result<Session> {
    static ENV: std::sync::OnceLock<ort::environment::Environment> = std::sync::OnceLock::new();
    static INIT_MU: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let environment = match ENV.get() {
        Some(env) => env,
        None => {
            let _guard = INIT_MU
                .lock()
                .map_err(|_| ort::Error::new("ORT environment lock poisoned"))?;
            if let Some(env) = ENV.get() {
                env
            } else {
                let built = ort::init().with_telemetry(false).build()?;
                let _ = ENV.set(built);
                ENV.get()
                    .ok_or_else(|| ort::Error::new("failed to initialize ORT environment"))?
            }
        }
    };
    // One thread is enough for a few milliseconds, and leaves the rest of the server alone.
    Session::builder(environment)?
        .with_intra_threads(1)?
        .with_intra_op_spinning(false)?
        // Otherwise it keeps memory for each length of text: 200 MB more after a while.
        .with_memory_pattern(false)?
        .with_execution_providers([ep::CPU::default().with_arena_allocator(false).build()])?
        .commit_from_file(model)
}

/// Has to be the same as `text` in `training/common.py`: the model learned from that.
fn text(title: &str, summary: &str) -> String {
    format!("{title}\n{summary}").trim().to_owned()
}

pub(crate) fn softmax_with_temperature(logits: &[f32], temperature: f32) -> Vec<f32> {
    let inv_t = 1.0 / temperature.max(1e-4);
    let highest = logits
        .iter()
        .copied()
        .map(|l| l * inv_t)
        .fold(f32::NEG_INFINITY, f32::max);
    let powers: Vec<f32> = logits.iter().map(|l| (l * inv_t - highest).exp()).collect();
    let sum: f32 = powers.iter().sum::<f32>().max(1e-12);
    powers.iter().map(|p| p / sum).collect()
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    softmax_with_temperature(logits, 1.0)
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
