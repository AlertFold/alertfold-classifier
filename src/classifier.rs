use std::path::Path;

use ort::{ep, session::Session, value::Tensor};
use serde::Deserialize;
use tokenizers::{EncodeOptions, Tokenizer, TruncationParams};

pub type Error = Box<dyn std::error::Error + Send + Sync>;

/// `card.json`, which `training/train.py` writes next to the model.
#[derive(Deserialize)]
struct Card {
    natures: Vec<String>,
    settings: Settings,
}

#[derive(Deserialize)]
struct Settings {
    length: usize,
}

pub struct Classifier {
    session: Session,
    tokenizer: Tokenizer,
    options: EncodeOptions,
    natures: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Answer {
    pub nature: String,
    pub probability: f32,
}

impl Classifier {
    /// Reads `model.onnx`, `tokenizer.json` and `card.json` of a folder.
    pub fn load(folder: &Path) -> Result<Self, Error> {
        let card: Card = serde_json::from_slice(&std::fs::read(folder.join("card.json"))?)?;
        let mut truncation = TruncationParams::default();
        truncation.max_length = card.settings.length;
        Ok(Self {
            session: session(&folder.join("model.onnx"))?,
            tokenizer: tokenizers::from_file(folder.join("tokenizer.json"))?,
            options: EncodeOptions::default()
                .without_padding()
                .with_truncation(truncation),
            natures: card.natures,
        })
    }

    pub fn classify(&mut self, title: &str, summary: &str) -> Result<Answer, Error> {
        let probabilities = self.probabilities(&text(title, summary))?;
        self.natures
            .iter()
            .zip(probabilities)
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(nature, probability)| Answer {
                nature: nature.clone(),
                probability,
            })
            .ok_or_else(|| "the model has no natures".into())
    }

    /// One for each nature, in the order of `card.json`.
    pub fn probabilities(&mut self, text: &str) -> Result<Vec<f32>, Error> {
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
        if logits.len() != self.natures.len() {
            return Err("the model and its card.json don't have the same natures".into());
        }
        Ok(softmax(logits))
    }
}

fn session(model: &Path) -> ort::Result<Session> {
    let environment = ort::init().with_telemetry(false).build()?;
    // One thread is enough for a few milliseconds, and leaves the rest of the server alone.
    Session::builder(&environment)?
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

fn softmax(logits: &[f32]) -> Vec<f32> {
    let highest = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let powers: Vec<f32> = logits.iter().map(|l| (l - highest).exp()).collect();
    let sum: f32 = powers.iter().sum();
    powers.iter().map(|p| p / sum).collect()
}
