//! Finds the nature of an alert from its text, with a small ONNX model on the CPU.

mod classifier;
mod correlator;
mod preprocess;
mod server;

pub use classifier::{
    Answer, Classifier, Error, FullInference, Manifest, NoText, PreprocessConfig,
};
pub use correlator::{
    AlertInference, CorrelateDecision, CorrelatorConfig, EMB_BYTES, EMB_DIM, bytes_to_emb,
    dot_product, emb_to_bytes, ingest_alert, update_centroid,
};
pub use preprocess::{fit_token_ids, mask_message, scrub_secrets, smart_head_tail};
pub use server::router;
