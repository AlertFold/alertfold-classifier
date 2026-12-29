//! Finds the nature of an alert from its text, with a small ONNX model on the CPU.

mod classifier;
mod preprocess;
mod server;

pub use classifier::{Answer, Classifier, Error};
pub use preprocess::{mask_message, scrub_secrets, smart_head_tail};
pub use server::router;
