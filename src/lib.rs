//! Finds the nature of an alert from its text, with a small ONNX model on the CPU.

mod classifier;
mod server;

pub use classifier::{Answer, Classifier, Error};
pub use server::router;
