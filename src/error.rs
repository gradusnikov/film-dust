use std::fmt;

/// Why a model could not produce its confidence map. Every variant is a value the
/// caller can show or act on: a missing runtime, a damaged pack or a bad output never
/// panics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// No usable ONNX Runtime library was found, or it was rejected. The text lists
    /// what was tried and how to provide one.
    RuntimeUnavailable(String),
    /// The pack is missing, damaged, or not the contract this crate implements.
    ModelInvalid(String),
    /// The caller's cancel flag was raised before the result was produced.
    Cancelled,
    /// The runtime failed while loading or running the model, or the input was
    /// malformed.
    Failed(String),
    /// The model ran but answered something outside the contract (shape, NaN,
    /// values outside 0 to 1).
    OutputInvalid(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RuntimeUnavailable(why) => write!(f, "ONNX Runtime is unavailable: {why}"),
            Self::ModelInvalid(why) => write!(f, "the model pack is invalid: {why}"),
            Self::Cancelled => f.write_str("cancelled"),
            Self::Failed(why) => write!(f, "inference failed: {why}"),
            Self::OutputInvalid(why) => write!(f, "the model's output is invalid: {why}"),
        }
    }
}

impl std::error::Error for Error {}
