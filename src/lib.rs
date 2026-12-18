//! Dust and hair detection for scanned monochrome and colour film negatives, inference only.
//!
//! A model pack ([`contract`]) pins an ONNX network by size and SHA-256 and states
//! the input it was trained on: 3-channel linear RGB (`scanner-rgb-transmission`,
//! v2) or 1-channel scanner intensity (`scanner-intensity-transmission`, v1)
//! ([`intensity`]) of a negative's linear transmission, read from the scanner's
//! own 16-bit samples ([`scanner`]). The network runs tile by tile ([`tiler`])
//! through a dynamically loaded ONNX Runtime ([`runtime`], [`DustModel`]) into a
//! full-resolution confidence map, and an operating point ([`operating`]) turns
//! that into detections: a threshold, and a filter that keeps a detection only
//! when it is darker than the film's grain around it.
//!
//! Nothing here runs Python, and nothing heals: what to repair, and how, is the
//! caller's.
pub mod contract;
mod error;
pub mod intensity;
pub mod linear_scan;
mod model;
pub mod npy;
pub mod operating;
pub mod runtime;
pub mod scanner;
pub mod tiff;
pub mod tiler;

pub use contract::{Contract, Pack};
pub use error::Error;
pub use model::{DustModel, TileModel};

/// A cancel flag a caller may raise to stop a running inference; `None` never stops.
pub type Cancel<'a> = Option<&'a std::sync::atomic::AtomicBool>;

/// [`Error::Cancelled`] when `cancel` is raised.
pub fn cancelled(cancel: Cancel<'_>) -> Result<(), Error> {
    match cancel {
        Some(flag) if flag.load(std::sync::atomic::Ordering::Relaxed) => Err(Error::Cancelled),
        _ => Ok(()),
    }
}
