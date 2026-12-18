//! The loaded dust network: a pack's model in an ONNX Runtime CPU session, one
//! tensor at a time.
use crate::contract::Pack;
use crate::runtime::{self, failed};
use crate::{Cancel, Error};
use ort::session::Session;
use ort::value::TensorRef;
use std::path::PathBuf;

/// What answers one square tile: a confidence in 0 to 1 per pixel (`side` × `side`
/// row by row) for a planar tile of `channels` × `side` × `side` inputs (1-channel
/// scanner intensity or 3-channel linear RGB). The tiler runs any of them;
/// [`DustModel`] is the network.
pub trait TileModel {
    fn run(&mut self, input: &[f32], side: usize, cancel: Cancel<'_>) -> Result<Vec<f32>, Error>;
}

/// A pack's network, loaded.
pub struct DustModel {
    session: Session,
    pack: Pack,
}

impl DustModel {
    /// Opens the first ONNX Runtime of `runtime_candidates` that loads (see
    /// [`runtime::process_candidates`]) and `pack`'s network, with `threads`
    /// intra-op threads (`None`: [`runtime::default_threads`]).
    pub fn load(
        pack: Pack,
        runtime_candidates: &[PathBuf],
        threads: Option<usize>,
    ) -> Result<Self, Error> {
        let environment = runtime::load(runtime_candidates)?;
        let threads = threads.unwrap_or_else(runtime::default_threads);
        let path = pack.model_path();
        let session = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            runtime::session(&environment, &path, threads)
        }))
        .map_err(|_| Error::Failed("ONNX Runtime panicked while loading the model".into()))??;
        let model = Self { session, pack };
        model.check_signature()?;
        Ok(model)
    }

    /// Refuses a network whose input or output isn't the one its manifest names.
    fn check_signature(&self) -> Result<(), Error> {
        let c = &self.pack.contract;
        let input = self
            .session
            .inputs()
            .iter()
            .any(|i| i.name() == c.input.name);
        let output = self
            .session
            .outputs()
            .iter()
            .any(|o| o.name() == c.output.name);
        if !input || !output {
            return Err(Error::ModelInvalid(format!(
                "the model has no input `{}` or no output `{}`",
                c.input.name, c.output.name
            )));
        }
        Ok(())
    }

    pub fn pack(&self) -> &Pack {
        &self.pack
    }

    /// Runs the network on one `[1, C, height, width]` planar tensor (`C` from the
    /// pack's contract, 1 or 3) and returns its `[1, 1, height, width]` answer,
    /// each value checked finite and in 0 to 1.
    pub fn run_tensor(
        &mut self,
        input: &[f32],
        width: usize,
        height: usize,
        cancel: Cancel<'_>,
    ) -> Result<Vec<f32>, Error> {
        crate::cancelled(cancel)?;
        let channels = self.pack.contract.input.channels;
        let expected_len = channels
            .checked_mul(width)
            .and_then(|n| n.checked_mul(height))
            .ok_or_else(|| {
                Error::Failed(format!("a tensor of {channels} × {width} × {height} overflows"))
            })?;
        if input.len() != expected_len || expected_len == 0 {
            return Err(Error::Failed(format!(
                "a tensor of {} values is not {channels} × {width} × {height}",
                input.len()
            )));
        }
        let (input_name, output_name) = (
            self.pack.contract.input.name.clone(),
            self.pack.contract.output.name.clone(),
        );
        let session = &mut self.session;
        let out = runtime::guarded(cancel, |options| {
            let tensor =
                TensorRef::from_array_view(([1usize, channels, height, width], input))
                    .map_err(failed)?;
            let outputs = session
                .run_with_options(ort::inputs![input_name.as_str() => tensor], options)
                .map_err(failed)?;
            let output = outputs.get(output_name.as_str()).ok_or_else(|| {
                Error::ModelInvalid(format!("the model has no output `{output_name}`"))
            })?;
            let (shape, data) = output.try_extract_tensor::<f32>().map_err(failed)?;
            let expected = [1, 1, height as i64, width as i64];
            if **shape != expected {
                return Err(Error::OutputInvalid(format!(
                    "the model answered with shape {shape:?}, expected {expected:?}"
                )));
            }
            Ok(data.to_vec())
        })?;
        if let Some(bad) = out.iter().find(|v| !(0. ..=1.).contains(*v)) {
            return Err(Error::OutputInvalid(format!(
                "the model answered {bad}, outside 0 to 1"
            )));
        }
        Ok(out)
    }
}

impl TileModel for DustModel {
    fn run(&mut self, input: &[f32], side: usize, cancel: Cancel<'_>) -> Result<Vec<f32>, Error> {
        self.run_tensor(input, side, side, cancel)
    }
}
