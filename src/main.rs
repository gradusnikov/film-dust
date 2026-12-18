//! `film-dust`: dust and hair detection for scanned monochrome and colour film negatives.
//! Inference only: it reads a scan, runs a pinned model pack over it and writes a
//! confidence map, a detection mask, an overlay and provenance. It heals nothing.
use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use film_dust::operating::{self, OperatingPoint};
use film_dust::scanner::{self, Policy};
use film_dust::{DustModel, Pack, intensity, npy, runtime, tiler};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The long edge of the overlay image, in pixels.
const OVERLAY_EDGE: usize = 2048;

#[derive(Parser)]
#[command(
    name = "film-dust",
    version,
    about = "Dust and hair detection for scanned monochrome and colour film negatives (inference only)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Prints what each scan is as JSON: size, channels, the facts its file
    /// declares, and whether it is within the input contract.
    Inspect {
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// Also say whether the scan would be read on the assumption that it holds
        /// linear negative transmission.
        #[arg(long)]
        assume_linear_negative: bool,
    },
    /// Detects dust in a scan: a confidence TIFF, a detection mask, an overlay and
    /// provenance, written into --out.
    Predict {
        input: PathBuf,
        /// The model pack folder (dust-model.json and its model).
        #[arg(long)]
        model: PathBuf,
        /// The folder to write into (created when missing).
        #[arg(long)]
        out: PathBuf,
        #[command(flatten)]
        operating: OperatingArgs,
        #[command(flatten)]
        runtime: RuntimeArgs,
        /// Also write the confidence as float32 confidence.npy.
        #[arg(long)]
        float: bool,
        /// Read a 16-bit TIFF or DNG that doesn't declare itself a linear SilverFast negative
        /// scan, on your word that its samples are linear negative transmission. The
        /// result is recorded as outside the contract.
        #[arg(long)]
        assume_linear_negative: bool,
    },
    /// Runs a pack's network on one float32 H×W (1-channel) or H×W×3 (3-channel RGB)
    /// tensor, whole or tiled as `predict` tiles a frame: for parity checks.
    RunTensor {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Tile it as `predict` does, rather than one pass over the whole tensor.
        #[arg(long)]
        tiled: bool,
        #[command(flatten)]
        runtime: RuntimeArgs,
    },
    /// Applies an operating point to a float32 H×W confidence map over the float32
    /// H×W scanner intensity it was made from, and writes the mask (uint8 0/1).
    FilterTensor {
        #[arg(long)]
        confidence: PathBuf,
        #[arg(long)]
        intensity: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[command(flatten)]
        operating: OperatingArgs,
        /// Also write the contrast of every pixel (float64 H×W), for checks.
        #[arg(long)]
        contrast: Option<PathBuf>,
    },
}

#[derive(Args)]
struct OperatingArgs {
    /// The confidence (0 to 1) a pixel is a detection from.
    #[arg(long, default_value_t = OperatingPoint::V1.threshold)]
    threshold: f32,
    /// Keep a detection only when its darkest pixel is at least this many local grain
    /// deviations below its surroundings.
    #[arg(long, default_value_t = 4.0, conflicts_with = "no_filter")]
    min_contrast: f64,
    /// Keep every detection over the threshold, without the contrast filter.
    #[arg(long)]
    no_filter: bool,
}

impl OperatingArgs {
    fn point(&self) -> Result<OperatingPoint> {
        if !(self.threshold > 0. && self.threshold <= 1.) {
            bail!(
                "--threshold must be over 0 and at most 1, not {}",
                self.threshold
            );
        }
        if !self.min_contrast.is_finite() {
            bail!("--min-contrast must be a number");
        }
        Ok(OperatingPoint {
            threshold: self.threshold,
            min_contrast: (!self.no_filter).then_some(self.min_contrast),
        })
    }
}

#[derive(Args)]
struct RuntimeArgs {
    /// The ONNX Runtime library (absolute path); else FILM_DUST_ORT_LIB, else
    /// RAWMAKASE_ORT_LIB, else one beside this program.
    #[arg(long)]
    runtime: Option<PathBuf>,
    /// Intra-op threads (default: available cores, at most 8).
    #[arg(long, value_parser = clap::value_parser!(u16).range(1..=256))]
    threads: Option<u16>,
}

impl RuntimeArgs {
    fn load(&self, pack_dir: &Path) -> Result<DustModel> {
        let pack = Pack::open(pack_dir)?;
        let candidates = runtime::process_candidates(self.runtime.as_deref());
        Ok(DustModel::load(
            pack,
            &candidates,
            self.threads.map(usize::from),
        )?)
    }
}

fn main() {
    if let Err(error) = run(Cli::parse()) {
        eprintln!("film-dust: {error:#}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Command::Inspect {
            inputs,
            assume_linear_negative,
        } => {
            let mut failed = false;
            for input in inputs {
                let value = match scanner::inspect(&input) {
                    Ok(i) => {
                        let policy = match assume_linear_negative {
                            true => Policy::AssumeLinearNegative,
                            false => Policy::Contract,
                        };
                        let readable = i.readable(policy);
                        let mut v = serde_json::to_value(&i)?;
                        v["readable"] = json!(readable);
                        v
                    }
                    Err(e) => {
                        failed = true;
                        json!({ "error": format!("{e:#}") })
                    }
                };
                println!("{}", json!({ "input": input, "scan": value }));
            }
            if failed {
                bail!("some inputs could not be inspected");
            }
            Ok(())
        }
        Command::Predict {
            input,
            model,
            out,
            operating,
            runtime,
            float,
            assume_linear_negative,
        } => {
            let policy = match assume_linear_negative {
                true => Policy::AssumeLinearNegative,
                false => Policy::Contract,
            };
            predict(
                &input,
                &model,
                &out,
                operating.point()?,
                &runtime,
                float,
                policy,
            )
        }
        Command::RunTensor {
            model,
            input,
            out,
            tiled,
            runtime,
        } => run_tensor(&model, &input, &out, tiled, &runtime),
        Command::FilterTensor {
            confidence,
            intensity,
            out,
            operating,
            contrast,
        } => filter_tensor(
            &confidence,
            &intensity,
            &out,
            operating.point()?,
            contrast.as_deref(),
        ),
    }
}

/// An H×W float32 tensor's data, with its width and height.
fn read_frame(path: &Path) -> Result<(Vec<f32>, usize, usize)> {
    let (shape, data) = npy::read::<f32>(path)?;
    let [h, w] = shape[..] else {
        bail!("{} must be H×W, not {shape:?}", path.display());
    };
    if w == 0 || h == 0 {
        bail!("{} is empty", path.display());
    }
    if let Some(bad) = data.iter().find(|v| !v.is_finite()) {
        bail!("{} holds {bad}", path.display());
    }
    Ok((data, w, h))
}

#[allow(clippy::too_many_arguments)]
fn predict(
    input: &Path,
    pack_dir: &Path,
    out: &Path,
    op: OperatingPoint,
    args: &RuntimeArgs,
    float: bool,
    policy: Policy,
) -> Result<()> {
    let started = Instant::now();
    let mut model = args.load(pack_dir)?;
    let loaded = started.elapsed().as_secs_f64();

    let reading = Instant::now();
    let scan = scanner::read(input, policy)?;
    let input_sha256 = file_sha256(input)?;
    let (w, h) = (scan.width as usize, scan.height as usize);
    let intensity_values = intensity::from_samples(&scan.samples, scan.channels)
        .context("the scan's samples are not whole pixels")?;
    let input_channels = model.pack().contract.input.channels;
    let rgb_values;
    let model_values: &[f32] = match input_channels {
        1 => &intensity_values,
        3 => {
            rgb_values = intensity::rgb_from_samples(&scan.samples, scan.channels)
                .context("the scan's samples are not whole pixels")?;
            &rgb_values
        }
        other => bail!("unsupported model input channel count {other}"),
    };
    let read_seconds = reading.elapsed().as_secs_f64();

    std::fs::create_dir_all(out)?;
    let tiling = model.pack().contract.tiling;
    let mut confidence = vec![0u16; w * h];
    let mut candidates = vec![false; w * h];
    let mut floats = if float { vec![0f32; w * h] } else { Vec::new() };
    let inference = Instant::now();
    let mut last = usize::MAX;
    tiler::run(
        &mut model,
        tiler::Frame {
            values: model_values,
            width: w,
            height: h,
            channels: input_channels,
        },
        tiling,
        None,
        &mut |done, total| {
            let tenth = done * 10 / total.max(1);
            if tenth != last {
                last = tenth;
                eprintln!("film-dust: {done}/{total} tiles");
            }
        },
        |y, row| {
            for (x, v) in row.iter().enumerate() {
                confidence[y * w + x] = (v * 65535.).round() as u16;
                candidates[y * w + x] = *v >= op.threshold;
            }
            if float {
                floats[y * w..(y + 1) * w].copy_from_slice(row);
            }
        },
    )?;
    let inference_seconds = inference.elapsed().as_secs_f64();

    let filtering = Instant::now();
    let found = operating::filter(&candidates, &intensity_values, w, h, op.min_contrast)?;
    drop(candidates);
    let filter_seconds = filtering.elapsed().as_secs_f64();

    let writing = Instant::now();
    let confidence_path = out.join("confidence.tif");
    let confidence_image =
        image::ImageBuffer::<image::Luma<u16>, _>::from_raw(scan.width, scan.height, confidence)
            .context("the confidence map's size")?;
    save_atomic(&confidence_image, &confidence_path)?;
    let mask_bytes: Vec<u8> = found
        .mask
        .iter()
        .map(|m| if *m { 255 } else { 0 })
        .collect();
    let mask_image = image::GrayImage::from_raw(scan.width, scan.height, mask_bytes)
        .context("the mask's size")?;
    let mask_path = out.join("mask.tif");
    save_atomic(&mask_image, &mask_path)?;
    let mut outputs = serde_json::Map::new();
    outputs.insert(
        "confidence.tif".into(),
        json!(file_sha256(&confidence_path)?),
    );
    outputs.insert("mask.tif".into(), json!(file_sha256(&mask_path)?));
    if float {
        let path = out.join("confidence.npy");
        npy::write(&path, &[h, w], &floats)?;
        outputs.insert("confidence.npy".into(), json!(file_sha256(&path)?));
    }
    let overlay_path = out.join("overlay.png");
    save_atomic(&overlay(&intensity_values, &found.mask, w, h), &overlay_path)?;
    outputs.insert("overlay.png".into(), json!(file_sha256(&overlay_path)?));
    let write_seconds = writing.elapsed().as_secs_f64();

    let pack = model.pack();
    let doc = json!({
        "tool": { "name": "film-dust", "version": env!("CARGO_PKG_VERSION"), "python": false },
        "input": {
            "file": input.file_name().map(|n| n.to_string_lossy().into_owned()),
            "sha256": input_sha256,
            "scan": scan.inspection,
            "policy": match policy {
                Policy::Contract => "contract",
                Policy::AssumeLinearNegative => "assume-linear-negative",
            },
        },
        "within_contract": scan.inspection.within_contract,
        "model": {
            "id": pack.contract.id,
            "version": pack.contract.version,
            "manifest_sha256": pack.digest,
            "model_sha256": pack.contract.model.sha256,
            "preprocessing": pack.contract.preprocessing,
        },
        "tiling": { "tile": tiling.tile, "overlap": tiling.overlap },
        "operating_point": {
            "threshold": op.threshold,
            "min_contrast": op.min_contrast,
            "filter": op.min_contrast.map(|_| "contrast v1: (median15 − x) / (sqrt(G8((x − G3(x))²)) + 1e-9), SciPy reflect borders"),
        },
        "detections": {
            "candidate_pixels": found.candidate_pixels,
            "components": found.components,
            "kept_components": found.kept_components,
            "dropped_components": found.components - found.kept_components,
            "kept_pixels": found.kept_pixels,
        },
        "runtime": {
            "library": runtime::loaded(),
            "expected_version": runtime::ORT_VERSION,
            "provider": "cpu",
            "threads": args.threads.map(usize::from).unwrap_or_else(runtime::default_threads),
        },
        "encoding": {
            "confidence.tif": "uint16, confidence × 65535, rounded",
            "mask.tif": "uint8, 255 for a kept detection, else 0",
            "overlay.png": format!("positive preview, long edge at most {OVERLAY_EDGE} px, kept detections in red"),
        },
        "outputs_sha256": outputs,
        "seconds": {
            "load": loaded,
            "read": read_seconds,
            "inference": inference_seconds,
            "filter": filter_seconds,
            "write": write_seconds,
            "total": started.elapsed().as_secs_f64(),
        },
    });
    let mut text = serde_json::to_string_pretty(&doc)?;
    text.push('\n');
    npy::write_atomic(&out.join("provenance.json"), text.as_bytes())?;
    eprintln!(
        "film-dust: {} of {} detections kept ({} px) in {:.1} s",
        found.kept_components,
        found.components,
        found.kept_pixels,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

fn file_sha256(path: &Path) -> Result<String> {
    film_dust::contract::file_sha256_hex(path).with_context(|| path.display().to_string())
}

/// A positive rendering of the negative's intensity with detections in red, reduced
/// to [`OVERLAY_EDGE`]: each output pixel averages its block, and is marked when any
/// pixel of the block is.
fn overlay(values: &[f32], mask: &[bool], w: usize, h: usize) -> image::RgbImage {
    let factor = w.max(h).div_ceil(OVERLAY_EDGE).max(1);
    let (ow, oh) = (w.div_ceil(factor), h.div_ceil(factor));
    let mut sorted: Vec<f32> = values.iter().step_by(97).copied().collect();
    sorted.sort_by(f32::total_cmp);
    let high = sorted
        .get(sorted.len() * 99 / 100)
        .copied()
        .unwrap_or(1.)
        .max(1e-6);
    let mut img = image::RgbImage::new(ow as u32, oh as u32);
    for oy in 0..oh {
        for ox in 0..ow {
            let (mut sum, mut n, mut marked) = (0f32, 0f32, false);
            for y in oy * factor..((oy + 1) * factor).min(h) {
                for x in ox * factor..((ox + 1) * factor).min(w) {
                    sum += values[y * w + x];
                    n += 1.;
                    marked |= mask[y * w + x];
                }
            }
            let t = (sum / n.max(1.) / high).clamp(0., 1.);
            let grey = ((1. - t.powf(1. / 2.2)) * 255.).round() as u8;
            let pixel = if marked { [255, 0, 0] } else { [grey; 3] };
            img.put_pixel(ox as u32, oy as u32, image::Rgb(pixel));
        }
    }
    img
}

/// Saves `image` to `path` whole or not at all: into a partial file beside it,
/// synced, then renamed over `path`. The format follows `path`'s extension.
fn save_atomic<P>(image: &image::ImageBuffer<P, Vec<P::Subpixel>>, path: &Path) -> Result<()>
where
    P: image::PixelWithColorType,
    [P::Subpixel]: image::EncodableLayout,
{
    let partial = npy::partial_path(path);
    image
        .save(&partial)
        .with_context(|| partial.display().to_string())?;
    // Synced through a writable handle: Windows flushes only a file opened for writing.
    std::fs::OpenOptions::new()
        .write(true)
        .open(&partial)?
        .sync_all()?;
    std::fs::rename(&partial, path).with_context(|| path.display().to_string())
}

fn run_tensor(
    pack_dir: &Path,
    input: &Path,
    out: &Path,
    tiled: bool,
    args: &RuntimeArgs,
) -> Result<()> {
    let (shape, data) = npy::read::<f32>(input)?;
    let (h, w, channels) = match shape[..] {
        [h, w] => (h, w, 1),
        [h, w, 3] => (h, w, 3),
        _ => bail!("{} must be H×W or H×W×3, not {shape:?}", input.display()),
    };
    if w == 0 || h == 0 {
        bail!("{} is empty", input.display());
    }
    if let Some(bad) = data.iter().find(|v| !v.is_finite()) {
        bail!("{} holds {bad}", input.display());
    }
    let mut model = args.load(pack_dir)?;
    let expected = model.pack().contract.input.channels;
    if channels != expected {
        bail!(
            "{} has {channels} channel(s), but the model expects {expected}",
            input.display()
        );
    }
    let planar: Vec<f32> = if channels == 3 {
        let plane = w * h;
        let mut buf = vec![0f32; 3 * plane];
        let (r, gb) = buf.split_at_mut(plane);
        let (g, b) = gb.split_at_mut(plane);
        for (i, p) in data.as_chunks::<3>().0.iter().enumerate() {
            r[i] = p[0];
            g[i] = p[1];
            b[i] = p[2];
        }
        buf
    } else {
        data
    };
    let output = match tiled {
        true => {
            let tiling = model.pack().contract.tiling;
            tiler::run_frame_channels(&mut model, &planar, channels, w, h, tiling, None, &mut |_, _| {})?
        }
        false => model.run_tensor(&planar, w, h, None)?,
    };
    npy::write(out, &[h, w], &output)
}

fn filter_tensor(
    confidence: &Path,
    intensity: &Path,
    out: &Path,
    op: OperatingPoint,
    contrast_out: Option<&Path>,
) -> Result<()> {
    let (conf, w, h) = read_frame(confidence)?;
    let (values, iw, ih) = read_frame(intensity)?;
    if (w, h) != (iw, ih) {
        bail!("the confidence is {w} × {h}, the intensity {iw} × {ih}");
    }
    let started = Instant::now();
    let found = operating::detections(&conf, &values, w, h, op)?;
    let seconds = started.elapsed().as_secs_f64();
    let mask: Vec<u8> = found.mask.iter().map(|m| u8::from(*m)).collect();
    npy::write(out, &[h, w], &mask)?;
    if let Some(path) = contrast_out {
        npy::write(path, &[h, w], &operating::contrast(&values, w, h)?)?;
    }
    println!(
        "{}",
        json!({
            "threshold": op.threshold,
            "min_contrast": op.min_contrast,
            "candidate_pixels": found.candidate_pixels,
            "components": found.components,
            "kept_components": found.kept_components,
            "kept_pixels": found.kept_pixels,
            "seconds": seconds,
        })
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn the_cli_is_well_formed() {
        Cli::command().debug_assert();
    }

    #[test]
    fn operating_flags_parse_and_conflict() {
        let cli = Cli::try_parse_from([
            "film-dust",
            "filter-tensor",
            "--confidence",
            "c.npy",
            "--intensity",
            "i.npy",
            "--out",
            "m.npy",
        ])
        .unwrap();
        let Command::FilterTensor { operating, .. } = cli.command else {
            panic!()
        };
        assert_eq!(operating.point().unwrap(), OperatingPoint::V1);

        let cli = Cli::try_parse_from([
            "film-dust",
            "predict",
            "scan.tif",
            "--model",
            "pack",
            "--out",
            "o",
            "--no-filter",
            "--threshold",
            "0.3",
        ])
        .unwrap();
        let Command::Predict { operating, .. } = cli.command else {
            panic!()
        };
        assert_eq!(
            operating.point().unwrap(),
            OperatingPoint {
                threshold: 0.3,
                min_contrast: None
            }
        );

        assert!(
            Cli::try_parse_from([
                "film-dust",
                "predict",
                "s.tif",
                "--model",
                "p",
                "--out",
                "o",
                "--no-filter",
                "--min-contrast",
                "3",
            ])
            .is_err(),
            "--min-contrast and --no-filter conflict"
        );
        for bad in ["0", "1.5", "NaN"] {
            let cli = Cli::try_parse_from([
                "film-dust",
                "predict",
                "s.tif",
                "--model",
                "p",
                "--out",
                "o",
                "--threshold",
                bad,
            ])
            .unwrap();
            let Command::Predict { operating, .. } = cli.command else {
                panic!()
            };
            assert!(operating.point().is_err(), "{bad}");
        }
        assert!(
            Cli::try_parse_from([
                "film-dust",
                "predict",
                "s.tif",
                "--model",
                "p",
                "--out",
                "o",
                "--threads",
                "0"
            ])
            .is_err()
        );
    }

    #[test]
    fn inference_only_commands() {
        let names: Vec<String> = Cli::command()
            .get_subcommands()
            .map(|c| c.get_name().to_string())
            .collect();
        assert_eq!(names, ["inspect", "predict", "run-tensor", "filter-tensor"]);
    }

    #[test]
    fn filter_tensor_writes_a_mask_and_refuses_mismatched_frames() {
        let dir = tempfile::tempdir().unwrap();
        let (w, h) = (40, 30);
        let mut intensity = vec![0.5f32; w * h];
        intensity[15 * w + 20] = 0.1;
        let mut confidence = vec![0f32; w * h];
        confidence[15 * w + 20] = 0.9;
        let (c, i, m) = (
            dir.path().join("c.npy"),
            dir.path().join("i.npy"),
            dir.path().join("m.npy"),
        );
        npy::write(&c, &[h, w], &confidence).unwrap();
        npy::write(&i, &[h, w], &intensity).unwrap();
        filter_tensor(&c, &i, &m, OperatingPoint::V1, None).unwrap();
        let (shape, mask) = npy::read::<u8>(&m).unwrap();
        assert_eq!(shape, [h, w]);
        assert_eq!(mask.iter().map(|v| *v as usize).sum::<usize>(), 1);
        assert_eq!(mask[15 * w + 20], 1);

        npy::write(&i, &[w, h], &intensity).unwrap();
        let err = filter_tensor(&c, &i, &m, OperatingPoint::V1, None).unwrap_err();
        assert!(err.to_string().contains("40 × 30"), "{err}");
    }

    #[test]
    fn a_missing_runtime_fails_before_reading_and_says_how_to_fix_it() {
        let dir = tempfile::tempdir().unwrap();
        let args = RuntimeArgs {
            runtime: Some(dir.path().join("libonnxruntime.so")),
            threads: None,
        };
        // No pack either: the pack is checked first, and says so.
        let err = args.load(dir.path()).err().unwrap().to_string();
        assert!(err.contains("dust-model.json"), "{err}");
        assert!(!err.to_lowercase().contains("python"), "{err}");
    }
}
