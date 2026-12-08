//! A film scan's samples as the scanner wrote them: the first page's 16-bit samples,
//! turned upright by the file's orientation and otherwise untouched. This is the
//! input the pack contract's preprocessing ([`crate::intensity`]) is defined on.
//!
//! By default only what the contract stands on is read ([`linear_scan`]): 16-bit
//! integer RGB or grayscale with no ICC profile, in a file SilverFast wrote and
//! declared a linear scan of a negative. Anything else is refused with the reason,
//! never read as if it were linear. A caller who knows a file holds linear
//! negative transmission anyway may pass [`Policy::AssumeLinearNegative`]: the
//! samples are then read whatever the file declares, and the result says it is
//! outside the contract.
//!
//! SilverFast's DNGs hold the same samples in their raw directory, a SubIFD of
//! `LinearRaw` photometry: 16 bits, one or three samples, uncompressed. They are read
//! there, and only when nothing rescales them (no black or white level,
//! linearization table, active area or crop tags), so the samples are the scanner's
//! own code values as a TIFF's are.
//!
//! An infrared plane some scanners write on a second page is not read: the model
//! detects dust from the visible samples alone.
use crate::linear_scan::{self, ScanFacts};
use crate::tiff::{Ifd, Tiff, tag};
use anyhow::{Context, Result, bail, ensure};
use image::ImageDecoder;
use serde::Serialize;
use std::path::Path;

/// The most pixels a scan may have.
pub const MAX_PIXELS: u64 = 150_000_000;
/// `LinearRaw` photometric interpretation.
const LINEAR_RAW: u64 = 34892;
/// DNG tags that would rescale or crop the samples: `LinearizationTable`,
/// `BlackLevel`, `BlackLevelDeltaH`, `BlackLevelDeltaV`, `WhiteLevel`,
/// `DefaultCropOrigin`, `DefaultCropSize`, `ActiveArea`.
const RESCALING: [u16; 8] = [50712, 50714, 50715, 50716, 50717, 50719, 50720, 50829];

/// What a scan's file is allowed to be.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Policy {
    /// The strict contract: a SilverFast scan declared linear, of a negative.
    #[default]
    Contract,
    /// Any 16-bit integer RGB or grayscale TIFF (or uncompressed linear DNG), taken
    /// to hold linear negative transmission on the caller's word.
    AssumeLinearNegative,
}

/// The kind of file a scan came in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    Tiff,
    Dng,
}

/// What a scan's file is, read from its directories without decoding it.
#[derive(Debug, Clone, Serialize)]
pub struct Inspection {
    pub format: Format,
    /// Upright size.
    pub width: u64,
    pub height: u64,
    pub channels: u64,
    pub bits: Vec<u64>,
    pub orientation: u64,
    /// Directories in the main chain (a second page may be an infrared plane, which
    /// is not read).
    pub pages: usize,
    pub software: Option<String>,
    pub icc_profile: bool,
    pub declared_linear: bool,
    pub negative: Option<bool>,
    /// Whether the file is within the strict input contract: its declared facts and
    /// its sample layout both.
    pub within_contract: bool,
    /// Why it is not, when it is not: [`Inspection::format_failures`] and the facts
    /// it fails to declare.
    pub contract_failures: Vec<String>,
    /// Why its samples can't be read at all, whatever is assumed of them (not 16-bit
    /// unsigned integer grey or RGB, too large, or a DNG raw image that is
    /// compressed, tiled, planar or rescaled); empty when they can.
    pub format_failures: Vec<String>,
}

impl Inspection {
    /// Whether [`read`] reads the file under `policy`.
    pub fn readable(&self, policy: Policy) -> bool {
        self.format_failures.is_empty()
            && (self.within_contract || policy == Policy::AssumeLinearNegative)
    }
}

/// A scan's own samples, turned upright.
#[derive(Debug)]
pub struct ScannerSamples {
    pub width: u32,
    pub height: u32,
    /// 3 for RGB, 1 for grayscale.
    pub channels: usize,
    /// `width` × `height` × `channels` samples, row by row, channels interleaved, in
    /// the scanner's 16-bit code values.
    pub samples: Vec<u16>,
    pub inspection: Inspection,
}

/// The first directory of the TIFF at `path`, its facts, and the DNG raw directory
/// when the file is a DNG.
struct Opened {
    tiff: Tiff,
    ifd0: Ifd,
    facts: ScanFacts,
    raw: Option<Ifd>,
}

fn open(path: &Path) -> Result<Opened> {
    let Some(mut tiff) = Tiff::open(path).with_context(|| path.display().to_string())? else {
        bail!("{} is not a TIFF or DNG", path.display());
    };
    let first = tiff.first;
    let ifd0 = tiff
        .ifd(first)
        .with_context(|| format!("{}: the first directory does not read", path.display()))?;
    let facts = linear_scan::facts(&mut tiff, &ifd0);
    let raw =
        match ifd0.entries.contains_key(&tag::DNG_VERSION) {
            true => Some(raw_directory(&mut tiff, &ifd0).with_context(|| {
                format!("{} is a DNG without a linear raw image", path.display())
            })?),
            false => None,
        };
    Ok(Opened {
        tiff,
        ifd0,
        facts,
        raw,
    })
}

/// A DNG's full-resolution `LinearRaw` directory: the first directory or one of its
/// first eight SubIFDs.
fn raw_directory(tiff: &mut Tiff, ifd0: &Ifd) -> Option<Ifd> {
    let subs = ifd0
        .entries
        .get(&tag::SUB_IFDS)
        .and_then(|e| tiff.numbers(e, 64))
        .unwrap_or_default();
    let mut offsets = vec![tiff.first];
    offsets.extend(subs.into_iter().take(8));
    for offset in offsets {
        let Some(ifd) = tiff.ifd(offset) else {
            continue;
        };
        let kind = tiff.number(&ifd, tag::NEW_SUBFILE_TYPE).unwrap_or(0);
        if kind == 0 && tiff.number(&ifd, tag::PHOTOMETRIC) == Some(LINEAR_RAW) {
            return Some(ifd);
        }
    }
    None
}

/// What the scan at `path` is ([`Inspection`]), without decoding it.
pub fn inspect(path: &Path) -> Result<Inspection> {
    let mut opened = open(path)?;
    inspection(&mut opened)
}

fn inspection(opened: &mut Opened) -> Result<Inspection> {
    let Opened {
        tiff,
        ifd0,
        facts,
        raw,
    } = opened;
    let page = raw.as_ref().unwrap_or(ifd0);
    let width = tiff.number(page, tag::WIDTH).context("no width")?;
    let height = tiff.number(page, tag::HEIGHT).context("no height")?;
    let channels = tiff.number(page, tag::SAMPLES).unwrap_or(1);
    let bits = page
        .entries
        .get(&tag::BITS)
        .and_then(|e| tiff.numbers(e, 16))
        .unwrap_or_else(|| vec![1]);
    let orientation = tiff.number(ifd0, tag::ORIENTATION).unwrap_or(1);
    let (width, height) = match orientation {
        5..=8 => (height, width),
        _ => (width, height),
    };
    let format_failures = format_failures(tiff, page, raw.is_some(), orientation);
    let mut contract_failures = format_failures.clone();
    contract_failures.extend(facts.contract_failures());
    Ok(Inspection {
        format: if raw.is_some() {
            Format::Dng
        } else {
            Format::Tiff
        },
        width,
        height,
        channels,
        bits,
        orientation,
        pages: tiff.pages(16),
        software: facts.software.clone(),
        icc_profile: facts.icc_profile,
        declared_linear: facts.linear,
        negative: facts.negative,
        within_contract: contract_failures.is_empty(),
        contract_failures,
        format_failures,
    })
}

/// Why the samples of `page` (the DNG raw directory when `dng`) can't be read.
fn format_failures(tiff: &mut Tiff, page: &Ifd, dng: bool, orientation: u64) -> Vec<String> {
    let mut out = Vec::new();
    let width = tiff.number(page, tag::WIDTH).unwrap_or(0);
    let height = tiff.number(page, tag::HEIGHT).unwrap_or(0);
    let channels = tiff.number(page, tag::SAMPLES).unwrap_or(1);
    let bits = page
        .entries
        .get(&tag::BITS)
        .and_then(|e| tiff.numbers(e, 16))
        .unwrap_or_else(|| vec![1]);
    if !matches!(channels, 1 | 3) {
        out.push(format!(
            "it has {channels} samples per pixel; only grey (1) or RGB (3) is read"
        ));
    }
    if bits.len() as u64 != channels || bits.iter().any(|b| *b != 16) {
        out.push(format!(
            "its samples are {bits:?} bits; only 16-bit samples are read"
        ));
    }
    let unsigned = match page.entries.get(&tag::SAMPLE_FORMAT) {
        Some(e) => tiff
            .numbers(e, 16)
            .is_some_and(|v| v.iter().all(|f| *f == 1)),
        None => true,
    };
    if !unsigned {
        out.push("its samples are not unsigned integers".into());
    }
    if checked_size(width, height, channels.max(1)).is_none() {
        out.push(format!(
            "its size {width} × {height} is empty or over {MAX_PIXELS} pixels"
        ));
    }
    if !(1..=8).contains(&orientation) {
        out.push(format!(
            "its orientation {orientation} is not a TIFF orientation"
        ));
    }
    if dng {
        if let Some(t) = RESCALING.iter().find(|t| page.entries.contains_key(t)) {
            out.push(format!(
                "its raw image has tag {t}, which rescales or crops its samples"
            ));
        }
        if page.entries.contains_key(&tag::TILE_WIDTH) {
            out.push("its raw image is tiled".into());
        }
        let compression = tiff.number(page, tag::COMPRESSION).unwrap_or(1);
        if compression != 1 {
            out.push(format!("its raw image is compressed ({compression})"));
        }
        let planar = tiff.number(page, tag::PLANAR).unwrap_or(1);
        if planar != 1 {
            out.push("its raw image's samples are not interleaved".into());
        }
    }
    out
}

/// The scanner samples of the TIFF or DNG at `path` ([module docs](self)).
pub fn read(path: &Path, policy: Policy) -> Result<ScannerSamples> {
    let mut opened = open(path)?;
    let inspection = inspection(&mut opened)?;
    if !inspection.format_failures.is_empty() {
        bail!(
            "{}'s samples can't be read: {}",
            path.display(),
            inspection.format_failures.join("; ")
        );
    }
    if !inspection.within_contract && policy == Policy::Contract {
        bail!(
            "{} is outside the input contract (a linear 16-bit SilverFast scan of a negative): {}. \
             If you know its samples are linear negative transmission, pass --assume-linear-negative",
            path.display(),
            inspection.contract_failures.join("; ")
        );
    }
    let (width, height, channels, samples) = match opened.raw.take() {
        Some(raw) => {
            let orientation = inspection.orientation;
            dng(&mut opened.tiff, &raw, orientation, path)?
        }
        None => tiff_page(path)?,
    };
    Ok(ScannerSamples {
        width,
        height,
        channels,
        samples,
        inspection,
    })
}

/// A TIFF's first page, decoded and turned upright.
fn tiff_page(path: &Path) -> Result<(u32, u32, usize, Vec<u16>)> {
    let mut decoder =
        image::codecs::tiff::TiffDecoder::new(std::io::BufReader::new(std::fs::File::open(path)?))
            .with_context(|| format!("{}: the image does not decode", path.display()))?;
    let (w, h) = decoder.dimensions();
    ensure!(
        u64::from(w) * u64::from(h) <= MAX_PIXELS,
        "{} is too large: {w} × {h}",
        path.display()
    );
    let channels = match decoder.color_type() {
        image::ColorType::Rgb16 => 3,
        image::ColorType::L16 => 1,
        other => bail!(
            "{} holds {other:?} samples; only 16-bit integer RGB or grayscale scans are read",
            path.display()
        ),
    };
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut image = image::DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    let (width, height) = (image.width(), image.height());
    let samples = match image {
        image::DynamicImage::ImageRgb16(b) => b.into_raw(),
        image::DynamicImage::ImageLuma16(b) => b.into_raw(),
        _ => bail!("{} decoded to unexpected samples", path.display()),
    };
    Ok((width, height, channels, samples))
}

/// A DNG's raw directory's samples ([module docs](self)), turned by `orientation`.
fn dng(
    tiff: &mut Tiff,
    raw: &Ifd,
    orientation: u64,
    path: &Path,
) -> Result<(u32, u32, usize, Vec<u16>)> {
    let name = path.display();
    if let Some(t) = RESCALING.iter().find(|t| raw.entries.contains_key(t)) {
        bail!("{name}'s raw image has tag {t}, which rescales or crops its samples");
    }
    if raw.entries.contains_key(&tag::TILE_WIDTH) {
        bail!("{name}'s raw image is tiled, which isn't read");
    }
    let width = tiff.number(raw, tag::WIDTH).context("no width")?;
    let height = tiff.number(raw, tag::HEIGHT).context("no height")?;
    let channels = tiff.number(raw, tag::SAMPLES).unwrap_or(1);
    let bits = raw
        .entries
        .get(&tag::BITS)
        .and_then(|e| tiff.numbers(e, 16))
        .unwrap_or_default();
    let compression = tiff.number(raw, tag::COMPRESSION).unwrap_or(1);
    let planar = tiff.number(raw, tag::PLANAR).unwrap_or(1);
    // Unsigned integers, TIFF's default when the tag is absent; never floats.
    let unsigned = match raw.entries.get(&tag::SAMPLE_FORMAT) {
        Some(e) => tiff
            .numbers(e, 16)
            .is_some_and(|v| v.iter().all(|f| *f == 1)),
        None => true,
    };
    if !matches!(channels, 1 | 3)
        || bits.len() as u64 != channels
        || bits.iter().any(|b| *b != 16)
        || compression != 1
        || planar != 1
        || !unsigned
    {
        bail!(
            "{name}'s raw image is {channels} sample(s) of {bits:?} bits, compression {compression}: \
             only uncompressed, interleaved 16-bit unsigned grey or RGB is read"
        );
    }
    let expected = checked_size(width, height, channels)
        .with_context(|| format!("{name}'s raw image is {width} × {height}"))?;
    let offsets = raw
        .entries
        .get(&tag::STRIP_OFFSETS)
        .and_then(|e| tiff.numbers(e, 1 << 20))
        .context("no strip offsets")?;
    let counts = raw
        .entries
        .get(&tag::STRIP_BYTES)
        .and_then(|e| tiff.numbers(e, 1 << 20))
        .context("no strip byte counts")?;
    ensure!(
        offsets.len() == counts.len(),
        "the strips don't match their sizes"
    );
    let total = counts
        .iter()
        .try_fold(0u64, |a, c| a.checked_add(*c))
        .context("the strips' sizes overflow")?;
    ensure!(
        total == expected as u64,
        "the strips hold {total} bytes, the image {expected}"
    );
    let mut bytes = vec![0u8; expected];
    let mut at = 0usize;
    for (offset, count) in offsets.iter().zip(&counts) {
        let count = *count as usize;
        tiff.read_at(*offset, &mut bytes[at..at + count])
            .with_context(|| format!("{name}: the raw image is cut off"))?;
        at += count;
    }
    let samples: Vec<u16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| match tiff.little {
            true => u16::from_le_bytes([b[0], b[1]]),
            false => u16::from_be_bytes([b[0], b[1]]),
        })
        .collect();
    let (w, h) = (width as u32, height as u32);
    let channels = channels as usize;
    if orientation == 1 {
        return Ok((w, h, channels, samples));
    }
    let Some(turn) = u8::try_from(orientation)
        .ok()
        .and_then(image::metadata::Orientation::from_exif)
    else {
        bail!("{name} has orientation {orientation}");
    };
    let mut image = match channels {
        1 => image::DynamicImage::ImageLuma16(
            image::ImageBuffer::from_raw(w, h, samples).context("size")?,
        ),
        _ => image::DynamicImage::ImageRgb16(
            image::ImageBuffer::from_raw(w, h, samples).context("size")?,
        ),
    };
    image.apply_orientation(turn);
    let (w, h) = (image.width(), image.height());
    let samples = match image {
        image::DynamicImage::ImageLuma16(b) => b.into_raw(),
        image::DynamicImage::ImageRgb16(b) => b.into_raw(),
        _ => unreachable!("turned images keep their sample type"),
    };
    Ok((w, h, channels, samples))
}

/// The bytes of a `width` × `height` image of `channels` 16-bit samples, when it is
/// non-empty, within [`MAX_PIXELS`], and its size fits in memory arithmetic.
pub fn checked_size(width: u64, height: u64, channels: u64) -> Option<usize> {
    let pixels = width.checked_mul(height)?;
    if width == 0 || height == 0 || pixels > MAX_PIXELS {
        return None;
    }
    let bytes = pixels.checked_mul(channels)?.checked_mul(2)?;
    usize::try_from(bytes).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiff::kind;
    use crate::tiff::tests::build;

    fn xmp(negative: &str) -> Vec<u8> {
        format!(
            r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:Silverfast="LSI/" Silverfast:HDRScan="Yes" Silverfast:Gamma="1" Silverfast:Negative="{negative}"/></rdf:RDF></x:xmpmeta>"#
        )
        .into_bytes()
    }

    fn short(tag: u16, v: u16) -> (u16, u16, u32, Vec<u8>) {
        (tag, kind::SHORT, 1, v.to_le_bytes().to_vec())
    }

    fn long(tag: u16, v: u32) -> (u16, u16, u32, Vec<u8>) {
        (tag, kind::LONG, 1, v.to_le_bytes().to_vec())
    }

    /// A SilverFast-like DNG whose first directory is the 3 × 2 grey `LinearRaw`
    /// image, its samples after the directory, with `extra` entries.
    fn dng_file(
        dir: &Path,
        negative: &str,
        orientation: u16,
        extra: &[(u16, u16, u32, Vec<u8>)],
    ) -> std::path::PathBuf {
        let samples: Vec<u8> = (1u16..=6).flat_map(|v| (v * 1000).to_le_bytes()).collect();
        let software = b"SilverFast 9.2.5\0".to_vec();
        let xmp = xmp(negative);
        let mut entries = vec![
            (tag::DNG_VERSION, kind::BYTE, 4, vec![1, 4, 0, 0]),
            short(tag::WIDTH, 3),
            short(tag::HEIGHT, 2),
            short(tag::BITS, 16),
            short(tag::COMPRESSION, 1),
            short(tag::PHOTOMETRIC, LINEAR_RAW as u16),
            short(tag::SAMPLES, 1),
            short(tag::ORIENTATION, orientation),
            (tag::SOFTWARE, kind::ASCII, software.len() as u32, software),
            (tag::XMP, kind::BYTE, xmp.len() as u32, xmp),
            long(tag::STRIP_BYTES, 12),
            long(tag::STRIP_OFFSETS, 0),
        ];
        entries.extend_from_slice(extra);
        // Lay out once to learn where the samples land, then point the strip at them.
        let first = build(&entries, &samples);
        let at = (first.len() - samples.len()) as u32;
        let strip = entries
            .iter_mut()
            .find(|e| e.0 == tag::STRIP_OFFSETS)
            .unwrap();
        strip.3 = at.to_le_bytes().to_vec();
        let path = dir.join("scan.dng");
        std::fs::write(&path, build(&entries, &samples)).unwrap();
        path
    }

    #[test]
    fn a_silverfast_linear_raw_dng_reads_as_its_samples() {
        let dir = tempfile::tempdir().unwrap();
        let path = dng_file(dir.path(), "Yes", 1, &[]);
        let scan = read(&path, Policy::Contract).unwrap();
        assert_eq!((scan.width, scan.height, scan.channels), (3, 2, 1));
        assert_eq!(scan.samples, [1000, 2000, 3000, 4000, 5000, 6000]);
        assert!(scan.inspection.within_contract);
        assert_eq!(scan.inspection.format, Format::Dng);
    }

    #[test]
    fn orientation_turns_the_samples() {
        let dir = tempfile::tempdir().unwrap();
        // 6: rotate 90° clockwise.
        let path = dng_file(dir.path(), "Yes", 6, &[]);
        let inspection = inspect(&path).unwrap();
        assert_eq!((inspection.width, inspection.height), (2, 3));
        let scan = read(&path, Policy::Contract).unwrap();
        assert_eq!((scan.width, scan.height), (2, 3));
        assert_eq!(scan.samples, [4000, 1000, 5000, 2000, 6000, 3000]);
    }

    #[test]
    fn a_positive_is_outside_the_contract_unless_assumed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dng_file(dir.path(), "No", 1, &[]);
        let err = read(&path, Policy::Contract).unwrap_err().to_string();
        assert!(
            err.contains("Negative") && err.contains("--assume-linear-negative"),
            "{err}"
        );
        let scan = read(&path, Policy::AssumeLinearNegative).unwrap();
        assert!(!scan.inspection.within_contract);
    }

    #[test]
    fn compressed_or_8_bit_raw_images_are_unreadable() {
        let dir = tempfile::tempdir().unwrap();
        for (extra, why) in [
            (vec![short(tag::COMPRESSION, 7)], "compressed"),
            (vec![short(tag::BITS, 8)], "16-bit"),
            (vec![short(tag::SAMPLES, 4)], "samples per pixel"),
        ] {
            let path = dng_file(dir.path(), "Yes", 1, &extra);
            let inspected = inspect(&path).unwrap();
            assert!(
                inspected.format_failures.iter().any(|f| f.contains(why)),
                "{why}: {:?}",
                inspected.format_failures
            );
            assert!(!inspected.within_contract);
            let err = read(&path, Policy::AssumeLinearNegative)
                .unwrap_err()
                .to_string();
            assert!(err.contains("can't be read"), "{err}");
        }
    }

    #[test]
    fn rescaling_tags_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dng_file(dir.path(), "Yes", 1, &[short(50717, 65535)]);
        let err = read(&path, Policy::AssumeLinearNegative)
            .unwrap_err()
            .to_string();
        assert!(err.contains("50717"), "{err}");
        let inspected = inspect(&path).unwrap();
        assert!(
            !inspected.within_contract,
            "a valid SilverFast declaration is not enough"
        );
        assert!(!inspected.readable(Policy::AssumeLinearNegative));
    }

    #[test]
    fn strip_sizes_that_do_not_add_up_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dng_file(dir.path(), "Yes", 1, &[]);
        let mut bytes = std::fs::read(&path).unwrap();
        // Claim 13 bytes in the strip: the image needs 12.
        let mut tiff = Tiff::open(&path).unwrap().unwrap();
        let first = tiff.first;
        let ifd = tiff.ifd(first).unwrap();
        let n = ifd.entries.len();
        let index = ifd
            .entries
            .keys()
            .position(|t| *t == tag::STRIP_BYTES)
            .unwrap();
        assert!(index < n);
        let at = 8 + 2 + index * 12 + 8;
        bytes[at..at + 4].copy_from_slice(&13u32.to_le_bytes());
        std::fs::write(&path, &bytes).unwrap();
        let err = read(&path, Policy::Contract).unwrap_err().to_string();
        assert!(err.contains("strips hold 13"), "{err}");
    }

    #[test]
    fn sizes_are_checked_without_overflow() {
        assert_eq!(checked_size(3, 2, 3), Some(36));
        assert_eq!(checked_size(0, 2, 1), None);
        assert_eq!(checked_size(u64::MAX, 2, 1), None);
        assert_eq!(checked_size(1 << 32, 1 << 32, 3), None);
        assert_eq!(checked_size(20_000, 20_000, 1), None, "over MAX_PIXELS");
    }

    #[test]
    fn a_16_bit_tiff_without_silverfast_facts_needs_the_assumption() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("plain.tif");
        let img = image::ImageBuffer::<image::Rgb<u16>, _>::from_raw(
            2,
            1,
            vec![100u16, 200, 300, 65535, 0, 3],
        )
        .unwrap();
        img.save(&path).unwrap();
        let err = read(&path, Policy::Contract).unwrap_err().to_string();
        assert!(err.contains("SilverFast"), "{err}");
        let scan = read(&path, Policy::AssumeLinearNegative).unwrap();
        assert_eq!(scan.channels, 3);
        assert_eq!(scan.samples, [100, 200, 300, 65535, 0, 3]);
        assert!(!scan.inspection.within_contract);

        let plain = inspect(&path).unwrap();
        assert!(plain.format_failures.is_empty());
        assert!(!plain.readable(Policy::Contract));
        assert!(plain.readable(Policy::AssumeLinearNegative));

        let eight = dir.path().join("eight.tif");
        image::RgbImage::new(2, 2).save(&eight).unwrap();
        let err = read(&eight, Policy::AssumeLinearNegative)
            .unwrap_err()
            .to_string();
        assert!(err.contains("16-bit"), "{err}");
        let inspected = inspect(&eight).unwrap();
        assert!(!inspected.within_contract);
        assert!(!inspected.readable(Policy::AssumeLinearNegative));
        assert!(
            inspected
                .format_failures
                .iter()
                .any(|f| f.contains("16-bit")),
            "{:?}",
            inspected.format_failures
        );

        let rgba = dir.path().join("rgba.tif");
        image::ImageBuffer::<image::Rgba<u16>, _>::new(2, 2)
            .save(&rgba)
            .unwrap();
        assert!(
            !inspect(&rgba)
                .unwrap()
                .readable(Policy::AssumeLinearNegative)
        );
    }
}
