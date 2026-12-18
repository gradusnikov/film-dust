//! The operating point: how a confidence map becomes detections. A detection is an
//! 8-connected component of pixels whose confidence is at least the threshold; with
//! a contrast filter, it is kept only when its darkest pixel lies at least
//! `min_contrast` local grain deviations below its surroundings. Dust is dark in a
//! negative's transmission, so faint grain clumps the model fires on are dropped and
//! real specks kept.
//!
//! The contrast of a pixel of scanner intensity `x` is
//!
//! ```text
//! background = median of the 15 × 15 window around the pixel
//! residual   = x − gaussian(x, σ = 3)
//! grain      = sqrt(gaussian(residual², σ = 8)) + 1e-9
//! contrast   = (background − x) / grain
//! ```
//!
//! computed in `f64`, past the frame's edges reading it reflected about its edge
//! with the edge sample repeated (`d c b a | a b c d | d c b a`), each Gaussian
//! separable, truncated at 4 σ, and applied down the columns first, then along the
//! rows. This is exactly SciPy's `ndimage.median_filter(x, size=15)` and
//! `ndimage.gaussian_filter(x, σ)` with their defaults (`mode="reflect"`,
//! `truncate=4.0`), with the same kernel and the same order of every addition, so
//! the masks are the ones the operating point was chosen and evaluated with.
//!
//! Contrast is computed only where it is needed: at pixels over the threshold, in
//! blocks around them. Each value is the one the full-frame computation gives, bit
//! for bit; [`contrast`] computes it everywhere, for checks.
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// The side of the median window.
pub const BACKGROUND: usize = 15;
/// σ of the Gaussian the residual is taken against.
pub const GRAIN_SMOOTH: f64 = 3.;
/// σ of the window the grain deviation is averaged over.
pub const GRAIN_WINDOW: f64 = 8.;
/// Gaussians are cut at this many σ.
pub const TRUNCATE: f64 = 4.;
/// Added to the grain deviation so a flat region never divides by zero.
pub const EPSILON: f64 = 1e-9;
/// The side of the blocks contrast is computed in.
const BLOCK: usize = 128;

/// A threshold and an optional contrast filter.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OperatingPoint {
    /// The confidence (0 to 1) a pixel is a candidate from, compared in `f32`.
    pub threshold: f32,
    /// The contrast a detection's darkest pixel must reach to be kept; `None` keeps
    /// every detection.
    pub min_contrast: Option<f64>,
}

impl OperatingPoint {
    /// The default operating point (frozen with `r4-mixed` v1 and kept for `r8-rgb-syn` v2).
    pub const V1: Self = Self {
        threshold: 0.5,
        min_contrast: Some(4.),
    };
}

impl Default for OperatingPoint {
    fn default() -> Self {
        Self::V1
    }
}

/// An operating point's detections over a frame.
#[derive(Debug, Clone, PartialEq)]
pub struct Detections {
    /// Row by row, `true` for a pixel of a kept detection.
    pub mask: Vec<bool>,
    /// Pixels at or over the threshold.
    pub candidate_pixels: usize,
    /// 8-connected components of those pixels.
    pub components: usize,
    /// Components the contrast filter kept (all of them without one).
    pub kept_components: usize,
    /// Pixels of the kept components.
    pub kept_pixels: usize,
}

/// The detections `op` makes of `confidence` over `intensity`, both `width` ×
/// `height` row by row.
pub fn detections(
    confidence: &[f32],
    intensity: &[f32],
    width: usize,
    height: usize,
    op: OperatingPoint,
) -> Result<Detections, crate::Error> {
    let n = frame_size(width, height)?;
    if confidence.len() != n {
        return Err(crate::Error::Failed(format!(
            "a confidence map of {} values is not {width} × {height}",
            confidence.len()
        )));
    }
    let candidates: Vec<bool> = confidence.iter().map(|c| *c >= op.threshold).collect();
    filter(&candidates, intensity, width, height, op.min_contrast)
}

/// The detections among `candidates` (pixels already at or over a threshold) that a
/// contrast filter of `min_contrast` keeps over `intensity`.
pub fn filter(
    candidates: &[bool],
    intensity: &[f32],
    width: usize,
    height: usize,
    min_contrast: Option<f64>,
) -> Result<Detections, crate::Error> {
    let n = frame_size(width, height)?;
    if candidates.len() != n || intensity.len() != n {
        return Err(crate::Error::Failed(format!(
            "a mask of {} values and an image of {} are not both {width} × {height}",
            candidates.len(),
            intensity.len()
        )));
    }
    let frame = Frame {
        values: intensity,
        width,
        height,
    };
    // The candidate pixels in order, and their contrast when it is needed.
    let at: Vec<usize> = (0..n).filter(|i| candidates[*i]).collect();
    let contrasts = match min_contrast {
        Some(_) => sparse_contrast(frame, &at),
        None => Vec::new(),
    };
    let mut mask = vec![false; n];
    let mut seen = vec![false; n];
    let (mut components, mut kept_components, mut kept_pixels) = (0, 0, 0);
    let mut stack = Vec::new();
    let mut members = Vec::new();
    for &start in &at {
        if seen[start] {
            continue;
        }
        components += 1;
        members.clear();
        seen[start] = true;
        stack.push(start);
        while let Some(i) = stack.pop() {
            members.push(i);
            let (y, x) = (i / width, i % width);
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    let (ny, nx) = (y as isize + dy, x as isize + dx);
                    if ny < 0 || nx < 0 || ny >= height as isize || nx >= width as isize {
                        continue;
                    }
                    let j = ny as usize * width + nx as usize;
                    if candidates[j] && !seen[j] {
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
        let keep = match min_contrast {
            None => true,
            Some(min) => members.iter().any(|i| {
                let k = at.binary_search(i).expect("a member is a candidate");
                contrasts[k] >= min
            }),
        };
        if keep {
            kept_components += 1;
            kept_pixels += members.len();
            for i in &members {
                mask[*i] = true;
            }
        }
    }
    Ok(Detections {
        mask,
        candidate_pixels: at.len(),
        components,
        kept_components,
        kept_pixels,
    })
}

/// The contrast of every pixel of `intensity`, `width` × `height` row by row.
pub fn contrast(intensity: &[f32], width: usize, height: usize) -> Result<Vec<f64>, crate::Error> {
    let n = frame_size(width, height)?;
    if intensity.len() != n {
        return Err(crate::Error::Failed(format!(
            "an image of {} values is not {width} × {height}",
            intensity.len()
        )));
    }
    let frame = Frame {
        values: intensity,
        width,
        height,
    };
    let all: Vec<usize> = (0..n).collect();
    Ok(sparse_contrast(frame, &all))
}

fn frame_size(width: usize, height: usize) -> Result<usize, crate::Error> {
    width
        .checked_mul(height)
        .filter(|n| *n > 0)
        .ok_or_else(|| crate::Error::Failed(format!("a frame of {width} × {height}")))
}

#[derive(Clone, Copy)]
struct Frame<'a> {
    values: &'a [f32],
    width: usize,
    height: usize,
}

impl Frame<'_> {
    fn at(&self, y: usize, x: usize) -> f64 {
        f64::from(self.values[y * self.width + x])
    }
}

/// The index an axis of `n` samples reads at position `i`: SciPy's `reflect`,
/// symmetric about the edges with the edge sample repeated, periodic further out.
pub fn reflect(i: isize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let period = 2 * n as isize;
    let m = i.rem_euclid(period);
    if m >= n as isize {
        (period - 1 - m) as usize
    } else {
        m as usize
    }
}

/// The half of a normalized Gaussian kernel of `sigma` from its centre out
/// (`[w0, w1, …, wr]`, `r = ⌊truncate·σ + ½⌋`), as SciPy computes it: `exp(−½/σ² ·
/// x²)` over `−r..=r`, divided by its sum taken as NumPy's pairwise sum takes it.
/// Only for the filter's own σ ([`GRAIN_SMOOTH`], [`GRAIN_WINDOW`]): kernels of at
/// most 128 taps, which NumPy sums in one block.
pub(crate) fn gaussian_kernel(sigma: f64) -> Vec<f64> {
    debug_assert!(
        sigma > 0. && (2. * (TRUNCATE * sigma + 0.5).floor() + 1.) <= 128.,
        "σ = {sigma} is not one of the filter's"
    );
    let radius = (TRUNCATE * sigma + 0.5) as isize;
    let a = -0.5 / (sigma * sigma);
    let full: Vec<f64> = (-radius..=radius)
        .map(|x| (a * (x * x) as f64).exp())
        .collect();
    let sum = 0. + numpy_pairwise_sum(&full);
    full[radius as usize..].iter().map(|v| v / sum).collect()
}

/// NumPy's pairwise summation of a contiguous `f64` array of at most 128 values:
/// eight running sums, combined in a tree, then the remainder in order.
fn numpy_pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    assert!(n <= 128, "longer kernels sum in blocks");
    if n < 8 {
        return a.iter().fold(-0., |s, v| s + v);
    }
    let mut r = [0f64; 8];
    r.copy_from_slice(&a[..8]);
    let whole = n - n % 8;
    let mut i = 8;
    while i < whole {
        for j in 0..8 {
            r[j] += a[i + j];
        }
        i += 8;
    }
    let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for v in &a[whole..] {
        res += v;
    }
    res
}

/// The smallest and largest index `reflect(i + j)` reads for `i` in `range` and `j`
/// within `radius`: the samples a 1-D filter of that radius needs.
fn reach(range: std::ops::Range<usize>, radius: usize, n: usize) -> std::ops::Range<usize> {
    let (mut lo, mut hi) = (usize::MAX, 0);
    let r = radius as isize;
    // Only the ends of the range and the mirrored overshoots matter, but the
    // windows are small; walking them keeps this obviously right.
    for i in [range.start, range.end - 1] {
        for j in -r..=r {
            let k = reflect(i as isize + j, n);
            lo = lo.min(k);
            hi = hi.max(k);
        }
    }
    // Interior positions read their own neighbourhoods, inside the ends' span.
    lo = lo.min(range.start);
    hi = hi.max(range.end - 1);
    lo..hi + 1
}

/// A rectangle of samples: rows `rows`, columns `cols`, row by row.
struct Patch {
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
    values: Vec<f64>,
}

impl Patch {
    fn at(&self, y: usize, x: usize) -> f64 {
        self.values[(y - self.rows.start) * self.cols.len() + (x - self.cols.start)]
    }
}

/// The Gaussian of `kernel` (its half from the centre out) over the rectangle `rows`
/// × `cols` of a `height` × `width` frame whose samples `source` gives: down the
/// columns first, then along the rows, each output the centre sample times the
/// centre weight plus, from the outermost pair in, each mirrored pair's sum times
/// its weight (SciPy's `correlate1d` for a symmetric kernel). `source` must give
/// every sample [`reach`] says the rectangle needs.
fn gaussian_patch(
    source: &dyn Fn(usize, usize) -> f64,
    width: usize,
    height: usize,
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
    kernel: &[f64],
) -> Patch {
    let radius = kernel.len() - 1;
    let need = reach(cols.clone(), radius, width);
    // Down the columns, for every column the row pass will read.
    let mut down = Vec::with_capacity(rows.len() * need.len());
    for y in rows.clone() {
        for x in need.clone() {
            let mut acc = source(y, x) * kernel[0];
            for k in (1..=radius).rev() {
                let above = source(reflect(y as isize - k as isize, height), x);
                let below = source(reflect(y as isize + k as isize, height), x);
                acc += (above + below) * kernel[k];
            }
            down.push(acc);
        }
    }
    let row_len = need.len();
    let mut values = Vec::with_capacity(rows.len() * cols.len());
    for (r, _) in rows.clone().enumerate() {
        let line = &down[r * row_len..(r + 1) * row_len];
        let read = |x: isize| line[reflect(x, width) - need.start];
        for x in cols.clone() {
            let mut acc = line[x - need.start] * kernel[0];
            for k in (1..=radius).rev() {
                acc += (read(x as isize - k as isize) + read(x as isize + k as isize)) * kernel[k];
            }
            values.push(acc);
        }
    }
    Patch { rows, cols, values }
}

/// The grain deviation over the rectangle `rows` × `cols` of `frame`.
fn grain_patch(
    frame: Frame<'_>,
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
    smooth_kernel: &[f64],
    window_kernel: &[f64],
) -> Patch {
    let (w, h) = (frame.width, frame.height);
    let window = window_kernel.len() - 1;
    // The residual is needed wherever the window reads.
    let res_rows = reach(rows.clone(), window, h);
    let res_cols = reach(cols.clone(), window, w);
    let source = |y: usize, x: usize| frame.at(y, x);
    let smooth = gaussian_patch(
        &source,
        w,
        h,
        res_rows.clone(),
        res_cols.clone(),
        smooth_kernel,
    );
    let mut squared = smooth;
    for (r, y) in res_rows.clone().enumerate() {
        for (c, x) in res_cols.clone().enumerate() {
            let i = r * res_cols.len() + c;
            let residual = frame.at(y, x) - squared.values[i];
            squared.values[i] = residual * residual;
        }
    }
    let source = |y: usize, x: usize| squared.at(y, x);
    let mut grain = gaussian_patch(&source, w, h, rows, cols, window_kernel);
    for v in &mut grain.values {
        *v = v.max(0.).sqrt() + EPSILON;
    }
    grain
}

/// The median of the [`BACKGROUND`] window around `(y, x)`.
fn background(frame: Frame<'_>, y: usize, x: usize, window: &mut Vec<f64>) -> f64 {
    let half = (BACKGROUND / 2) as isize;
    window.clear();
    for dy in -half..=half {
        let yy = reflect(y as isize + dy, frame.height);
        for dx in -half..=half {
            window.push(frame.at(yy, reflect(x as isize + dx, frame.width)));
        }
    }
    let mid = window.len() / 2;
    *window.select_nth_unstable_by(mid, f64::total_cmp).1
}

/// The contrast at each pixel index of `at` (in increasing order), in that order.
fn sparse_contrast(frame: Frame<'_>, at: &[usize]) -> Vec<f64> {
    if at.is_empty() {
        return Vec::new();
    }
    let smooth_kernel = gaussian_kernel(GRAIN_SMOOTH);
    let window_kernel = gaussian_kernel(GRAIN_WINDOW);
    let (w, h) = (frame.width, frame.height);
    let blocks_across = w.div_ceil(BLOCK);
    // The candidates of each block, as runs of `at`.
    let mut by_block: Vec<Vec<usize>> = vec![Vec::new(); blocks_across * h.div_ceil(BLOCK)];
    for (k, i) in at.iter().enumerate() {
        let (y, x) = (i / w, i % w);
        by_block[(y / BLOCK) * blocks_across + x / BLOCK].push(k);
    }
    let answers: Vec<Vec<(usize, f64)>> = by_block
        .par_iter()
        .enumerate()
        .filter(|(_, ks)| !ks.is_empty())
        .map(|(b, ks)| {
            let (by, bx) = (b / blocks_across, b % blocks_across);
            let rows = by * BLOCK..((by + 1) * BLOCK).min(h);
            let cols = bx * BLOCK..((bx + 1) * BLOCK).min(w);
            let grain = grain_patch(frame, rows, cols, &smooth_kernel, &window_kernel);
            let mut window = Vec::with_capacity(BACKGROUND * BACKGROUND);
            ks.iter()
                .map(|&k| {
                    let (y, x) = (at[k] / w, at[k] % w);
                    let bg = background(frame, y, x, &mut window);
                    (k, (bg - frame.at(y, x)) / grain.at(y, x))
                })
                .collect()
        })
        .collect();
    let mut out = vec![0f64; at.len()];
    for (k, v) in answers.into_iter().flatten() {
        out[k] = v;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A full-frame reference written the plain way: each Gaussian over the whole
    /// frame, the median at every pixel.
    fn reference(values: &[f32], w: usize, h: usize) -> Vec<f64> {
        let frame = Frame {
            values,
            width: w,
            height: h,
        };
        let sk = gaussian_kernel(GRAIN_SMOOTH);
        let wk = gaussian_kernel(GRAIN_WINDOW);
        let whole = |src: &dyn Fn(usize, usize) -> f64, k: &[f64]| {
            gaussian_patch(src, w, h, 0..h, 0..w, k).values
        };
        let smooth = whole(&|y, x| frame.at(y, x), &sk);
        let sq: Vec<f64> = (0..w * h)
            .map(|i| {
                let r = f64::from(values[i]) - smooth[i];
                r * r
            })
            .collect();
        let g = whole(&|y, x| sq[y * w + x], &wk);
        let mut window = Vec::new();
        (0..w * h)
            .map(|i| {
                let (y, x) = (i / w, i % w);
                let grain = g[i].max(0.).sqrt() + EPSILON;
                (background(frame, y, x, &mut window) - frame.at(y, x)) / grain
            })
            .collect()
    }

    /// A deterministic grainy frame with a few dark specks.
    pub(crate) fn frame(w: usize, h: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        let mut out: Vec<f32> = (0..w * h)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                0.5 + ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.05
            })
            .collect();
        for (y, x) in [
            (5usize, 7usize),
            (h / 2, w / 2),
            (h.saturating_sub(2), w.saturating_sub(3)),
        ] {
            out[y.min(h - 1) * w + x.min(w - 1)] = 0.2;
        }
        out
    }

    #[test]
    fn reflect_repeats_the_edge_sample_and_is_periodic() {
        let got: Vec<usize> = (-9..13).map(|i| reflect(i, 4)).collect();
        assert_eq!(
            got,
            [
                0, 0, 1, 2, 3, 3, 2, 1, 0, 0, 1, 2, 3, 3, 2, 1, 0, 0, 1, 2, 3, 3
            ]
        );
        assert!((-5..5).all(|i| reflect(i, 1) == 0));
        assert!(
            (-5..5).all(|i| reflect(i, 0) == 0),
            "an empty axis never divides by zero"
        );
    }

    /// The kernels are SciPy's, bit for bit (`scipy.ndimage._filters._gaussian_kernel1d`,
    /// SciPy 1.17, NumPy 1.26).
    #[test]
    fn kernels_are_scipys() {
        let k3 = gaussian_kernel(3.);
        let k8 = gaussian_kernel(8.);
        assert_eq!((k3.len(), k8.len()), (13, 33));
        let bits = |k: &[f64]| k[..3].iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&k3),
            [0x3fc105a329f98197, 0x3fc01a25f86eb137, 0x3fbb42a57d56c0be]
        );
        assert_eq!(
            bits(&k8),
            [0x3fa98895877538fa, 0x3fa955b74b96ea55, 0x3fa8bf797bf89c2e]
        );
    }

    #[test]
    fn blocked_contrast_is_the_full_frame_computation_bit_for_bit() {
        // Sizes around the block side and smaller than the window, so mirrored
        // reads past both edges, and periodic ones, are exercised.
        for (w, h) in [(300, 140), (129, 7), (20, 33), (1, 5)] {
            let values = frame(w, h, (w * 31 + h) as u64);
            let full = reference(&values, w, h);
            let blocked = contrast(&values, w, h).unwrap();
            assert!(
                full.iter()
                    .zip(&blocked)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{w} × {h}"
            );
        }
    }

    #[test]
    fn dark_specks_are_high_contrast() {
        let (w, h) = (64, 48);
        let values = frame(w, h, 7);
        let c = contrast(&values, w, h).unwrap();
        assert!(c[h / 2 * w + w / 2] > 10., "{}", c[h / 2 * w + w / 2]);
        let typical = c[10 * w + 30].abs();
        assert!(typical < 4., "{typical}");
    }

    #[test]
    fn components_are_eight_connected_and_filtered_by_their_darkest_pixel() {
        let (w, h) = (64, 48);
        let values = frame(w, h, 7);
        let mut confidence = vec![0f32; w * h];
        // A diagonal pair touching the dark speck at the centre: one component.
        confidence[h / 2 * w + w / 2] = 0.9;
        confidence[(h / 2 + 1) * w + w / 2 + 1] = 0.9;
        // A faint grain clump elsewhere, alone.
        confidence[10 * w + 30] = 0.7;
        // Under the threshold: never a candidate.
        confidence[30 * w + 10] = 0.49;
        let unfiltered = detections(
            &confidence,
            &values,
            w,
            h,
            OperatingPoint {
                threshold: 0.5,
                min_contrast: None,
            },
        )
        .unwrap();
        assert_eq!(
            (
                unfiltered.components,
                unfiltered.kept_components,
                unfiltered.kept_pixels
            ),
            (2, 2, 3)
        );
        let filtered = detections(&confidence, &values, w, h, OperatingPoint::V1).unwrap();
        assert_eq!(filtered.components, 2);
        assert_eq!(filtered.kept_components, 1);
        assert_eq!(
            filtered.kept_pixels, 2,
            "the whole speck component, its dim pixel too"
        );
        assert!(filtered.mask[(h / 2 + 1) * w + w / 2 + 1]);
        assert!(!filtered.mask[10 * w + 30]);
    }

    #[test]
    fn mismatched_sizes_are_errors() {
        assert!(detections(&[0.; 4], &[0.; 6], 2, 3, OperatingPoint::V1).is_err());
        assert!(contrast(&[], 0, 0).is_err());
        assert!(filter(&[true; 6], &[0.; 6], usize::MAX, 2, Some(4.)).is_err());
    }
}
