# film-dust

Dust and hair detection for scanned **monochrome and colour film negatives**, in Rust.
It finds defects from the visible samples alone, with no infrared plane, which
traditional silver black-and-white film can't give and which colour scans without ICE
lack. A small U-Net runs tile by tile through ONNX Runtime over a scan's own linear
samples. A contrast filter then keeps the detections that stand out from the film's
grain.

- **Inference only.** It writes a confidence map, a detection mask, an overlay and
  provenance. It repairs nothing.
- **No Python** to build or run. It reads SilverFast TIFF and DNG scans natively.
- **A pinned model pack.** The network is checked by size and SHA-256 against its
  manifest before it is loaded. The pack contract is shared with
  RAWmakase (`pch/rawmakase`).

The v7 (`r26-dual-v7`, recommended), v6 (`r22-dual`), v5 (`r17-ultra`), v4 (`r15-ultra`),
v3 (`r14-gated`), v2 (`r8-rgb-syn`) and v1 (`r4-mixed`) models, their evaluation and
their limits are in [MODEL_CARD.md](MODEL_CARD.md). In short, treat their output as
suggestions to preview and confirm, not automatic repairs.

## Visual examples (`v7` / `r26-dual-v7`)

Long transport/emulsion scratch removal (`v6` vs `v7`, Sensitivity 50) and giant
fibrous lint-wad / hairy dust-ball masking (no hollow donuts):

![Long transport scratch detection and healing: v6 vs v7](docs/images/v7-scratch-showcase.jpg)

![Giant fibrous lint-wad and hairy dust-ball masking in v7](docs/images/v7-clump-showcase.jpg)

Held-out real 35mm scans never seen during training — inverted positive input,
predicted dust probability mask, and `conf ≥ 0.5` detection overlay:

![Held-out 35mm B&W dust detection showcase (Kodak Tri-X 400, Rollei Retro 400S, Kentmere Pan 200)](docs/images/bw-showcase.jpg)

![Held-out 35mm colour dust detection showcase (Kodak Gold 200)](docs/images/color-showcase.jpg)

## Setup

1. **Build** (Rust 1.93 or later):

   ```sh
   cargo build --release
   # target/release/film-dust
   ```

2. **ONNX Runtime 1.23.2.** Download the archive for your platform from
   <https://github.com/microsoft/onnxruntime/releases/tag/v1.23.2>, for example
   `onnxruntime-linux-x64-1.23.2.tgz`. Then tell `film-dust` where the library is,
   in one of these ways (tried in this order):
   - `--runtime /absolute/path/to/libonnxruntime.so.1.23.2`
   - the `FILM_DUST_ORT_LIB` environment variable (or `RAWMAKASE_ORT_LIB`)
   - `libonnxruntime.so` / `libonnxruntime.dylib` / `onnxruntime.dll` placed beside
     the `film-dust` executable, or in `lib/` beside it

   Nothing is linked at build time, and system library paths are not searched. If you
   redistribute the library, include its `LICENSE` and `ThirdPartyNotices.txt`.

3. **A model pack.** This is a folder holding `dust-model.json` and `model.onnx`
   (with `SHA256SUMS`). Weights are never committed to this repository. Download the
   recommended v7 (`r26-dual-v7`, RGB + monochrome dual-decoder with anisotropic strip
   context for long scratches & big dust clumps, 12.25 MB) pack from Hugging Face or
   from GitHub Releases:

   ```sh
   # Hugging Face (https://huggingface.co/wgradkowski/film-dust)
   hf download wgradkowski/film-dust --local-dir packs/r26-dual-v7
   (cd packs/r26-dual-v7 && sha256sum -c SHA256SUMS)
   ```

   Or download `dust-model.json` and `model.onnx` from release `v0.7.0` (or earlier
   `v0.6.0` / `v0.5.0` / `v0.4.0` / `v0.3.0` / `v0.2.0` / `v0.1.0` packs) at
   <https://github.com/gradusnikov/film-dust/releases>.

## Usage

```sh
film-dust inspect scan.tif
film-dust predict scan.tif --model packs/r26-dual-v7 --out out/scan
```

`predict` writes into `--out`:

| File | Content |
|---|---|
| `confidence.tif` | full resolution, uint16, confidence × 65535 |
| `mask.tif` | full resolution, uint8, 255 for a kept detection |
| `overlay.png` | a greyscale positive preview, long edge at most 2048 px, kept detections in red |
| `confidence.npy` | float32 confidence, with `--float` |
| `provenance.json` | input file and SHA-256; scan facts; whether the input is within the contract; model id, version, manifest and model SHA-256; tiling; operating point; components found, kept and dropped; runtime library; output SHA-256s; timings |

Every file is written beside its final name, synced, then renamed into place, so an
interrupted run never leaves a truncated output.

### Commands

```
film-dust inspect <INPUT>... [--assume-linear-negative]
film-dust predict <INPUT> --model <PACK> --out <DIR>
    [--threshold 0.5] [--min-contrast 4.0 | --no-filter]
    [--runtime <LIB>] [--threads <N>] [--float] [--assume-linear-negative]
film-dust run-tensor --model <PACK> --input <IN.npy> --out <OUT.npy> [--tiled]
    [--runtime <LIB>] [--threads <N>]
film-dust filter-tensor --confidence <C.npy> --intensity <I.npy> --out <MASK.npy>
    [--threshold 0.5] [--min-contrast 4.0 | --no-filter] [--contrast <OUT.npy>]
```

- `inspect` prints one JSON line per file: its size, channels, bits and orientation;
  the facts its file declares; and whether it is within the contract, with the
  reasons when it is not.
- `run-tensor` runs the network on a float32 `H×W` (1-channel intensity) or `H×W×3`
  (3-channel linear RGB) `.npy`. By default that is one pass; `--tiled` tiles it as
  `predict` does.
- `filter-tensor` applies an operating point to a confidence map over the intensity
  it was made from. It writes a uint8 0/1 mask and prints the component counts.
  `--contrast` also writes every pixel's contrast as float64.

These two exist for parity checks and integration tests.

## Input contract

`predict` reads, by default, only what the model was trained for:

- **A SilverFast scan of a negative**, which must:
  - be a TIFF whose first page is 16-bit integer RGB or grayscale, or a DNG whose
    raw image is uncompressed 16-bit `LinearRaw` (1 or 3 samples). In a DNG, no tag
    may rescale or crop the samples: no black or white level, linearization table,
    active area or default crop;
  - name SilverFast in its `Software` tag;
  - carry no ICC profile;
  - declare in its XMP `LSI/` properties `HDRScan="Yes"`, `Gamma="1"` (and
    `GammaMakernotes` 1 when given) and `Negative="Yes"`. They are read as attributes
    or plain-text elements, under `x:xmpmeta` or `x:xapmeta`.
- **The samples** are the scanner's linear code values: turned upright by the file's
  orientation, at full resolution, with no crop, inversion or edit. Polarity is the
  negative's transmission, so dust is darker.
- **Model input** depends on the pack's preprocessing contract:
  - **v6 / v5 / v4 / v3 / v2 (`scanner-rgb-transmission` v1, recommended):** three planar
    linear RGB channels `[R, G, B]`, each sample divided by `65535` in `f32`; grayscale
    scans are replicated to `[I, I, I]`. An in-graph log-opponent layer converts RGB to
    `[L, log R − log G, log B − log G]`. In v6 (`r22-dual`), an in-graph chroma gate
    routes colour negatives bit-identically (`0.00e+00`) through the v5 (`r17-ultra`)
    dilated colour refiner while routing monochrome scans through a dedicated,
    real-B&W-trained decoder + 256-ch dilated bottleneck context. In v5 (`r17-ultra`),
    v4 (`r15-ultra`) and v3 (`r14-gated`), the chroma gate routes monochrome scans
    bit-identically through the v2 base.
  - **v1 (`scanner-intensity-transmission` v1):** one-channel scanner intensity,
    `(r + g + b) / (3 × 65535)` for RGB and `v / 65535` for grayscale, in `f32`.

  In both contracts there are no auto-levels and no per-tile normalisation. The
  contrast filter always runs on the 1-channel scanner intensity.
- **Infrared.** An infrared page, such as SilverFast HDRi's, is ignored.

Anything else is refused, and the error names the reason. If you know a 16-bit file
holds linear negative transmission anyway, `--assume-linear-negative` reads it. Its
`provenance.json` then records `"within_contract": false`.

## Model packs

A pack is a folder with `dust-model.json` and the ONNX file it names. The manifest
format is `rawmakase-film-dust-pack`, version 1. Unknown fields are refused.

```json
{
  "format": "rawmakase-film-dust-pack",
  "format_version": 1,
  "id": "r22-dual",
  "version": "1",
  "model": { "file": "model.onnx", "size_bytes": 11751658,
             "sha256": "081e84ffe63224a50e9b8418e154e9d9c14aad9001b2e23d1b041e0898d0f5d9" },
  "input":  { "name": "rgb",        "channels": 3 },
  "output": { "name": "confidence", "channels": 1 },
  "preprocessing": { "name": "scanner-rgb-transmission", "version": 1 },
  "tiling": { "tile": 512, "overlap": 64 },
  "opset": 17,
  "training": { "...": "free-form record of how the model was made" }
}
```

A pack is refused unless all of these hold:
- `model.file` is a bare file name;
- the file has exactly `size_bytes` bytes and the lowercase hex `sha256`;
- the preprocessing is `scanner-rgb-transmission` version 1 (with 3 input channels)
  or `scanner-intensity-transmission` version 1 (with 1 input channel);
- the output has 1 channel;
- `tile` is 32–2048 and a multiple of 16;
- `overlap × 2 < tile`.

The network takes `[N, C, H, W]` float32 (`C` = 3 for v2 or 1 for v1) and answers
`[N, 1, H, W]` confidence in 0 to 1. Any value outside that range, or NaN, is an
error. The SHA-256 of `dust-model.json` identifies the pack in provenance.

**Tiling.** Along each axis:
- square tiles start every `tile − overlap` pixels, and a last tile ends on the
  edge;
- a tile reaching past the frame reads it mirrored about the edge pixels;
- each tile's answer is weighted by `min(1, (d + 1) / (overlap + 1))` of its distance
  `d` from each side it shares with a neighbour, and the map is the weighted mean.

Frames are never resized. These are RAWmakase's rules too, so a pack answers the same
in both.

**Embedding.** The crate is also a library, `film_dust`:

```rust
use film_dust::{DustModel, Pack, intensity, operating, runtime, scanner, tiler};
let pack = Pack::open(pack_dir)?;
let mut model = DustModel::load(pack, &runtime::process_candidates(None), None)?;
let scan = scanner::read(path, scanner::Policy::Contract)?;
let luma = intensity::from_samples(&scan.samples, scan.channels).unwrap();
let (w, h) = (scan.width as usize, scan.height as usize);
let channels = model.pack().contract.input.channels;
let tiling = model.pack().contract.tiling;
let input = match channels {
    3 => intensity::rgb_from_samples(&scan.samples, scan.channels).unwrap(),
    _ => luma.clone(),
};
let confidence = tiler::run_frame_channels(
    &mut model, &input, channels, w, h, tiling, None, &mut |_, _| {},
)?;
let found = operating::detections(&confidence, &luma, w, h, operating::OperatingPoint::V1)?;
```

A cancel flag (`Option<&AtomicBool>`) stops a run between tiles and inside a running
tile. Errors are values: a missing runtime, a bad pack or a bad output never panics.

## The contrast filter

For each pixel of scanner intensity `x`:

```
background = median of the 15 × 15 window
residual   = x − gaussian(x, σ = 3)
grain      = sqrt(gaussian(residual², σ = 8)) + 1e-9
contrast   = (background − x) / grain
```

All of it is `f64`. Borders are SciPy's `reflect` (`d c b a | a b c d | d c b a`).
Gaussians are truncated at 4 σ and applied down the columns, then along the rows.
The kernel and the order of every addition are the ones SciPy's
`ndimage.gaussian_filter` and `median_filter` use, so the values are bit-identical to
the reference the operating point was chosen with.

Contrast is computed only in 128 × 128 blocks that hold candidate pixels, with the
median only at those pixels. That takes about 0.3 s on a 16.6 MP HP5 frame; SciPy
takes about 40 s.

## Verification

```sh
cargo test
cargo clippy --all-targets -- -D warnings
```

The unit tests cover:
- the pack contract, intensity, and the tiler (including invalid tilings, cancellation
  and out-of-range answers);
- the TIFF directory reader, SilverFast TIFF and DNG reading (orientation, rescaling
  tags, strip sizes, overflow) and the XMP facts;
- the contrast filter: SciPy's kernel bits, blocked against full-frame bit for bit,
  and 8-connected filtering;
- `.npy` files and the CLI.

They need no runtime or model.

**Parity with a pack.** Given a pack folder with its `parity/` cases, written by the
training tools (`<case>.input.npy` and the reference `<case>.native.npy`):

```sh
export FILM_DUST_ORT_LIB=/path/to/libonnxruntime.so.1.23.2
film-dust run-tensor --model packs/r22-dual --input packs/r22-dual/parity/odd_frame.input.npy \
    --out /tmp/odd_frame.npy --tiled
# compare /tmp/odd_frame.npy with parity/odd_frame.native.npy
```

Measured with ONNX Runtime 1.23.2 on Linux x86-64:
- **v6 (`r22-dual`, 3-channel) tiled inference** on the `512²`, `533 × 777`,
  `37 × 100`, `100 × 137` (monochrome) and `901 × 1203` (real Kodak Gold crop) cases
  matches PyTorch within `2.71 × 10⁻⁵` with 0 threshold flips, and is bit-identical
  (`0.00e+00`) to v5 (`r17-ultra`) on colour negatives through ONNX Runtime (`18.4 s` /
  `841 MB` peak RSS on a full 18.6 MP 5184 × 3600 B&W TIFF at 8 CPU threads).
- **v5 (`r17-ultra`, 3-channel) tiled inference** on the `512²`, `533 × 777`,
  `37 × 100`, `100 × 137` (monochrome) and `901 × 1203` (real Kodak Gold crop) cases
  matches PyTorch within `2.71 × 10⁻⁵` with 0 threshold flips, and is bit-identical
  (`0.00e+00`) to v2 on monochrome inputs through ONNX Runtime. Same ultra-slim
  `DustUNetUltra` graph and speed as v4 (`12.3 s` / `748 MB` peak RSS on a full 18.6 MP
  5280 × 3520 colour TIFF at 8 threads with CPU arena + memory pattern enabled).
- **v4 (`r15-ultra`, 3-channel) tiled inference** on the same 5 cases matches PyTorch
  within `2.48 × 10⁻⁵` with 0 threshold flips, and is bit-identical (`0.00e+00`) to v2
  on monochrome inputs through ONNX Runtime.
- **v3 (`r14-gated`, 3-channel) tiled inference** on the same 5 cases matches PyTorch
  within `2.95 × 10⁻⁵` with 0 threshold flips, and is bit-identical (`0.00e+00`) to v2
  on monochrome inputs through ONNX Runtime.
- **v2 (`r8-rgb-syn`, 3-channel) tiled inference** on the same 5 cases is bit-identical
  to RAWmakase's native output, and within `2.97 × 10⁻⁵` of PyTorch with 0 threshold
  flips.
- **v1 (`r4-mixed`, 1-channel) tiled inference** on the `512²`, `533 × 777`,
  `37 × 100` and `901 × 1203` cases is bit-identical to RAWmakase's native output,
  and within `2.2 × 10⁻⁵` of PyTorch with 0 threshold flips.
- **`filter-tensor`** against the SciPy reference: bit-identical contrast over every
  pixel and 0 mask differences, on the real crop and on two full validation frames
  (16.6 MP HP5, 24.2 MP camera).
- **`predict`** (v1) on a 4968 × 3336 HP5 DNG, run with nothing but `film-dust` on
  `PATH`: 9.7 s in all (6.7 s inference, 0.3 s filter, 8 threads), 389 MB peak memory.
  Its `confidence.tif` is pixel-identical to RAWmakase's.

## Release packs (maintainers only)

`scripts/prepare-release-pack.py` stages a local pack for publishing. It:
- copies the pack;
- strips local absolute paths from the manifest's `training` record;
- re-verifies the model's size and SHA-256;
- writes `SHA256SUMS`.

It is an optional maintainer helper, run with Python 3 and nothing else. It is **not**
needed to build or run `film-dust`.

```sh
python3 scripts/prepare-release-pack.py ~/film-dust-work/packs/r22-dual release/r22-dual
```

## Licence

MIT, see [LICENSE](LICENSE). Third-party licences and the provenance of the training
data are in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
