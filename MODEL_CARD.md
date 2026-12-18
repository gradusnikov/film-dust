# Model card: `r15-ultra` (v4, recommended), `r14-gated` (v3), `r8-rgb-syn` (v2) & `r4-mixed` (v1)

## What it does

The network finds dust, dirt and hairs on scans of **monochrome and colour film
negatives** from the visible samples alone, without an infrared plane.

- **v4 (`r15-ultra`, recommended):** takes 3-channel linear RGB transmission
  (`scanner-rgb-transmission` v1; monochrome scans replicated to `[I, I, I]`). Freezes
  the v2 (`r8-rgb-syn`) U-Net (1.97M params) as its base and adds an **ultra-slim
  chroma-gated dilated context colour refiner** (+61k params: compact dilated context
  `d = 1, 2, 4, 8` at 1/16 resolution, 1/4 skip fusion, and a lightweight full-res
  head). At **8.11 MB** (only +252 KB over v2, −31% smaller than v3) and **~1.17× v2
  CPU latency** (~1.28× faster than v3), its in-graph `16 × 16` max-pooled chroma gate
  keeps pure monochrome and near-monochrome 3-channel B&W scans **bit-identical** to v2
  (`0.00e+00` diff, zero B&W regression) while cutting colour negative false positives
  by **5.6×–6.0×** (`−82%` to `−83.5%`).
- **v3 (`r14-gated`):** earlier full-width chroma-gated colour refiner (+988k params,
  11.82 MB, ~1.50× v2 CPU latency); same frozen v2 base and chroma gate.
- **v2 (`r8-rgb-syn`):** takes 3-channel linear RGB transmission with an in-graph
  log-opponent layer `[L, log R − log G, log B − log G]`.
- **v1 (`r4-mixed`, still supported):** takes 1-channel scanner intensity
  (`scanner-intensity-transmission` v1).

All four output a confidence in 0 to 1 per pixel, at full resolution, and do not
repair anything.

The **default operating point** (v1–v4) turns confidence into detections:

1. confidence ≥ **0.5**;
2. 8-connected components;
3. keep a component only when its darkest pixel lies at least **4** local grain
   deviations below its background (`min_contrast = 4.0`).

`film-dust predict` applies it by default. `--no-filter` drops step 3.

| | v4 (`r15-ultra`, release `v0.4.0`, recommended) | v3 (`r14-gated`, release `v0.3.0`) | v2 (`r8-rgb-syn`, release `v0.2.0`) | v1 (`r4-mixed`, release `v0.1.0`) |
|---|---|---|---|---|
| Architecture | Frozen v2 base + ultra-slim chroma-gated dilated colour refiner (2.03M params, +61k) | Frozen v2 base + chroma-gated dilated context colour refiner (2.95M params, +988k) | 3-ch U-Net (depth 4, base 16, 1.97M params); in-graph log-opponent transform | 1-ch U-Net (depth 4, base 16); in-graph log transform |
| Format | ONNX opset 17, 8,113,899 bytes, SHA-256 `6bb66957445bd1f296def878057267672c2332b63e013974bf7f0927e6a5a073` | ONNX opset 17, 11,823,248 bytes, SHA-256 `259ee697144e0b2aa082945d5f1f476fe3c6283f0b82c799bdd9305dc3ebcd96` | ONNX opset 17, 7,862,302 bytes, SHA-256 `902e6c9baf450112b16b7606130d7dfcfe9781e4a2fecf68074a8e2021255ab5` | ONNX opset 17, 7,859,301 bytes, SHA-256 `ab6a11d8ad41a9889600094349875d517b7ce0f80a3fcf8022e3be3076f4030a` |
| Pack | `rawmakase-film-dust-pack` v1; `scanner-rgb-transmission` v1; tiles 512, overlap 64 | `rawmakase-film-dust-pack` v1; `scanner-rgb-transmission` v1; tiles 512, overlap 64 | `rawmakase-film-dust-pack` v1; `scanner-rgb-transmission` v1; tiles 512, overlap 64 | `rawmakase-film-dust-pack` v1; `scanner-intensity-transmission` v1; tiles 512, overlap 64 |
| Distribution | [Hugging Face (`wgradkowski/film-dust`)](https://huggingface.co/wgradkowski/film-dust) & [GitHub `v0.4.0`](https://github.com/gradusnikov/film-dust/releases/tag/v0.4.0) | [GitHub `v0.3.0`](https://github.com/gradusnikov/film-dust/releases/tag/v0.3.0) & HF tag `v0.3.0` | [GitHub `v0.2.0`](https://github.com/gradusnikov/film-dust/releases/tag/v0.2.0) & HF tag `v0.2.0` | [GitHub `v0.1.0`](https://github.com/gradusnikov/film-dust/releases/tag/v0.1.0) |
| Runtime | ONNX Runtime 1.23.2, CPU (~1.17× v2 latency; 12.3 s end-to-end on 18.6 MP scan) | ONNX Runtime 1.23.2, CPU (~1.50× v2 latency; 14.8 s on 18.6 MP scan) | ONNX Runtime 1.23.2, CPU (10.5 s on 18.6 MP scan) | ONNX Runtime 1.23.2, CPU |
| Training | Frozen v2 base; ultra refiner trained 2,500 steps (`lr=6e-4`, cosine) on 55% synthetic colour + 45% IR-verified real Kodak Gold hard negatives (1,854 crops, ≥8% IR dip masked to ignore, 50% anti-shortcut FILM-AA dust compositing), `channel_exposure`, `channel_permute` | Frozen v2 base; colour refiner trained 3,000 steps (`lr=4e-4`, cosine) on the same 55/45 stream | Warm-started from `r4-mixed`, 3,500 steps (`best.pt`), balanced 4 × 2,000 mono + colour synthetic pairs (70% FILM-AA shapes), `channel_exposure`, `chroma_dropout`, `channel_permute` | 8,000 steps, seed 0, 2 × 2,000 mono synthetic pairs (scanner + camera scales, 70% FILM-AA shapes) |

## Training data

- **v1 (`r4-mixed`) and v2 (`r8-rgb-syn`)** were trained exclusively on synthetic pairs:
  clean linear scenes (developed RAW crops or procedural) passed through a negative's
  characteristic curve with calibrated film grain, with dust and hair drawn on one
  branch at FILM-AA's annotated densities, sizes in mm, and partial defocus.
- **v4 (`r15-ultra`) and v3 (`r14-gated`)** freeze the synthetic-only v2 base and train
  their chroma-gated colour refiner on a 55/45 mix of synthetic colour pairs (with 20%
  small clipped highlights) and 1,854 IR-verified real hard-negative crops mined from
  64 training Kodak Gold 200 RGB+IR scans (any pixel with ≥8% IR attenuation dilated by
  4 px is masked to ignore so faint unlabelled dust is never treated as clean; 50% of
  real crops also have FILM-AA dust composited on top to prevent domain shortcuts, with
  strong `channel_exposure` and `channel_permute` augmentations for stock invariance).
  No real-dust IR labels are used as positives, and none of the held-out or cross-roll
  evaluation frames were touched during mining or training.

FILM-AA (Ivanova, Williamson & Henderson, Eurographics 2023,
[doi:10.1111/cgf.14749](https://doi.org/10.1111/cgf.14749)) supplied the exemplar
shapes. See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for its terms and for
`r4-procedural`, the alternative trained without FILM-AA shapes.

## Evaluation

Every number below is on real scans, scored against human annotation. The scans are
private and are not distributed.

**Validation** set, where the operating point was chosen: 228 annotated regions.
- HP5: 142 regions on 71 frames in 2 rolls (Ilford HP5 Plus scanned with SilverFast).
- Camera-digitized 120 medium-format negatives: 86 regions on 43 frames in 3 rolls.

275 defect components were annotated. Water stains and one undecidable stroke were set
to ignore. The scorer counts the **254** components (61 HP5, 193 camera) that are clear
of region edges and ignored pixels.

| | HP5 recall | HP5 false / MP | Camera recall | Camera false / MP | Eyes (/140) |
|---|---|---|---|---|---|
| **v4** (`r15-ultra`, 3-ch, contrast ≥ 4) | **0.672** | **7.2** | **0.782** | **20.7** | **11 (873 px)** |
| **v3** (`r14-gated`, 3-ch, contrast ≥ 4) | **0.672** | **7.2** | **0.782** | **20.7** | **11 (873 px)** |
| **v2** (`r8-rgb-syn`, 3-ch, contrast ≥ 4) | **0.672** | **7.2** | **0.782** | **20.7** | **11 (873 px)** |
| `r8-rgb-syn` / `r14-gated` / `r15-ultra`, no filter | 0.721 | 10.7 | 0.798 | 27.2 | 16 (1,039 px) |
| **v1** (`r4-mixed`, 1-ch, contrast ≥ 4) | 0.672 | 9.6 | 0.782 | 22.9 | 11 (904 px) |
| `r4-mixed`, no filter | 0.738 | 16.2 | 0.803 | 29.5 | 16 (1,166 px) |
| Difference-of-Gaussians baseline | 0.885 | 889 | 0.446 | 894 | — |

On monochrome inputs (`[I, I, I]` and near-monochrome 3-channel B&W scans), both v4's
and v3's chroma gates are identically `0.0`, so their B&W validation metrics are
bit-identical to v2.

**Colour negative evaluation** on two Kodak Gold 200 RGB+IR rolls (both strictly
excluded from mining and training):
1. **Same-roll held-out (`plustek-color`)**: 11 SilverFast frames, 178.15 MP, 48 defects.
2. **Independent unseen cross-roll (`gold-new24`)**: 17 usable frames from a separate
   Kodak Gold 200 roll captured with RAWmakase Scanner, 277.49 MP, 14 defects.

| Model (contrast ≥ 4) | Size / 18.6 MP CPU | Held-out `plustek-color` rec / fp / fp px | **Unseen cross-roll `gold-new24` rec / fp / fp px** |
|---|---|---|---|
| **v4** (`r15-ultra`, 3-ch) | **8.11 MB / 12.3 s** | **0.938 (45/48) / 15.2 (−82%) / 547.4** | **1.000 (14/14) / 6.4 (−83.5%) / 267.4** |
| v3 (`r14-gated`, 3-ch) | 11.82 MB / 14.8 s | 0.958 (46/48) / 16.0 (−81%) / 568.9 | 1.000 (14/14) / 6.7 (−83%) / 274.7 |
| v2 (`r8-rgb-syn`, 3-ch) | 7.86 MB / 10.5 s | 0.958 (46/48) / 84.6 / 2,749.7 | 1.000 (14/14) / 38.7 / — |
| v1 (`r4-mixed`, 1-ch) | 7.86 MB / — | 0.958 (46/48) / 95.2 / 3,161.4 | 1.000 (14/14) / 47.3 / — |

**Shifted orange-mask stress test** (4 unseen `gold-new24` frames × 3 synthetic
opposite R/B channel shifts `[0.75, 1.25, 1.45]` simulating strongly different C-41
orange masks): **v4 (`r15-ultra`)** scores **`1.000 (12/12)` at `4.2` false/MP**
(`232.4` fp px/MP), matching v3 (`r14-gated`: `1.000 (12/12)` at `4.1` false/MP,
`231.0` fp px/MP).

The filter's effect:
- On **v2 (`r8-rgb-syn`)**, it removes 33% of HP5 false detections (`10.7 → 7.2`) and
  24% of camera ones (`27.2 → 20.7`), for 4.9 and 1.6 points of recall.
- On **v1 (`r4-mixed`)**, it removes 41% of HP5 false detections (`16.2 → 9.6`) and
  22% of camera ones (`29.5 → 22.9`), for 6.6 and 2.1 points of recall.
- Per roll (v1, unfiltered), HP5 recall is 0.83 and 0.68. Camera recall is 0.72–0.94,
  with 11 to 56 false detections per MP. The highest rate is on a roll of backlit
  foliage, whose sky gaps look like dust on a negative.

The validation labels miss faint specks, so "false" overstates false repairs. In a
blinded spot-check, people judged these detections real dust:
- 57% of the HP5 detections scored false;
- 37% of the camera ones;
- 10% of random clean points (2 of 20; 10 more were judged unsure), the control.

For r4-mixed without the filter, that puts true false repairs at about 5–7 per MP on
HP5 and 12–19 on camera scans.

**Locked test** (scored once for **v1** after the operating point was frozen; not
re-run on v2): 36 regions declared before any model saw a test frame, 9 per test roll,
annotated as completely as possible.

| | HP5 recall | HP5 false / MP | Camera recall | Camera false / MP |
|---|---|---|---|---|
| **v1** | 2 of 3 | 9.5 | 0.704 (69/98) | 21.5 |
| r4-mixed, no filter | 2 of 3 | 12.9 | 0.724 | 23.3 |
| Difference-of-Gaussians baseline | 3 of 3 | 541 | 0.653 | 439 |

- **The HP5 test is inconclusive:** its 18 regions hold only 3 defects.
- The camera result rests mostly on one roll (92 of 98 defects, 63 of them found).
- On camera scans v1 finds a little less than on validation, at the same
  false-detection rate.

**Eye guard.** Eyes were marked on all 114 validation frames, and their whites, irises
and catchlights painted (140 regions with painted eye pixels). Counting raw detection
pixels overlapping painted eyes:
- **v2 (`r8-rgb-syn`)** without the filter touches **16 of 140** (1,039 px), mostly
  catchlights; with the contrast filter, **11 of 140** (873 px).
- **v1 (`r4-mixed`)** without the filter touches **16 of 140** (1,166 px); with the
  contrast filter, **11 of 140** (904 px).

**Parity.** `v4`, `v3`, `v2` and `v1` match PyTorch through native ONNX Runtime 1.23.2
within 2.48 × 10⁻⁵ (`v4`), 2.95 × 10⁻⁵ (`v3`), 2.97 × 10⁻⁵ (`v2`) and 2.2 × 10⁻⁵
(`v1`) max abs difference (including a 901 × 1203 real Kodak Gold crop) with 0
threshold flips. On monochrome inputs, `v4`, `v3` and `v2` are bit-identical
(`0.00e+00`) through ONNX Runtime. The contrast filter is bit-identical to the SciPy
reference on full frames, with 0 mask differences.

## Intended use and limits

- **Intended for:** suggesting dust and hair repairs on linear scans of monochrome and
  colour negatives, for a person to preview and confirm. A repair tool should let them
  exclude repairs.
- **Not a silent auto-repair.** In whole frames, small detections outnumber real
  dust: a frame gets far more small repairs than it has real specks. Some are grain
  clumps; the contrast filter drops the faintest. Catchlights and small highlights are
  sometimes detected (see the eye guard).
- **Large soft blobs** without infrared are suggestions only. On a negative they look
  like dense highlights (a lamp's glow). Repairing one, once confirmed, must cover its
  whole halo.
- **HP5 recall of faint specks** is about 0.67 at the default operating point. The
  locked test (v1) can't confirm it.
- **Colour stock diversity:** real colour evaluation covers two independent Kodak Gold
  200 rolls (plus a synthetic shifted-mask stress test). Independent real scans of
  other colour stocks (e.g. Portra, Ektar, Fuji C200) have not yet been benchmarked.
- **Inputs outside the contract** are not supported. That includes positives, gamma-
  encoded or ICC-profiled files, colour-managed exports, and colour negatives run
  through the legacy v1 1-channel model (`r4-mixed`) instead of v4 (`r15-ultra`), v3
  (`r14-gated`) or v2 (`r8-rgb-syn`). `--assume-linear-negative` reads a 16-bit file
  anyway, and its provenance then says `"within_contract": false`.
- **Camera-digitized negatives** were evaluated, but the input contract is written for
  scanner files. A camera RAW must first be turned into linear 16-bit transmission,
  outside this tool.
- **Statistics:** all runs used a single training seed. Validation covers only 2 HP5
  rolls and 3 camera rolls.
