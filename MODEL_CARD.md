# Model card: `r17-ultra` (v5, recommended), `r15-ultra` (v4), `r14-gated` (v3), `r8-rgb-syn` (v2) & `r4-mixed` (v1)

## What it does

The network finds dust, dirt and hairs on scans of **monochrome and colour film
negatives** from the visible samples alone, without an infrared plane.

- **v5 (`r17-ultra`, recommended):** takes 3-channel linear RGB transmission
  (`scanner-rgb-transmission` v1; monochrome scans replicated to `[I, I, I]`). Uses the
  same ultra-slim **8.11 MB** `DustUNetUltra` architecture as v4 (frozen v2 `r8-rgb-syn`
  1.97M-param base + **61k-param** chroma-gated dilated colour refiner, `~1.17×` v2 CPU
  latency), fixing two failure modes discovered in v3/v4:
  1. **Faint / semi-transparent sky dust recall:** trained on cleaned hard negatives
     (`IR < 0.97` dilated 5 px ignore mask + smooth-background achromatic faint-dust
     protection) with full-range `0.12–1.0` dust opacity and small pinprick speck
     compositing, restoring `0.996–1.000` confidence down to 15% darkening (where v3/v4
     had an opacity cliff at ~35–40% caused by IR-blind-spot label contamination).
  2. **Unbroken long curved hairs:** trained at **384 × 384** crop resolution (so the
     `d = 8` dilated context operates inside the `24 × 24` bottleneck) with 28% long
     curved Bezier hairs (`70–290 px` long, `1.5–5.5 px` wide), eliminating the middle
     confidence drop that split long curved hairs into two halves in v2–v4.
  Its in-graph `16 × 16` max-pooled chroma gate keeps monochrome and near-monochrome
  3-channel B&W scans **bit-identical** to v2 (`0.00e+00` diff, zero B&W regression)
  while cutting colour negative false positives by **28%–30%** (**−40%** false pixels,
  **−59%** on shifted orange masks) with full faint-dust recall.
- **v4 (`r15-ultra`) & v3 (`r14-gated`, superseded):** earlier chroma-gated colour
  refiners (`8.11 MB` / `11.82 MB`) trained on `IR < 0.92` hard negatives with
  `opacity ≥ 0.35`, which suppressed semi-transparent sky dust (`15–38%` darkening).
- **v2 (`r8-rgb-syn`):** takes 3-channel linear RGB transmission with an in-graph
  log-opponent layer `[L, log R − log G, log B − log G]`.
- **v1 (`r4-mixed`, still supported):** takes 1-channel scanner intensity
  (`scanner-intensity-transmission` v1).

All five output a confidence in 0 to 1 per pixel, at full resolution, and do not
repair anything.

The **default operating point** (v1–v5) turns confidence into detections:

1. confidence ≥ **0.5**;
2. 8-connected components;
3. keep a component only when its darkest pixel lies at least **4** local grain
   deviations below its background (`min_contrast = 4.0`).

`film-dust predict` applies it by default. `--no-filter` drops step 3.

| | v5 (`r17-ultra`, release `v0.5.0`, recommended) | v4 (`r15-ultra`, release `v0.4.0`) | v2 (`r8-rgb-syn`, release `v0.2.0`) | v1 (`r4-mixed`, release `v0.1.0`) |
|---|---|---|---|---|
| Architecture | Frozen v2 base + ultra-slim chroma-gated dilated colour refiner (2.03M params, +61k) | Same `DustUNetUltra` architecture (2.03M params, +61k) | 3-ch U-Net (depth 4, base 16, 1.97M params); in-graph log-opponent transform | 1-ch U-Net (depth 4, base 16); in-graph log transform |
| Format | ONNX opset 17, 8,113,899 bytes, SHA-256 `0f4eabb0bee038a517cdc9c07e57e6ed97db00f861377302619b46abdaf3ce2c` | ONNX opset 17, 8,113,899 bytes, SHA-256 `6bb66957445bd1f296def878057267672c2332b63e013974bf7f0927e6a5a073` | ONNX opset 17, 7,862,302 bytes, SHA-256 `902e6c9baf450112b16b7606130d7dfcfe9781e4a2fecf68074a8e2021255ab5` | ONNX opset 17, 7,859,301 bytes, SHA-256 `ab6a11d8ad41a9889600094349875d517b7ce0f80a3fcf8022e3be3076f4030a` |
| Pack | `rawmakase-film-dust-pack` v1; `scanner-rgb-transmission` v1; tiles 512, overlap 64 | `rawmakase-film-dust-pack` v1; `scanner-rgb-transmission` v1; tiles 512, overlap 64 | `rawmakase-film-dust-pack` v1; `scanner-rgb-transmission` v1; tiles 512, overlap 64 | `rawmakase-film-dust-pack` v1; `scanner-intensity-transmission` v1; tiles 512, overlap 64 |
| Distribution | [Hugging Face (`wgradkowski/film-dust`)](https://huggingface.co/wgradkowski/film-dust) & [GitHub `v0.5.0`](https://github.com/gradusnikov/film-dust/releases/tag/v0.5.0) | [GitHub `v0.4.0`](https://github.com/gradusnikov/film-dust/releases/tag/v0.4.0) & HF tag `v0.4.0` | [GitHub `v0.2.0`](https://github.com/gradusnikov/film-dust/releases/tag/v0.2.0) & HF tag `v0.2.0` | [GitHub `v0.1.0`](https://github.com/gradusnikov/film-dust/releases/tag/v0.1.0) |
| Runtime | ONNX Runtime 1.23.2, CPU (~1.17× v2 latency; 12.3 s / 748 MB RSS on 18.6 MP scan) | ONNX Runtime 1.23.2, CPU (~1.17× v2 latency; 12.3 s on 18.6 MP scan) | ONNX Runtime 1.23.2, CPU (10.5 s / 731 MB RSS on 18.6 MP scan) | ONNX Runtime 1.23.2, CPU |
| Training | Frozen v2 base; 2,500 steps (`256²`) + 1,500 steps (`384²`, `lr=3e-4`) on 55% synthetic colour + 45% cleaned real Kodak Gold hard negatives (1,769 crops, `IR < 0.97` dilated 5 px + smooth achromatic faint-dust protection, 65% `0.12–1.0` opacity + small speck compositing, 28% long curved Bezier hairs `70–290 px × 1.5–5.5 px`), `channel_exposure`, `channel_permute` | Frozen v2 base; 2,500 steps (`256²`, `lr=6e-4`) on `IR < 0.92` hard negatives (`opacity 0.35–1.0`) | Warm-started from `r4-mixed`, 3,500 steps (`best.pt`), balanced 4 × 2,000 mono + colour synthetic pairs (70% FILM-AA shapes), `channel_exposure`, `chroma_dropout`, `channel_permute` | 8,000 steps, seed 0, 2 × 2,000 mono synthetic pairs (scanner + camera scales, 70% FILM-AA shapes) |

## Training data

- **v1 (`r4-mixed`) and v2 (`r8-rgb-syn`)** were trained exclusively on synthetic pairs:
  clean linear scenes (developed RAW crops or procedural) passed through a negative's
  characteristic curve with calibrated film grain, with dust and hair drawn on one
  branch at FILM-AA's annotated densities, sizes in mm, and partial defocus.
- **v5 (`r17-ultra`)** freezes the synthetic-only v2 base and trains its 61k-param
  chroma-gated colour refiner at 384 × 384 on a 55/45 mix of synthetic colour pairs
  (with 20% small clipped highlights) and 1,769 cleaned IR-verified real hard-negative
  crops mined from 64 training Kodak Gold 200 RGB+IR scans. To avoid the IR blind spot
  that caused v3/v4 to suppress faint sky dust, any pixel with `IR < 0.97` (dilated
  5 px) or any isolated smooth-background achromatic dark drop (`≥ 6%` across all 3
  channels) is masked to ignore; 65% of real crops have full-range `0.12–1.0` opacity
  FILM-AA + small pinprick dust composited, and 28% of all samples include long curved
  Bezier hairs (`70–290 px`, `1.5–5.5 px` wide), with strong `channel_exposure` and
  `channel_permute` augmentations. No real-dust IR labels are used as positives, and
  none of the held-out, cross-roll, or `rawmakase-test` frames were touched during
  mining or training.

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
| **v5** (`r17-ultra`, 3-ch, contrast ≥ 4) | **0.672** | **7.2** | **0.782** | **20.7** | **11 (873 px)** |
| **v4 / v3 / v2** (`r15-ultra` / `r14-gated` / `r8-rgb-syn`) | **0.672** | **7.2** | **0.782** | **20.7** | **11 (873 px)** |
| `r8-rgb-syn` … `r17-ultra`, no filter | 0.721 | 10.7 | 0.798 | 27.2 | 16 (1,039 px) |
| **v1** (`r4-mixed`, 1-ch, contrast ≥ 4) | 0.672 | 9.6 | 0.782 | 22.9 | 11 (904 px) |
| `r4-mixed`, no filter | 0.738 | 16.2 | 0.803 | 29.5 | 16 (1,166 px) |
| Difference-of-Gaussians baseline | 0.885 | 889 | 0.446 | 894 | — |

On monochrome inputs (`[I, I, I]` and near-monochrome 3-channel B&W scans), v5's
chroma gate is identically `0.0`, so its B&W validation metrics are bit-identical to
v2.

**Colour negative evaluation** on two Kodak Gold 200 RGB+IR rolls (both strictly
excluded from mining and training):
1. **Same-roll held-out (`plustek-color`)**: 11 SilverFast frames, 178.15 MP, 48 defects.
2. **Independent unseen cross-roll (`gold-new24`)**: 17 usable frames from a separate
   Kodak Gold 200 roll captured with RAWmakase Scanner, 277.49 MP, 14 defects.

*(Note: strict IR ground truth only marks opaque defects with `min/bg ≤ 0.37`; many
real semi-transparent sky dust specks with `15–38%` darkening fall below the IR
threshold and are counted as "false positives" by strict IR scoring. v3/v4 suppressed
those faint specks; v5 preserves full faint-dust recall and unbroken long curved hairs
while still cutting true scene/chromatic false positives by 28%–30% and false pixels by
40%.)*

| Model (contrast ≥ 4) | Size / 18.6 MP CPU | Held-out `plustek-color` rec / fp / fp px | **Unseen cross-roll `gold-new24` rec / fp / fp px** | Faint sky dust & long hair |
|---|---|---|---|---|
| **v5** (`r17-ultra`, 3-ch) | **8.11 MB / 12.3 s** | **0.958 (46/48) / 60.8 (−28%) / 1,645 (−40%)** *(unfiltered `47/48`)* | **1.000 (14/14) / 27.2 (−30%) / 733** | **Full faint-dust recall (`0.996+` down to 15% dark); unbroken 180 px U-hair (`1.000`)** |
| v4 (`r15-ultra`, 3-ch, superseded) | 8.11 MB / 12.3 s | 0.938 (45/48) / 15.2 / 547 | 1.000 (14/14) / 6.4 / 267 | Suppressed faint sky dust (`ratio 0.60–0.85 → 0.000`); split long hair |
| v3 (`r14-gated`, 3-ch, superseded) | 11.82 MB / 14.8 s | 0.958 (46/48) / 16.0 / 569 | 1.000 (14/14) / 6.7 / 275 | Suppressed faint sky dust; split long hair |
| v2 (`r8-rgb-syn`, 3-ch) | 7.86 MB / 10.5 s | 0.958 (46/48) / 84.6 / 2,750 | 1.000 (14/14) / 38.7 / — | Full faint-dust recall; split long hair (`0.014` gap) |
| v1 (`r4-mixed`, 1-ch) | 7.86 MB / — | 0.958 (46/48) / 95.2 / 3,161 | 1.000 (14/14) / 47.3 / — | — |

**Shifted orange-mask stress test** (4 unseen `gold-new24` frames × 3 synthetic
opposite R/B channel shifts `[0.75, 1.25, 1.45]` simulating strongly different C-41
orange masks): **v5 (`r17-ultra`)** scores **`1.000 (12/12)` at `23.4` false/MP**
(`657.3` fp px/MP), a **−59% reduction** vs v2 (`57.6` false/MP).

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

**Parity.** `v5`, `v4`, `v3`, `v2` and `v1` match PyTorch through native ONNX Runtime
1.23.2 within 2.71 × 10⁻⁵ (`v5`), 2.48 × 10⁻⁵ (`v4`), 2.95 × 10⁻⁵ (`v3`),
2.97 × 10⁻⁵ (`v2`) and 2.2 × 10⁻⁵ (`v1`) max abs difference (including a 901 × 1203
real Kodak Gold crop) with 0 threshold flips. On monochrome inputs, `v5`, `v4`, `v3`
and `v2` are bit-identical (`0.00e+00`) through ONNX Runtime. The contrast filter is
bit-identical to the SciPy reference on full frames, with 0 mask differences.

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
  through the legacy v1 1-channel model (`r4-mixed`) instead of v5 (`r17-ultra`) or v2
  (`r8-rgb-syn`). `--assume-linear-negative` reads a 16-bit file anyway, and its
  provenance then says `"within_contract": false`.
- **Camera-digitized negatives** were evaluated, but the input contract is written for
  scanner files. A camera RAW must first be turned into linear 16-bit transmission,
  outside this tool.
- **Statistics:** all runs used a single training seed. Validation covers only 2 HP5
  rolls and 3 camera rolls.
