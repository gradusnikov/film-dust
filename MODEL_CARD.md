# Film dust detection · r35-balanced-v8

## What it does

The network finds dust, dirt, hairs, and long film-transport scratches on scans of
**monochrome and colour film negatives** from the visible samples alone, without an
infrared plane.

## v8 · r35-balanced-v8

Download the [GitHub release](https://github.com/gradusnikov/film-dust/releases/tag/v0.8.0)
or the [Hugging Face pack](https://huggingface.co/wgradkowski/film-dust/tree/v0.8.0).
The release contains one ONNX network (opset 17, 12,251,351 bytes).
Its SHA-256 is `cc800dc64b43312a8f31e89368c708805136e2b28443da5add10ab5d4a4581d2`.

v8 keeps the v7 encoder, monochrome decoder and input contract. It averages the
colour decoder weights of two fine-tunes (600 and 800 updates) in equal parts.
Training used 36 colour negatives and 64 Plustek RGB/IR scans, synthetic defects,
difficult clean examples, teacher predictions and manual corrections on half a
frame. The model accepts linear RGB transmission, including monochrome replicated
across three channels. It uses 512 px tiles with 64 px overlap.

### Results in film-dedust

These comparisons use sensitivity 50, mask-aware contrast filtering and 2 px
dilation. The standalone `film-dust predict` settings below differ.

| Colour evaluation | v7 matches | v8 matches | v7 regions without IR support | v8 regions without IR support |
|---|---:|---:|---:|---:|
| 11 reserved Plustek frames | 47/48 | 47/48 | 10,666 | 8,893 |
| 17 additional Kodak Gold frames | 14/14 | 14/14 | 7,671 | 5,972 |
| 132 sampled tiles from 11 other colour negatives | 286/1,230 | 247/1,230 | 33 | 16 |

Both models covered every Plustek reference pixel. A merged detection counts
only once under one-to-one matching. The number of presumed-clean pixels marked
fell from 1,058,357 to 815,905. On the sampled tiles, v8 missed more small
defects. Consider [v7](https://github.com/gradusnikov/film-dust/releases/tag/v0.7.0)
if finding those matters more than reducing manual cleanup.

IR masks are imperfect references. Some unsupported regions may be real dust.
These limited comparisons include model selection data and scans from related
rolls. Performance may vary across scanners and film stocks. Blind review of
masks and corrected crops favoured v8, though repairs could still clip fine lines
or grass tips. Inspect the mask before applying repairs.

On three dusty monochrome scans and their three cleaned rescans, all six v8
masks matched v7 byte for byte. Both found 2,135 of 3,034 labelled defects.

## Earlier models

- **v7 (`r26-dual-v7`):** takes 3-channel linear RGB transmission
  (`scanner-rgb-transmission` v1; monochrome scans replicated to `[I, I, I]`). Uses a
  **12.25 MB** `DustUNetDualR23` dual-decoder architecture:
  1. **Colour branch (`gate = 1`):** freezes the entire v2 encoder and v5 (`r17-ultra`)
     dilated colour refiner, guaranteeing **`0.00e+00` bit-identical** output to v5/v6
     on all colour negatives.
  2. **Precision-hardened monochrome branch (`gate = 0`):** extends v6's monochrome
     decoder with two anisotropic directional `StripCtx` blocks (`1×15`, `15×1`,
     `1×9 d=2`, `9×1 d=2`, `+124k` params, 100% ONNX `ALLOWED_OPS`) at `1/16` and `1/4`
     scale, trained across three stages: (a) synthetic long transport & bipolar emulsion
     scratches (`r23`), (b) synthetic `26–136 px` solid flakes, fibrous lint wads &
     hairy dust balls (`r24`), and (c) precision hardening (`r26`) with **1,154
     verified monochrome hard-negative crops** mined from 64 hardware-IR-verified scans
     + 10 clean B&W frames and `0.60 × KD` toward v6 outside injected defects.
  Compared to v6 on real 35mm B&W scans, v7 jumps **16× on long transport scratches**
  (`Frame-0055`: `3.3% → 52.5%` under `v1_filter`, `58.3%` raw), fixes **giant
  `80–145 px` fibrous lint wads & hairy dust balls** (`0% → 93–98%` solid masks on
  `Frame-0038`), cuts held-out Tri-X / Rollei / Kentmere `v1_filter` false positives
  by **−19%** (`10.1 → 8.2 fp/MP`, clean-pass `13.2 → 11.4`), lowers HP5 false
  positives (`9.4 → 8.0 fp/MP` at identical `0.672` recall), and sets a new best on
  **Eye Guard (`8 / 140` eyes, `814 px`)**. Trade-off: 120 medium-format `camera-bw`
  recall shifts from `0.772` to `0.622` while cutting `camera-bw` false positives by
  **−21%** (`26.5 → 20.9 fp/MP`); v6 (`v0.6.0`) remains available if you shoot mostly
  120 medium-format camera-scanned B&W.
- **v6 (`r22-dual`):** earlier 11.75 MB `DustUNetDualR21` architecture; strong on 120
  camera-BW (`0.772`) and small 35mm B&W dust, but misses long transport scratches and
  giant `> 30 px` fibrous lint clumps.
- **v5 (`r17-ultra`):** earlier 8.11 MB `DustUNetUltra` architecture (frozen v2 base +
  61k-param chroma-gated colour refiner); bit-identical to v2 on monochrome and to v6 on
  colour negatives.
- **v4 (`r15-ultra`) & v3 (`r14-gated`, superseded):** earlier chroma-gated colour
  refiners (`8.11 MB` / `11.82 MB`) trained on `IR < 0.92` hard negatives with
  `opacity ≥ 0.35`, which suppressed semi-transparent sky dust (`15–38%` darkening).
- **v2 (`r8-rgb-syn`):** takes 3-channel linear RGB transmission with an in-graph
  log-opponent layer `[L, log R − log G, log B − log G]`.
- **v1 (`r4-mixed`, still supported):** takes 1-channel scanner intensity
  (`scanner-intensity-transmission` v1).

All versions output a confidence in 0 to 1 per pixel, at full resolution, and do not
repair anything.

## Visual examples (`v7` / `r26-dual-v7`)

![Long transport scratch detection and healing: v6 vs v7](docs/images/v7-scratch-showcase.jpg)

![Giant fibrous lint-wad and hairy dust-ball masking in v7](docs/images/v7-clump-showcase.jpg)

Held-out real 35mm scans (never seen during training) showing inverted positive input,
predicted dust probability mask, and `conf ≥ 0.5` detection overlay:

![Held-out 35mm B&W dust detection showcase](docs/images/bw-showcase.jpg)

![Held-out 35mm colour dust detection showcase](docs/images/color-showcase.jpg)

The **default operating point** (v1–v8) turns confidence into detections:

1. confidence ≥ **0.5**;
2. 8-connected components;
3. keep a component only when its darkest pixel lies at least **4** local grain
   deviations below its background (`min_contrast = 4.0`).

`film-dust predict` applies it by default. `--no-filter` drops step 3.

| | v7 (`r26-dual-v7`, release `v0.7.0`) | v6 (`r22-dual`, release `v0.6.0`) | v5 (`r17-ultra`, release `v0.5.0`) | v2 (`r8-rgb-syn`, release `v0.2.0`) |
|---|---|---|---|---|
| Architecture | Frozen v2 encoder + frozen v5 colour branch + mono decoder with `BottleneckCtx` + anisotropic `StripCtx` at 1/16 & 1/4 scale (3.06M params) | Frozen v2 encoder + frozen v5 colour branch + chroma-gated warm-started mono decoder & `BottleneckCtx` (2.94M params) | Frozen v2 base + ultra-slim chroma-gated dilated colour refiner (2.03M params, +61k) | 3-ch U-Net (depth 4, base 16, 1.97M params); in-graph log-opponent transform |
| Format | ONNX opset 17, 12,251,303 bytes, SHA-256 `4bb75c8d6f8b19f266e66a484004aa460e938288c5830bb6a023967cbb7fd283` | ONNX opset 17, 11,751,658 bytes, SHA-256 `081e84ffe63224a50e9b8418e154e9d9c14aad9001b2e23d1b041e0898d0f5d9` | ONNX opset 17, 8,113,899 bytes, SHA-256 `0f4eabb0bee038a517cdc9c07e57e6ed97db00f861377302619b46abdaf3ce2c` | ONNX opset 17, 7,862,302 bytes, SHA-256 `902e6c9baf450112b16b7606130d7dfcfe9781e4a2fecf68074a8e2021255ab5` |
| Pack | `rawmakase-film-dust-pack` v1; `scanner-rgb-transmission` v1; tiles 512, overlap 64 | `rawmakase-film-dust-pack` v1; `scanner-rgb-transmission` v1; tiles 512, overlap 64 | `rawmakase-film-dust-pack` v1; `scanner-rgb-transmission` v1; tiles 512, overlap 64 | `rawmakase-film-dust-pack` v1; `scanner-rgb-transmission` v1; tiles 512, overlap 64 |
| Distribution | [Hugging Face (`wgradkowski/film-dust`)](https://huggingface.co/wgradkowski/film-dust/tree/v0.7.0) & [GitHub `v0.7.0`](https://github.com/gradusnikov/film-dust/releases/tag/v0.7.0) | [GitHub `v0.6.0`](https://github.com/gradusnikov/film-dust/releases/tag/v0.6.0) & HF tag `v0.6.0` | [GitHub `v0.5.0`](https://github.com/gradusnikov/film-dust/releases/tag/v0.5.0) & HF tag `v0.5.0` | [GitHub `v0.2.0`](https://github.com/gradusnikov/film-dust/releases/tag/v0.2.0) & HF tag `v0.2.0` |
| Runtime | ONNX Runtime 1.23.2+, CPU (~13–21 s on 18.6 MP scan) | ONNX Runtime 1.23.2, CPU (18.4 s / 841 MB RSS on 18.6 MP scan) | ONNX Runtime 1.23.2, CPU (10.9–12.3 s / 700–748 MB RSS on 18.6 MP scan) | ONNX Runtime 1.23.2, CPU (10.5 s / 731 MB RSS on 18.6 MP scan) |
| Training | Frozen v5 colour branch; 3-stage mono refinement from v6 (`r23` transport/bipolar scratches → `r24` 26–136 px solid/fibrous/hairy clumps → `r26` 500-step precision hardening with 1,154 IR/clean-B&W mined hard negatives + `0.60` v6 KD) | Frozen v5 colour branch; mono decoder trained 2,000 steps (`384²`, `lr=2e-4`, bf16) on 50% real B&W blower pairs + 50% synth mono replay + `v2` KD (`0.30`) & L2 anchor | Frozen v2 base; 2,500 steps (`256²`) + 1,500 steps (`384²`, `lr=3e-4`) on 55% synth colour + 45% cleaned Kodak Gold hard negatives + 28% long curved hairs | Warm-started from `r4-mixed`, 3,500 steps (`best.pt`), balanced 4 × 2,000 mono + colour synthetic pairs |

## Training data

- **v1 (`r4-mixed`) and v2 (`r8-rgb-syn`)** were trained exclusively on synthetic pairs:
  clean linear scenes (developed RAW crops or procedural) passed through a negative's
  characteristic curve with calibrated film grain, with dust and hair drawn on one
  branch at FILM-AA's annotated densities, sizes in mm, and partial defocus.
- **v6 (`r22-dual`)** keeps v5's colour branch 100% frozen and trains a dedicated
  monochrome decoder on **10 real 16-bit grayscale B&W clean-vs-dusted blower pairs**
  (sub-pixel affine registered to `0.01–0.19 px`, covering **Kodak Tri-X 400**,
  **Rollei Retro 400S**, and **Kentmere Pan 200**; 19,608 real defects; 1 pair per stock
  strictly held out with 3,034 defects) combined 50/50 with synthetic monochrome scanner
  and camera pairs + pure-clean silver grain and highlight crops. Soft outer dust
  feathers (`att < 0.45 × peak_att`) and persistent static specks present in both passes
  are masked to `LABEL_IGNORE`, and `v2` knowledge distillation (`0.30`) + gentle L2
  decoder weight anchoring (`2e-3`) preserve untouched HP5 and 120 camera-BW behaviour.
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
| **v7** (`r26-dual-v7`, 3-ch, contrast ≥ 4) | **0.672** | **8.0** | 0.622 | **20.9** | **8 (814 px)** |
| `r26-dual-v7`, no filter | 0.738 | 17.0 | 0.627 | 36.5 | **8 (855 px)** |
| **v6** (`r22-dual`, 3-ch, contrast ≥ 4) | **0.672** | 9.4 | 0.772 | 26.5 | 10 (828 px) |
| `r22-dual`, no filter | **0.770** | 15.9 | 0.788 | 38.0 | **16 (941 px)** |
| **v5** (`r17-ultra`, 3-ch, contrast ≥ 4) | **0.672** | **7.2** | **0.782** | **20.7** | 11 (873 px) |
| **v4 / v3 / v2** (`r15-ultra` / `r14-gated` / `r8-rgb-syn`) | **0.672** | **7.2** | **0.782** | **20.7** | 11 (873 px) |
| `r8-rgb-syn` … `r17-ultra`, no filter | 0.721 | 10.7 | 0.798 | 27.2 | 16 (1,039 px) |
| **v1** (`r4-mixed`, 1-ch, contrast ≥ 4) | 0.672 | 9.6 | 0.782 | 22.9 | 11 (904 px) |
| `r4-mixed`, no filter | 0.738 | 16.2 | 0.803 | 29.5 | 16 (1,166 px) |
| Difference-of-Gaussians baseline | 0.885 | 889 | 0.446 | 894 | — |

**Held-out 35mm B&W blower-pair evaluation** (3 strictly held-out pairs, 1 unseen pair
per stock, 3,034 real SNR-verified defects; never seen during training or mining):

| Held-out B&W stock | Mode | `v5` (`r17-ultra` / `v2`) rec (`clear ≥ 35%`) / fp/MP | **`v6` (`r22-dual`) rec (`clear ≥ 35%`) / fp/MP** |
|---|---|---|---|
| **Kodak Tri-X 400** (451 def) | unfiltered | `0.621 (0.733)` / `9.5` | **`0.674 (0.794)`** / `14.0` |
| **Rollei Retro 400S** (1,186 def) | unfiltered | `0.728 (0.814)` / `35.0` (`39.9` clean) | **`0.764 (0.853)`** / **`32.5` (`35.8` clean)** |
| **Rollei Retro 400S** (1,186 def) | `v1_filter` (`c ≥ 4`) | `0.642 (0.723)` / `27.7` (`36.2` clean) | **`0.652 (0.735)`** / **`23.4` (`27.9` clean, −23%)** |
| **Kentmere Pan 200** (1,397 def) | unfiltered | `0.750 (0.831)` / `7.3` | **`0.795 (0.875)`** / `13.9` |
| **Total (3 stocks, 3,034 def)** | unfiltered | `0.722 (0.810)` / `17.2` | **`0.765 (0.855)`** (`+130` def) / `20.1` |
| **Total (3 stocks, 3,034 def)** | `v1_filter` (`c ≥ 4`) | `0.533 (0.599)` / `11.1` (`15.6` clean) | **`0.541 (0.609)`** / **`10.1` (`13.2` clean)** |

*(Note: on chunky-grain 35mm B&W stocks and large `≥ 100 px` dust blobs, the fixed
`15 × 15` median / `min_contrast = 4.0` `v1_filter` drops ~30–40% of real defects that
the neural network already detected at `conf = 1.00`; lowering `min_contrast` to `2.5–3.0`
or using `--no-filter` recovers them.)*

On colour negatives, v6's chroma gate routes 100% through v5's frozen colour refiner
(`0.00e+00` bit-identical through ONNX Runtime).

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
| **v6** (`r22-dual`, 3-ch) | **11.75 MB / 18.4 s** | **0.958 (46/48) / 60.8 (−28%) / 1,645 (−40%)** *(0.00e+00 vs v5)* | **1.000 (14/14) / 27.2 (−30%) / 733** *(0.00e+00 vs v5)* | **Bit-identical to v5 on colour + upgraded real-B&W decoder** |
| **v5** (`r17-ultra`, 3-ch) | **8.11 MB / 10.9–12.3 s** | **0.958 (46/48) / 60.8 (−28%) / 1,645 (−40%)** *(unfiltered `47/48`)* | **1.000 (14/14) / 27.2 (−30%) / 733** | **Full faint-dust recall (`0.996+` down to 15% dark); unbroken 180 px U-hair (`1.000`)** |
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

**Parity.** `v6`, `v5`, `v4`, `v3`, `v2` and `v1` match PyTorch through native ONNX
Runtime 1.23.2 within 2.71 × 10⁻⁵ (`v6`/`v5`), 2.48 × 10⁻⁵ (`v4`), 2.95 × 10⁻⁵ (`v3`),
2.97 × 10⁻⁵ (`v2`) and 2.2 × 10⁻⁵ (`v1`) max abs difference (including a 901 × 1203
real Kodak Gold crop) with 0 threshold flips. Through ONNX Runtime, `v6` is bit-identical
(`0.00e+00`) to `v5` on colour negatives, and `v5`–`v2` are bit-identical on monochrome
inputs. The contrast filter is bit-identical to the SciPy reference on full frames, with
0 mask differences.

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
