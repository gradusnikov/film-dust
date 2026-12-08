# Model card: `r8-rgb-syn` (v2, RGB + monochrome) & `r4-mixed` (v1)

## What it does

The network finds dust, dirt and hairs on scans of **monochrome and colour film
negatives** from the visible samples alone, without an infrared plane.

- **v2 (`r8-rgb-syn`, recommended):** takes 3-channel linear RGB transmission
  (`scanner-rgb-transmission` v1; monochrome scans replicated to `[I, I, I]`). An
  in-graph log-opponent layer converts RGB to `[L, log R − log G, log B − log G]`,
  keeping monochrome on `[L, 0, 0]`, making opaque dust a pure shift in `L` with flat
  local chroma, and turning a colour negative's orange mask into a constant chroma
  offset.
- **v1 (`r4-mixed`, still supported):** takes 1-channel scanner intensity
  (`scanner-intensity-transmission` v1).

Both output a confidence in 0 to 1 per pixel, at full resolution, and do not repair
anything.

The **default operating point** (v1 and v2) turns confidence into detections:

1. confidence ≥ **0.5**;
2. 8-connected components;
3. keep a component only when its darkest pixel lies at least **4** local grain
   deviations below its background (`min_contrast = 4.0`).

`film-dust predict` applies it by default. `--no-filter` drops step 3.

| | v2 (`r8-rgb-syn`, release `v0.2.0`) | v1 (`r4-mixed`, release `v0.1.0`) |
|---|---|---|
| Architecture | 3-ch U-Net (depth 4, base 16); in-graph log-opponent transform; sigmoid output | 1-ch U-Net (depth 4, base 16); in-graph log transform; sigmoid output |
| Format | ONNX opset 17, 7,862,302 bytes, SHA-256 `902e6c9baf450112b16b7606130d7dfcfe9781e4a2fecf68074a8e2021255ab5` | ONNX opset 17, 7,859,301 bytes, SHA-256 `ab6a11d8ad41a9889600094349875d517b7ce0f80a3fcf8022e3be3076f4030a` |
| Pack | `rawmakase-film-dust-pack` v1; `scanner-rgb-transmission` v1; tiles 512, overlap 64 | `rawmakase-film-dust-pack` v1; `scanner-intensity-transmission` v1; tiles 512, overlap 64 |
| Runtime | ONNX Runtime 1.23.2, CPU | ONNX Runtime 1.23.2, CPU |
| Training | Warm-started from `r4-mixed` (log-luma channel copied, chroma zeroed), 3,500 steps (`best.pt`), balanced 4 × 2,000 mono + colour synthetic pairs (scanner + camera scales, 70% FILM-AA shapes), `channel_exposure`, `chroma_dropout`, `channel_permute`; macro-dice selected with per-set guards | 8,000 steps, seed 0, 2 × 2,000 mono synthetic pairs (scanner + camera scales, 70% FILM-AA shapes) |

## Training data

The training data was synthetic pairs and nothing else. Each pair started from a clean
linear scene: developed RAW crops, or a procedural one. That scene went through a
negative's characteristic curve with calibrated film grain. Defects were then drawn on
one branch of the pair: dust and hair families at FILM-AA's annotated densities, sizes
in mm, and partly defocused. No real scan with its real dust was trained on.

FILM-AA (Ivanova, Williamson & Henderson, Eurographics 2023,
[doi:10.1111/cgf.14749](https://doi.org/10.1111/cgf.14749)) supplied the exemplar
shapes. See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for its terms and for
`r4-procedural`, the alternative trained without FILM-AA shapes.

## Evaluation

Every number below is on real scans, scored against human annotation. The scans are
private and are not distributed.

**Validation** set, where the operating point was chosen: 228 annotated regions.
- HP5: 142 regions on 71 frames in 2 rolls (Ilford HP5 Plus scanned with SilverFast).
- Camera-digitized negatives: 86 regions on 43 frames in 3 rolls.

275 defect components were annotated. Water stains and one undecidable stroke were set
to ignore. The scorer counts the **254** components (61 HP5, 193 camera) that are clear
of region edges and ignored pixels.

| | HP5 recall | HP5 false / MP | Camera recall | Camera false / MP | Eyes (/140) |
|---|---|---|---|---|---|
| **v2** (`r8-rgb-syn`, 3-ch, contrast ≥ 4) | **0.672** | **7.2** | **0.782** | **20.7** | **11 (873 px)** |
| `r8-rgb-syn`, no filter | 0.721 | 10.7 | 0.798 | 27.2 | 16 (1,039 px) |
| **v1** (`r4-mixed`, 1-ch, contrast ≥ 4) | 0.672 | 9.6 | 0.782 | 22.9 | 11 (904 px) |
| `r4-mixed`, no filter | 0.738 | 16.2 | 0.803 | 29.5 | 16 (1,166 px) |
| Difference-of-Gaussians baseline | 0.885 | 889 | 0.446 | 894 | — |

**Exploratory colour check** (11 zero-shot held-out Kodak Gold 200 IR-labelled frames,
178.15 MP, 48 defects, same roll — not yet an independent multi-stock generalization
claim):

| Model (contrast ≥ 4) | Comp. recall | False comps / MP | FP px / MP |
|---|---|---|---|
| **v2** (`r8-rgb-syn`, 3-ch) | 0.958 (46/48) | **84.6** | **2,749.7** |
| v1 (`r4-mixed`, 1-ch) | 0.958 (46/48) | 95.2 | 3,161.4 |

The filter's effect:
- It removes about 40% of HP5 false detections and 22% of camera ones, for 6.6 and 2
  points of recall.
- Per roll, HP5 recall is 0.83 and 0.68 without the filter. Camera recall is 0.72–0.94,
  with 11 to 56 false detections per MP. The highest rate is on a roll of backlit
  foliage, whose sky gaps look like dust on a negative.

The validation labels miss faint specks, so "false" overstates false repairs. In a
blinded spot-check, people judged these detections real dust:
- 57% of the HP5 detections scored false;
- 37% of the camera ones;
- 10% of random clean points (2 of 20; 10 more were judged unsure), the control.

For r4-mixed without the filter, that puts true false repairs at about 5–7 per MP on
HP5 and 12–19 on camera scans.

**Locked test** (scored once, after the operating point was frozen): 36 regions
declared before any model saw a test frame, 9 per test roll, annotated as completely
as possible.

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
and catchlights painted. Of the regions with eye pixels:
- r4-mixed without the filter touches **15 of 135** (1,995 px), mostly catchlights;
- with the v1 filter, **11 of 135** (1,707 px).

- **Parity.** Both `v1` and `v2` match PyTorch through native ONNX Runtime within
  3.0 × 10⁻⁵ max abs difference and 0 threshold flips (including a 901 × 1203 real
  Kodak Gold crop for `v2`). The contrast filter is bit-identical to the SciPy
  reference on full frames, with 0 mask differences.

## Intended use and limits

- **Intended for:** suggesting dust and hair repairs on linear scans of monochrome
  negatives, for a person to preview and confirm. A repair tool should let them
  exclude repairs.
- **Not a silent auto-repair.** In whole frames, small detections outnumber real
  dust: a frame gets far more small repairs than it has real specks. Some are grain
  clumps; the contrast filter drops the faintest. Catchlights and small highlights are
  sometimes detected (see the eye guard).
- **Large soft blobs** without infrared are suggestions only. On a negative they look
  like dense highlights (a lamp's glow). Repairing one, once confirmed, must cover its
  whole halo.
- **HP5 recall of faint specks** is about 0.67 at the v1 operating point. The locked
  test can't confirm it.
- **Inputs outside the contract** are not supported. That includes positives, gamma-
  encoded or ICC-profiled files, colour-managed exports, and colour negatives taken
  through their orange mask as if monochrome. `--assume-linear-negative` reads a
  16-bit file anyway, and its provenance then says `"within_contract": false`.
- **Camera-digitized negatives** were evaluated, but the input contract is written for
  scanner files. A camera RAW must first be turned into linear 16-bit transmission,
  outside this tool.
- **Statistics:** all runs used a single training seed. Validation covers only 2 HP5
  rolls and 3 camera rolls.
