# Model card: `film-dust-unet` 0.4.0-mixed (`r4-mixed`), operating point v1

## What it does

The network finds dust, dirt and hairs on scans of **monochrome film negatives**. It
works from the visible samples alone, without an infrared plane: traditional silver
black-and-white film blocks infrared just as dust does. Its input is scanner intensity
of the negative's linear transmission ([input contract](README.md#input-contract)).
Its output is a confidence in 0 to 1 per pixel, at full resolution. It does not repair
anything.

The **v1 operating point** turns confidence into detections:

1. confidence ≥ **0.5**;
2. 8-connected components;
3. keep a component only when its darkest pixel lies at least **4** local grain
   deviations below its background (`min_contrast = 4.0`).

`film-dust predict` applies it by default. `--no-filter` drops step 3.

| | |
|---|---|
| Architecture | U-Net, depth 4, base width 16; a fixed log of the transmission is the graph's first step; sigmoid output |
| Format | ONNX opset 17, 7,859,301 bytes, SHA-256 `ab6a11d8ad41a9889600094349875d517b7ce0f80a3fcf8022e3be3076f4030a` |
| Pack | `rawmakase-film-dust-pack` v1; preprocessing `scanner-intensity-transmission` v1; tiles 512, overlap 64 |
| Runtime | ONNX Runtime 1.23.2, CPU |
| Training | 8,000 steps, seed 0, on 2 × 2,000 synthetic pairs (scanner-scale and camera-scale), 70% of defect shapes cut from FILM-AA's annotated dust, dirt and hair, the rest procedural; selected by dice on synthetic validation sets |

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

| | HP5 recall | HP5 false / MP | Camera recall | Camera false / MP |
|---|---|---|---|---|
| **v1** (r4-mixed, contrast ≥ 4) | 0.672 | 9.6 | 0.782 | 22.9 |
| r4-mixed, no filter | 0.738 | 16.2 | 0.803 | 29.5 |
| Difference-of-Gaussians baseline | 0.885 | 889 | 0.446 | 894 |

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

**Parity.** This repository's native path matches the pipeline the numbers above came
from (see [README](README.md#verification)):
- tiled inference is bit-identical to RAWmakase's native output and within 2.2 × 10⁻⁵
  of PyTorch;
- the contrast filter is bit-identical to the SciPy reference on full frames, with
  0 mask differences.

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
