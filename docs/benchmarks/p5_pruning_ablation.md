# P5-Pruning & Micro-Shifted Feature Pyramid Ablation Study

> **Fork Extension Study** — Direct empirical investigation of an untouched post-defense research question:
> *"Since ~98.3% of AI-TOD-v2 objects are smaller than a single stride-32 P5 cell, what happens when we prune the P5 detection head (`{P3,P4}`), shift the pyramid down to `{P2,P3,P4}`, or trim P2 neck channels (`{P2,P3,P4}-lite`) across YOLOv8s and YOLO26s?"*

---

## Executive Summary

Standard YOLO detectors predict at three pyramid scales: **P3 (stride 8)**, **P4 (stride 16)**, and **P5 (stride 32)**. On COCO, P5 handles large foreground objects (`> 96 px`). On **AI-TOD-v2**, however, the median object spans just **11.83 px** (`800 × 800` frames). This study tests three hypotheses empirically through geometric auditing, 10-variant architecture profiling, and direct forward-hook head ablation:

1. **P5 is spatially collapsed on AI-TOD-v2 (`98.32%` sub-cell):** Out of `75,082` valid validation ground-truth boxes, **`73,818` (`98.32%`) are smaller than 1 stride-32 cell** (median `0.37` cells/axis), and **only 2 boxes exceed `64 px`** (`0.00%` well-resolved at `≥ 2` cells/axis).
2. **Pruning P5 is a large parameter win (`-29%` to `-33%`) — and keeping backbone P5 + SPPF/C2PSA preserves global context:** Removing only the P5 *neck/detection head* while keeping backbone stage 5 + SPPF/C2PSA preserves the full empirical receptive field (`488–512 px` at `512×512` probe) while eliminating **`32.6%`** of YOLOv8s parameters (`11.14M → 7.50M`, `-10.2%` GFLOPs, `-7.7%` CPU latency) and **`29.4%`** of YOLO26s parameters (`9.95M → 7.03M`, `-11.1%` GFLOPs, `-4.2%` CPU latency).
3. **The Parameter–FLOPs Paradox & Our Optimization (`{P2,P3,P4}-lite`):** Naively replacing P5 with a standard-width P2 head (`{P2,P3,P4}`) reduces parameters by `~30–33%`, yet *increases* FLOPs (`+20.0%` YOLOv8s, `+6.8%` YOLO26s) and CPU latency (`+126.0%` YOLOv8s, `+26.9%` YOLO26s) because the `200×200` P2 feature map has **64× more spatial positions than P5 (`25×25`)**. By **pruning P5 and trimming the P2 neck width from `128 → 64` channels (`{P2,P3,P4}-lite`)**, we achieve a **Pareto-dominant** architecture:
   - **YOLOv8s `{P2,P3,P4}-lite`:** **`-36.1%` params** (`7.11M`), **`-3.2%` GFLOPs** (`43.34`), **`-1.8%` CPU latency** (`386.4 ms`) — **lighter AND faster than baseline `{P3,P4,P5}`** while retaining a stride-4 `P2` head (`86.0%` well-resolved targets vs. `13.5%` at `P3`).
   - **YOLO26s `{P2,P3,P4}-lite`:** **`-30.9%` params** (`6.88M`), **`-6.7%` GFLOPs** (`33.41`), **`+1.4%` CPU latency** (`460.3 ms`) — eliminating virtually the entire `+58.6%` latency penalty of the original 4-head `YOLO26s-P2` (`720.1 ms`).
4. **Direct P5-Head Knock-Out confirms P5 produces mostly noise on aerial scenes:** Using non-destructive forward-hook logit masking (`src/models/p5_study.py::mask_detect_scales`) on 50 stratified AI-TOD-v2 validation frames (`965` GT boxes, COCO-pretrained weights, `conf ≥ 0.25`):
   - **YOLOv8s `P5-only`** yields **`0` true positives** (`0.0%` precision, `2` mapped FPs, `9` raw background fires). Disabling P5 (`{P3,P4}`) retains **`40/40` TPs (100%)** and raises precision from **`65.6% → 67.8%`** (`-2` mapped FPs, `-9` raw FPs).
   - **YOLO26s `P5-only`** achieves **`29.4%` precision** (`5 TP, 12 FP`), less than half the precision of `P3-only` (`66.2%`) and `P4-only` (`60.7%`). Disabling P5 removes **`7` FPs** (`40 → 33`), lifting precision from **`56.0% → 59.3%`** (`+3.3 pp`) while trading `3` TPs (`51 → 48`).

---

## 1. Experiment 1 — Geometric Feature-Map Stride Audit (`75,082` Boxes)

Auditing all `75,082` valid ground-truth instances in `data/ai-tod-v2/annotations/aitod_val.json` (`9` degenerate boxes removed; median equivalent side $\sqrt{w \cdot h} = 11.83\text{ px}$, mean $12.48\text{ px}$) against the spatial cell size of each pyramid stride at `800 × 800`:

| Pyramid Level | Stride | Grid @ `800×800` | Median Cells / Axis | Sub-Cell (`<1` cell — collapsed) | Marginal (`1–2` cells) | Well-Resolved (`≥2` cells) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **P2** | `4 px` | `200 × 200` | `2.96` | `1.01%` (`760`) | `12.98%` | **`86.01%`** |
| **P3** | `8 px` | `100 × 100` | `1.48` | `13.99%` (`10,506`) | `72.50%` | `13.50%` |
| **P4** | `16 px` | `50 × 50` | `0.74` | `86.50%` (`64,943`) | `11.82%` | `1.68%` |
| **P5** | `32 px` | `25 × 25` | `0.37` | **`98.32%`** (`73,818`) | `1.68%` | **`0.00%`** (`2` boxes `> 64 px`) |

**Key Geometric Takeaway:** At `P5`, nearly every object in the dataset collapses into a single feature cell (less than `0.37` cells across on average), making fine localization and closely spaced instance separation physically impossible at that detection head.

---

## 2. Experiment 2 — 10-Variant Pyramid Architecture Benchmark & The `{P2,P3,P4}-lite` Optimization

### Architectural Design Principle: Prune the P5 *Head*, Keep Backbone P5 + SPPF/C2PSA

A naive P5 removal deletes backbone stage 5 entirely, shrinking the effective receptive field and hurting contextual disambiguation (e.g., distinguishing a small rooftop vent from a vehicle on a road). Instead, all six new configurations in `configs/models/` **retain backbone stage 5 (`P5` + `SPPF`, plus `C2PSA` in YOLO26s)** to feed global scene context top-down into `P4 → P3 → P2`, while removing only the unused bottom-up `P5` PAN branch and `P5` `Detect` head:

- **Pruned `{P3,P4}`:** `configs/models/yolov8s-p34.yaml`, `configs/models/yolo26s-p34.yaml`
- **Shifted `{P2,P3,P4}` (standard 128-ch P2 neck):** `configs/models/yolov8s-p234.yaml`, `configs/models/yolo26s-p234.yaml`
- **Optimized `{P2,P3,P4}-lite` (P5-pruned + 64-ch P2 neck):** `configs/models/yolov8s-p234-lite.yaml`, `configs/models/yolo26s-p234-lite.yaml`

![Parameters, GFLOPs, and CPU Latency across 5 pyramid variants for YOLOv8s and YOLO26s](../../assets/ablation/p5_pyramid_efficiency_tradeoff.png)

### Measured Architectural & Runtime Table (`800 × 800`, `nc = 8`)

| Family | Variant | Config | Strides | Grid Cells | Params (M) | Δ Params | GFLOPs | Δ GFLOPs | CPU Mean (ms) | Δ Latency | Empirical RF (`512px` probe) |
| --- | --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **YOLOv8s** | Baseline `{P3,P4,P5}` | `yolov8s.yaml` | `[8, 16, 32]` | 13,125 | 11.14 | `base` | 44.78 | `base` | 393.6 | `base` | `[488, 512, 512]` |
| **YOLOv8s** | Pruned `{P3,P4}` | `yolov8s-p34.yaml` | `[8, 16]` | 12,500 | 7.50 | `-32.6%` | 40.23 | `-10.2%` | **363.5** | **`-7.7%`** | `[488, 512]` |
| **YOLOv8s** | **Optimized `{P2,P3,P4}-lite`** | **`yolov8s-p234-lite.yaml`** | **`[4, 8, 16]`** | **52,500** | **7.11** | **`-36.1%`** | **43.34** | **`-3.2%`** | **386.4** | **`-1.8%`** | **`[488, 512, 512]`** |
| **YOLOv8s** | Shifted `{P2,P3,P4}` | `yolov8s-p234.yaml` | `[4, 8, 16]` | 52,500 | 7.41 | `-33.5%` | 53.72 | `+20.0%` | 889.4 | `+126.0%` | `[488, 512, 512]` |
| **YOLOv8s** | Full 4-Head `{P2,P3,P4,P5}` | `yolov8s-p2.yaml` | `[4, 8, 16, 32]` | 53,125 | 10.64 | `-4.5%` | 57.76 | `+29.0%` | 956.3 | `+143.0%` | `[488, 512, 512, 512]` |
| **YOLO26s** | Baseline `{P3,P4,P5}` | `yolo26s.yaml` | `[8, 16, 32]` | 13,125 | 9.95 | `base` | 35.79 | `base` | 454.0 | `base` | `[512, 512, 512]` |
| **YOLO26s** | Pruned `{P3,P4}` | `yolo26s-p34.yaml` | `[8, 16]` | 12,500 | 7.03 | `-29.4%` | 31.82 | `-11.1%` | **435.1** | **`-4.2%`** | `[512, 512]` |
| **YOLO26s** | **Optimized `{P2,P3,P4}-lite`** | **`yolo26s-p234-lite.yaml`** | **`[4, 8, 16]`** | **52,500** | **6.88** | **`-30.9%`** | **33.41** | **`-6.7%`** | **460.3** | **`+1.4%`** | **`[512, 512, 512]`** |
| **YOLO26s** | Shifted `{P2,P3,P4}` | `yolo26s-p234.yaml` | `[4, 8, 16]` | 52,500 | 6.99 | `-29.8%` | 38.23 | `+6.8%` | 576.0 | `+26.9%` | `[512, 512, 512]` |
| **YOLO26s** | Full 4-Head `{P2,P3,P4,P5}` | `yolo26s-p2.yaml` | `[4, 8, 16, 32]` | 53,125 | 9.67 | `-2.9%` | 41.88 | `+17.0%` | 720.1 | `+58.6%` | `[512, 512, 512, 512]` |

### Explaining the Parameter–FLOPs Paradox

Why does pruning P5 slash **~30% of parameters** but only **~10–11% of GFLOPs**, while adding P2 barely changes parameters yet spikes latency by up to **`+143%`**?

- **Parameters scale with channel count squared ($C^2$):** `P5` operates on the widest channels (`512`–`1024`), so its convolutions carry a huge weight footprint (~`3.0–3.6M` parameters), even though they run on only $25 \times 25 = 625$ spatial positions.
- **FLOPs & memory bandwidth scale with $H \times W \times C^2$:** `P2` runs on $200 \times 200 = 40,000$ positions (**64× larger spatially than P5**). Keeping `128` channels at `P2` explodes activation memory and compute (`+126%` CPU latency in YOLOv8s), whereas trimming `P2` neck channels from `128 → 64` reduces P2 FLOPs by ~**4×** ($C^2$ scaling) while preserving full `200 × 200` spatial resolution.
- **Result:** `{P2,P3,P4}-lite` eliminates the classic "P2 is too slow" objection — giving `4×` denser spatial sampling than baseline at **lower GFLOPs and ~31–36% fewer parameters**.

---

## 3. Experiment 3 — Direct Scale Attribution & Zero-Retraining P5 Knock-Out

To observe directly what the `P5` head fires on in real aerial frames, we attach non-destructive forward hooks (`mask_detect_scales`) to the classification branches (`cv3` and `one2one_cv3`) of the `Detect` head, clamping disabled scales to `-100.0` logits before decoding. We evaluate across **50 stratified AI-TOD-v2 validation frames** (`965` GT boxes across dense and sparse scenes, `conf ≥ 0.25`, `IoU ≥ 0.50`, COCO-to-AI-TOD class projection):

![Stride collapse and direct scale attribution / P5 knock-out results](../../assets/ablation/p5_head_attribution_and_knockout.png)

| Detector | Active Head(s) | TP | FP (Mapped) | Raw Preds (All COCO) | Mapped Precision | Recall (Zero-Shot) | Effect of P5 Removal |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **YOLOv8s** | Full `{P3,P4,P5}` | 40 | 21 | 78 | 65.6% | 4.15% | Baseline |
| **YOLOv8s** | **P5 Knock-Out `{P3,P4}`** | **40** | **19** | **69** | **67.8%** | **4.15%** | **`+2.2 pp` Precision, 100% TP kept (`-9` raw FPs)** |
| **YOLOv8s** | `P3-only` | 37 | 16 | 56 | 69.8% | 3.83% | Primary tiny-object contributor |
| **YOLOv8s** | `P4-only` | 25 | 7 | 41 | 78.1% | 2.59% | Medium-object contributor |
| **YOLOv8s** | **`P5-only`** | **`0`** | **`2`** | **`9`** | **`0.0%`** | **`0.00%`** | **Zero useful aerial detections** |
| **YOLO26s** | Full `{P3,P4,P5}` | 51 | 40 | 100 | 56.0% | 5.28% | Baseline |
| **YOLO26s** | **P5 Knock-Out `{P3,P4}`** | **48** | **33** | **87** | **59.3%** | **4.97%** | **`+3.3 pp` Precision (`-7` mapped FPs, `-3` TPs)** |
| **YOLO26s** | `P3-only` | 45 | 23 | 68 | 66.2% | 4.66% | Primary tiny-object contributor |
| **YOLO26s** | `P4-only` | 34 | 22 | 62 | 60.7% | 3.52% | Secondary contributor |
| **YOLO26s** | **`P5-only`** | **`5`** | **`12`** | **`21`** | **`29.4%`** | **`0.52%`** | **Precision less than half of P3/P4** |

### Visual Scale Attribution on Real AI-TOD-v2 Frames

Color-coding predictions by originating scale head (`P3` green, `P4` blue, `P5` red) visually demonstrates what `P5` fires on: coarse road markings, large canopies/market stalls, or low-confidence duplicates of targets already covered by `P3`/`P4`:

![Visual scale attribution on three AI-TOD-v2 validation frames showing P3, P4, and P5 fires](../../assets/ablation/p5_visual_scale_attribution.png)

---

## 4. Scope Boundary & Reproducible 100-Epoch Retraining Protocol

### Honest Methodological Scope

- **What is directly measured here:** Exact dataset stride coverage (`75,082` boxes), exact 10-variant parameter/GFLOPs/receptive-field/CPU-latency benchmarks (`docs/benchmarks/p5_pruning_results.json`), and zero-retraining COCO-pretrained head attribution & P5 knock-out (`50` stratified frames).
- **What requires GPU retraining:** Full 100-epoch AI-TOD-v2 validation AP (`AP`, `AP50`, `APvt`) for `{P3,P4}`, `{P2,P3,P4}`, and `{P2,P3,P4}-lite` trained end-to-end on the `11,214`-image training split. Because COCO-pretrained knock-out reflects zero-shot transfer rather than re-converged label assignment (TAL/STAL), **no 100-epoch AP numbers are extrapolated or fabricated here**.

### Reproducibility Commands

**1. Re-run the local P5 audit, 10-variant benchmark, knock-out study, figures, and unit tests (CPU-ready):**

```powershell
# Run full empirical audit + 10-variant benchmark + 50-frame P5 knock-out
uv run python scripts/run_p5_study.py --knockout-images 50 --bench-runs 8

# Regenerate all three publication figures under assets/ablation/
uv run python scripts/generate_p5_figures.py

# Verify all 6 new YAML topologies, stride alignment, weight transfer, and forward-hook masking
uv run pytest tests/test_p5_pruning.py -v
```

**2. Run full 100-epoch AI-TOD-v2 GPU ablation (Kaggle dual T4 / local CUDA `0`):**

```powershell
# Pruned {P3,P4} (pure P5-head removal baseline)
uv run sod train run --model configs/models/yolo26s-p34.yaml --pretrained yolo26s --config configs/aitod_full.yaml --epochs 100 --device 0 --batch-size 16 --save-dir runs/train/y26-p34

# Optimized {P2,P3,P4}-lite + NWD (Pareto-efficient micro-scale detector)
uv run sod train run --model configs/models/yolo26s-p234-lite.yaml --pretrained yolo26s --config configs/aitod_full.yaml --epochs 100 --device 0 --batch-size 16 --nwd --nwd-ratio 0.5 --nwd-constant 12.8 --save-dir runs/train/y26-p234-lite-nwd
uv run sod train run --model configs/models/yolov8s-p234-lite.yaml --pretrained yolov8s --config configs/aitod_full.yaml --epochs 100 --device 0 --batch-size 16 --nwd --nwd-ratio 0.5 --nwd-constant 12.8 --save-dir runs/train/v8-p234-lite-nwd
```
