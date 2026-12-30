"""P5-pruning, pyramid-shift architecture benchmarking, and scale-knockout analysis.

Addresses the scientific question:
"Since ~98.2% of AI-TOD-v2 targets measure <32 px (smaller than P5's stride-32 cell),
what happens to model parameters, FLOPs, latency, receptive fields, and detection outputs
when P5 is pruned ({P3,P4}) or replaced by P2 ({P2,P3,P4} and {P2,P3,P4}-lite)?"
"""

from __future__ import annotations

import contextlib
import json
import math
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from src.models.builder import build_model, measure_receptive_fields, verify_model

# Map COCO-80 class IDs to canonical AI-TOD-v2 category names for zero-retraining diagnostics
COCO_TO_AITOD_MAP: dict[int, str] = {
    0: "person",
    2: "vehicle",
    3: "vehicle",
    4: "airplane",
    5: "vehicle",
    7: "vehicle",
    8: "ship",
}

PYRAMID_SPECS: list[tuple[str, str, str, str | None]] = [
    # (family, variant_label, config_or_weights, pretrained_for_baseline)
    ("YOLOv8s", "Baseline {P3,P4,P5}", "yolov8s.yaml", None),
    ("YOLOv8s", "Pruned {P3,P4}", "configs/models/yolov8s-p34.yaml", None),
    ("YOLOv8s", "Shifted {P2,P3,P4}-lite", "configs/models/yolov8s-p234-lite.yaml", None),
    ("YOLOv8s", "Shifted {P2,P3,P4}", "configs/models/yolov8s-p234.yaml", None),
    ("YOLOv8s", "Full 4-Head {P2,P3,P4,P5}", "configs/models/yolov8s-p2.yaml", None),
    ("YOLO26s", "Baseline {P3,P4,P5}", "yolo26s.yaml", None),
    ("YOLO26s", "Pruned {P3,P4}", "configs/models/yolo26s-p34.yaml", None),
    ("YOLO26s", "Shifted {P2,P3,P4}-lite", "configs/models/yolo26s-p234-lite.yaml", None),
    ("YOLO26s", "Shifted {P2,P3,P4}", "configs/models/yolo26s-p234.yaml", None),
    ("YOLO26s", "Full 4-Head {P2,P3,P4,P5}", "configs/models/yolo26s-p2.yaml", None),
]


@dataclass
class PyramidBenchmarkRow:
    """Measured architectural complexity and inference runtime for one pyramid variant."""

    family: str
    variant: str
    config: str
    strides: list[int]
    grid_cells: int
    parameters: int
    param_delta_pct: float
    gflops: float
    gflops_delta_pct: float
    receptive_fields_px: list[int]
    mean_ms: float
    p50_ms: float
    p95_ms: float
    fps: float
    latency_delta_pct: float


def compute_iou(b1: Sequence[float], b2: Sequence[float]) -> float:
    """Compute IoU for two [x, y, w, h] boxes."""
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[0] + b1[2], b2[0] + b2[2])
    y2 = min(b1[1] + b1[3], b2[1] + b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = b1[2] * b1[3] + b2[2] * b2[3] - inter
    return inter / union if union > 0.0 else 0.0


def audit_stride_coverage(gt_json_path: str | Path) -> dict[str, Any]:
    """Quantify how many spatial feature cells AI-TOD-v2 ground-truth objects span per stride."""
    data = json.loads(Path(gt_json_path).read_text(encoding="utf-8"))
    scales: list[float] = []
    degenerate = 0
    for ann in data.get("annotations", []):
        bbox = ann.get("bbox", [])
        if len(bbox) < 4 or bbox[2] <= 0 or bbox[3] <= 0:
            degenerate += 1
            continue
        scales.append(math.sqrt(float(bbox[2]) * float(bbox[3])))

    arr = np.asarray(scales, dtype=np.float64)
    total = int(arr.size)
    per_stride: dict[str, dict[str, float | int]] = {}
    for name, stride in [("P2 (stride 4)", 4), ("P3 (stride 8)", 8), ("P4 (stride 16)", 16), ("P5 (stride 32)", 32)]:
        cells = arr / float(stride)
        sub_cell = int(np.sum(cells < 1.0))
        marginal = int(np.sum((cells >= 1.0) & (cells < 2.0)))
        resolved = int(np.sum(cells >= 2.0))
        per_stride[name] = {
            "stride": stride,
            "grid_at_800": 800 // stride,
            "median_cells_per_axis": round(float(np.median(cells)), 3),
            "sub_cell_count": sub_cell,
            "sub_cell_pct": round(100.0 * sub_cell / total, 2),
            "marginal_1_to_2_pct": round(100.0 * marginal / total, 2),
            "well_resolved_ge2_pct": round(100.0 * resolved / total, 2),
        }

    return {
        "source": str(gt_json_path),
        "valid_boxes": total,
        "degenerate_removed": degenerate,
        "median_scale_px": round(float(np.median(arr)), 2),
        "mean_scale_px": round(float(np.mean(arr)), 2),
        "pct_le_8px": round(100.0 * float(np.mean(arr <= 8.0)), 2),
        "pct_le_16px": round(100.0 * float(np.mean(arr <= 16.0)), 2),
        "pct_lt_32px": round(100.0 * float(np.mean(arr < 32.0)), 2),
        "count_ge_32px": int(np.sum(arr >= 32.0)),
        "count_gt_64px": int(np.sum(arr > 64.0)),
        "per_stride": per_stride,
    }


def _build_any_config(config_spec: str, num_classes: int = 8) -> YOLO:
    """Build either a local YAML path or a built-in Ultralytics YAML config."""
    cfg_path = Path(config_spec)
    if cfg_path.is_file():
        return build_model(cfg_path, num_classes=num_classes)
    model = YOLO(config_spec)
    from ultralytics.nn.tasks import DetectionModel

    if model.model.yaml.get("nc") != num_classes:
        model.model = DetectionModel(model.model.yaml, nc=num_classes, verbose=False)
    verify_model(model, imgsz=800)
    return model


def benchmark_pyramid_matrix(
    sample_images: Sequence[str | Path],
    imgsz: int = 800,
    warmup: int = 2,
    repeats: int = 8,
) -> list[PyramidBenchmarkRow]:
    """Benchmark parameters, GFLOPs, receptive fields, and forward-pass latency across all 10 variants."""
    tensors: list[torch.Tensor] = []
    for p in sample_images:
        im = Image.open(p).convert("RGB").resize((imgsz, imgsz))
        arr = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0
        tensors.append(torch.from_numpy(arr).unsqueeze(0))

    raw_rows: list[dict[str, Any]] = []
    baselines: dict[str, dict[str, float]] = {}

    for family, variant, cfg_spec, _ in PYRAMID_SPECS:
        model = _build_any_config(cfg_spec, num_classes=8)
        report = verify_model(model, imgsz=imgsz)
        # Receptive field is an intrinsic property of stride/kernel topology; measure at 512px
        # (capped at 512 if global attention spans full frame) to keep CPU verification fast.
        rfs = measure_receptive_fields(model, imgsz=512)
        net = model.model.eval()
        grid_cells = sum((imgsz // s) ** 2 for s in report.strides)

        with torch.no_grad():
            for w in range(warmup):
                _ = net(tensors[w % len(tensors)])
            latencies_ms: list[float] = []
            for r in range(repeats):
                x = tensors[r % len(tensors)]
                t0 = time.perf_counter()
                _ = net(x)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        lat = np.asarray(latencies_ms, dtype=np.float64)
        mean_ms = float(np.mean(lat))
        row = {
            "family": family,
            "variant": variant,
            "config": cfg_spec,
            "strides": report.strides,
            "grid_cells": grid_cells,
            "parameters": report.parameters,
            "gflops": round(report.gflops, 3),
            "receptive_fields_px": rfs,
            "mean_ms": round(mean_ms, 2),
            "p50_ms": round(float(np.percentile(lat, 50)), 2),
            "p95_ms": round(float(np.percentile(lat, 95)), 2),
            "fps": round(1000.0 / mean_ms, 2),
        }
        if variant.startswith("Baseline"):
            baselines[family] = {
                "parameters": float(report.parameters),
                "gflops": float(report.gflops),
                "mean_ms": mean_ms,
            }
        raw_rows.append(row)

    results: list[PyramidBenchmarkRow] = []
    for r in raw_rows:
        base = baselines[r["family"]]
        results.append(
            PyramidBenchmarkRow(
                family=r["family"],
                variant=r["variant"],
                config=r["config"],
                strides=r["strides"],
                grid_cells=r["grid_cells"],
                parameters=r["parameters"],
                param_delta_pct=round(100.0 * (r["parameters"] - base["parameters"]) / base["parameters"], 2),
                gflops=r["gflops"],
                gflops_delta_pct=round(100.0 * (r["gflops"] - base["gflops"]) / base["gflops"], 2),
                receptive_fields_px=r["receptive_fields_px"],
                mean_ms=r["mean_ms"],
                p50_ms=r["p50_ms"],
                p95_ms=r["p95_ms"],
                fps=r["fps"],
                latency_delta_pct=round(100.0 * (r["mean_ms"] - base["mean_ms"]) / base["mean_ms"], 2),
            )
        )
    return results


@contextlib.contextmanager
def mask_detect_scales(model: YOLO, disabled_indices: Sequence[int]) -> Iterator[None]:
    """Suppress classification logits from selected Detect head scales during inference.

    For standard 3-scale YOLO heads: 0 = P3 (stride 8), 1 = P4 (stride 16), 2 = P5 (stride 32).
    Hooks both the raw model head and Ultralytics' active predictor backend head (if initialized)
    so logits at disabled scales are forced to -100.0 (sigmoid == 0.0) without altering weights.
    """
    heads = []
    if hasattr(model, "model") and hasattr(model.model, "model"):
        heads.append(model.model.model[-1])
    predictor = getattr(model, "predictor", None)
    if predictor is not None and hasattr(predictor, "model") and hasattr(predictor.model, "model"):
        pred_inner = predictor.model.model
        if hasattr(pred_inner, "model"):
            pred_head = pred_inner.model[-1]
            if pred_head not in heads:
                heads.append(pred_head)

    handles = []

    def _zero_logits(
        _module: torch.nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor
    ) -> torch.Tensor:
        return torch.full_like(output, -100.0)

    for head in heads:
        cv3 = getattr(head, "cv3", None)
        one2one_cv3 = getattr(head, "one2one_cv3", None)
        for idx in disabled_indices:
            if cv3 is not None and idx < len(cv3):
                handles.append(cv3[idx].register_forward_hook(_zero_logits))
            if one2one_cv3 is not None and idx < len(one2one_cv3):
                handles.append(one2one_cv3[idx].register_forward_hook(_zero_logits))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def _predict_mapped(model: YOLO, image_path: Path, imgsz: int, conf: float) -> list[dict[str, Any]]:
    """Run prediction on one image and map COCO-80 classes into AI-TOD-v2 equivalents."""
    res = model.predict(str(image_path), imgsz=imgsz, conf=conf, verbose=False)[0]
    preds: list[dict[str, Any]] = []
    for box in res.boxes:
        cid = int(box.cls[0])
        x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
        preds.append(
            {
                "coco_cls_id": cid,
                "coco_cls_name": str(model.names[cid]),
                "aitod_cls": COCO_TO_AITOD_MAP.get(cid),
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": float(box.conf[0]),
            }
        )
    return preds


def _score_against_gt(
    gt_boxes: list[dict[str, Any]],
    preds: list[dict[str, Any]],
    iou_thresh: float = 0.50,
) -> dict[str, int]:
    """Greedy class-matched TP/FP/FN count on mapped AI-TOD classes."""
    mapped_preds = sorted(
        [p for p in preds if p["aitod_cls"] is not None],
        key=lambda x: x["score"],
        reverse=True,
    )
    matched_gt: set[int] = set()
    tp = 0
    fp = 0
    for p in mapped_preds:
        best_iou = 0.0
        best_idx = -1
        for i, g in enumerate(gt_boxes):
            if i in matched_gt or g["cls"] != p["aitod_cls"]:
                continue
            ov = compute_iou(g["bbox"], p["bbox"])
            if ov > best_iou:
                best_iou = ov
                best_idx = i
        if best_iou >= iou_thresh and best_idx >= 0:
            matched_gt.add(best_idx)
            tp += 1
        else:
            fp += 1
    return {"tp": tp, "fp": fp, "fn": len(gt_boxes) - tp, "total_mapped_preds": len(mapped_preds), "total_all_preds": len(preds)}


def run_p5_knockout_and_attribution(
    weights_path: str | Path,
    gt_json_path: str | Path,
    image_root: str | Path,
    imgsz: int = 800,
    conf: float = 0.25,
    max_images: int = 100,
) -> dict[str, Any]:
    """Measure per-scale detection shares (P3/P4/P5) and P5-knockout impact on AI-TOD-v2 frames."""
    data = json.loads(Path(gt_json_path).read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in data["categories"]}
    gt_by_img: dict[int, list[dict[str, Any]]] = {}
    for ann in data["annotations"]:
        if ann["bbox"][2] <= 0 or ann["bbox"][3] <= 0:
            continue
        gt_by_img.setdefault(ann["image_id"], []).append(
            {
                "cls": cats[ann["category_id"]],
                "bbox": ann["bbox"],
                "scale": math.sqrt(ann["bbox"][2] * ann["bbox"][3]),
            }
        )

    images = data["images"][:max_images]
    model = YOLO(str(weights_path))
    img_root = Path(image_root)

    # Materialize Ultralytics' predictor backend before registering Detect-head scale hooks
    for im_rec in images:
        first_path = img_root / im_rec["file_name"]
        if first_path.is_file():
            _ = model.predict(str(first_path), imgsz=imgsz, conf=conf, verbose=False)
            break

    modes: dict[str, list[int]] = {
        "full_p345": [],
        "p5_pruned_p34": [2],
        "p3_only": [1, 2],
        "p4_only": [0, 2],
        "p5_only": [0, 1],
    }
    totals: dict[str, dict[str, int]] = {
        m: {"tp": 0, "fp": 0, "fn": 0, "total_mapped_preds": 0, "total_all_preds": 0}
        for m in modes
    }
    p5_active_examples: list[dict[str, Any]] = []
    total_gt = 0

    for im_rec in images:
        iid = im_rec["id"]
        ipath = img_root / im_rec["file_name"]
        if not ipath.is_file():
            continue
        gts = gt_by_img.get(iid, [])
        total_gt += len(gts)

        per_img_preds: dict[str, list[dict[str, Any]]] = {}
        for mname, disabled in modes.items():
            with mask_detect_scales(model, disabled):
                preds = _predict_mapped(model, ipath, imgsz=imgsz, conf=conf)
            per_img_preds[mname] = preds
            counts = _score_against_gt(gts, preds, iou_thresh=0.50)
            for k, v in counts.items():
                totals[mname][k] += v

        if len(per_img_preds["p5_only"]) > 0 or len(per_img_preds["p3_only"]) >= 4:
            p5_active_examples.append(
                {
                    "image_id": iid,
                    "file_name": im_rec["file_name"],
                    "num_gt": len(gts),
                    "p3_count": len(per_img_preds["p3_only"]),
                    "p4_count": len(per_img_preds["p4_only"]),
                    "p5_count": len(per_img_preds["p5_only"]),
                    "p3_preds": per_img_preds["p3_only"],
                    "p4_preds": per_img_preds["p4_only"],
                    "p5_preds": per_img_preds["p5_only"],
                }
            )

    summary_modes: dict[str, dict[str, Any]] = {}
    for mname, t in totals.items():
        tp, fp, fn = t["tp"], t["fp"], t["fn"]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        summary_modes[mname] = {
            **t,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
        }

    # Sort examples by interestingness (both P3/P4 and P5 firing, or dense P3+P4 with 0 P5)
    p5_active_examples.sort(key=lambda x: (x["p5_count"] > 0, x["p3_count"] + x["p4_count"] + x["p5_count"]), reverse=True)

    return {
        "weights": str(weights_path),
        "images_evaluated": len(images),
        "total_gt_boxes": total_gt,
        "conf_threshold": conf,
        "modes": summary_modes,
        "top_examples": p5_active_examples[:10],
    }


def export_study_json(
    output_path: str | Path,
    stride_audit: dict[str, Any],
    pyramid_rows: list[PyramidBenchmarkRow],
    knockout_results: dict[str, Any],
) -> Path:
    """Persist full P5-pruning study measurements to JSON for notebook and report reproducibility."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stride_audit": stride_audit,
        "pyramid_benchmark": [asdict(r) for r in pyramid_rows],
        "p5_knockout": knockout_results,
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out
