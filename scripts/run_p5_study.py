"""Reproducible runner for the P5-Pruning & Micro-Shifted Feature Pyramid Study.

Usage:
    uv run python scripts/run_p5_study.py
"""

from __future__ import annotations

import json
from pathlib import Path

from src.models.p5_study import (
    audit_stride_coverage,
    benchmark_pyramid_matrix,
    export_study_json,
    run_p5_knockout_and_attribution,
)


def main() -> None:
    val_gt = Path("data/ai-tod-v2/annotations/aitod_val.json")
    mini_gt = Path("runs/eval/input_audit/mini_val_ground_truth.json")
    img_root = Path("data/ai-tod-v2/images/val")

    print("[1/3] Auditing AI-TOD-v2 validation stride coverage (75,082 boxes)...")
    stride_audit = audit_stride_coverage(val_gt)
    print(json.dumps(stride_audit, indent=2))

    # Pick 5 real 800x800 validation frames for deterministic runtime benchmarking
    mini_data = json.loads(mini_gt.read_text(encoding="utf-8"))
    sample_images = [img_root / im["file_name"] for im in mini_data["images"][:5]]

    print("\n[2/3] Benchmarking 10 feature pyramid architectures at 800x800...", flush=True)
    pyramid_rows = benchmark_pyramid_matrix(sample_images, imgsz=800, warmup=3, repeats=8)
    for r in pyramid_rows:
        print(
            f"  {r.family:7s} | {r.variant:27s} | strides={r.strides!s:10s} "
            f"| params={r.parameters/1e6:5.2f}M ({r.param_delta_pct:+6.1f}%) "
            f"| GFLOPs={r.gflops:5.2f} ({r.gflops_delta_pct:+6.1f}%) "
            f"| lat={r.mean_ms:6.1f}ms ({r.latency_delta_pct:+6.1f}%) | RF={r.receptive_fields_px}",
            flush=True,
        )

    print("\n[3/3] Running direct P5-head knockout & P3/P4/P5 scale attribution (50 val images)...", flush=True)
    knockout: dict[str, dict] = {}
    for label, wpath in [
        ("YOLOv8s", "weights/pretrained/yolov8s.pt"),
        ("YOLO26s", "weights/pretrained/yolo26s.pt"),
    ]:
        res = run_p5_knockout_and_attribution(
            weights_path=wpath,
            gt_json_path=mini_gt,
            image_root=img_root,
            imgsz=800,
            conf=0.25,
            max_images=50,
        )
        knockout[label] = res
        print(f"\n  --- {label} (50 stratified AI-TOD-v2 val frames, {res['total_gt_boxes']} GT) ---", flush=True)
        for mname, stats in res["modes"].items():
            print(
                f"    {mname:15s}: all_preds={stats['total_all_preds']:4d} | mapped={stats['total_mapped_preds']:4d} "
                f"| TP={stats['tp']:3d} | FP={stats['fp']:3d} | P={stats['precision']:.3f} | R={stats['recall']:.4f}",
                flush=True,
            )

    out_path = export_study_json(
        "docs/benchmarks/p5_pruning_results.json",
        stride_audit=stride_audit,
        pyramid_rows=pyramid_rows,
        knockout_results=knockout,
    )
    print(f"\nSaved study measurements to {out_path}")


if __name__ == "__main__":
    main()
