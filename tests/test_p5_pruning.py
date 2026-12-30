"""Unit tests for P5-pruned ({P3,P4}, {P2,P3,P4}, {P2,P3,P4}-lite) YOLO architectures."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.models.builder import build_model, verify_model
from src.models.p5_study import mask_detect_scales

CONFIG_ROOT = Path("configs/models")

PRUNED_SPECS = [
    ("yolov8s-p34.yaml", [8, 16], False),
    ("yolov8s-p234.yaml", [4, 8, 16], False),
    ("yolov8s-p234-lite.yaml", [4, 8, 16], False),
    ("yolo26s-p34.yaml", [8, 16], True),
    ("yolo26s-p234.yaml", [4, 8, 16], True),
    ("yolo26s-p234-lite.yaml", [4, 8, 16], True),
]


@pytest.mark.parametrize(("cfg_name", "expected_strides", "expected_end2end"), PRUNED_SPECS)
def test_pruned_architecture_builds_and_matches_strides(
    cfg_name: str,
    expected_strides: list[int],
    expected_end2end: bool,
) -> None:
    """Each P5-pruned YAML must construct cleanly with exact expected strides and shapes."""
    cfg_path = CONFIG_ROOT / cfg_name
    assert cfg_path.is_file(), f"Missing config: {cfg_path}"

    model = build_model(cfg_path, num_classes=8)
    report = verify_model(model, imgsz=800)

    assert report.num_classes == 8
    assert report.strides == expected_strides
    assert report.head_count == len(expected_strides)
    assert report.end2end == expected_end2end
    assert report.parameters > 0
    assert report.gflops > 0.0

    # Verify a real forward pass succeeds cleanly on an 800x800 dummy tensor
    with torch.no_grad():
        out = model.model(torch.zeros((1, 3, 800, 800)))
    assert out is not None


def test_p5_pruning_reduces_parameters_relative_to_full_pyramid() -> None:
    """Dropping the heavy 1024-channel P5 PAN & Detect branch must reduce parameter count."""
    v8_p2 = verify_model(build_model(CONFIG_ROOT / "yolov8s-p2.yaml", num_classes=8), imgsz=800)
    v8_p234 = verify_model(build_model(CONFIG_ROOT / "yolov8s-p234.yaml", num_classes=8), imgsz=800)
    v8_p234_lite = verify_model(
        build_model(CONFIG_ROOT / "yolov8s-p234-lite.yaml", num_classes=8), imgsz=800
    )
    v8_p34 = verify_model(build_model(CONFIG_ROOT / "yolov8s-p34.yaml", num_classes=8), imgsz=800)

    # Removing P5 from P2+P3+P4+P5 must significantly lower parameters
    assert v8_p234.parameters < v8_p2.parameters
    # Channel-trimmed P2-lite must further lower both parameters and FLOPs vs full P234
    assert v8_p234_lite.parameters < v8_p234.parameters
    assert v8_p234_lite.gflops < v8_p234.gflops
    # {P3, P4} must have lower FLOPs than any P2 variant
    assert v8_p34.gflops < v8_p234_lite.gflops < v8_p234.gflops


def test_mask_detect_scales_suppresses_disabled_heads() -> None:
    """Masking all 3 scales on a built model must suppress raw classification logits cleanly."""
    model = build_model(CONFIG_ROOT / "yolov8s-p34.yaml", num_classes=8)
    x = torch.zeros((1, 3, 800, 800))
    with torch.no_grad(), mask_detect_scales(model, [0, 1]):
        preds, _ = model.model(x)
    # Class scores occupy channels [4:] after sigmoid; -100 logits must yield ~0.0 probability
    assert float(preds[:, 4:, :].max().item()) < 1e-6
