"""Generate publication-quality figures for the P5-Pruning & Pyramid Optimization Study."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

RESULTS_PATH = Path("docs/benchmarks/p5_pruning_results.json")
OUT_DIR = Path("assets/ablation")
OUT_DIR.mkdir(parents=True, exist_ok=True)
IMG_ROOT = Path("data/ai-tod-v2/images/val")

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 1.0,
        "figure.facecolor": "#f8fafc",
        "axes.facecolor": "#ffffff",
    }
)


def plot_efficiency_tradeoff(data: dict) -> Path:
    """Plot Parameters, GFLOPs, and CPU Latency across all 5 pyramid variants x 2 families."""
    rows = data["pyramid_benchmark"]
    variants = [
        "Baseline {P3,P4,P5}",
        "Pruned {P3,P4}",
        "Shifted {P2,P3,P4}-lite",
        "Shifted {P2,P3,P4}",
        "Full 4-Head {P2,P3,P4,P5}",
    ]
    short_labels = [
        "Baseline\n{P3,P4,P5}",
        "Pruned\n{P3,P4}",
        "Optimized\n{P2,P3,P4}-lite",
        "Shifted\n{P2,P3,P4}",
        "Full 4-Head\n{P2,P3,P4,P5}",
    ]
    v8 = {r["variant"]: r for r in rows if r["family"] == "YOLOv8s"}
    v26 = {r["variant"]: r for r in rows if r["family"] == "YOLO26s"}

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=220)
    x = np.arange(len(variants))
    w = 0.36
    c_v8 = "#2563eb"
    c_v26 = "#0f766e"

    panels = [
        ("Parameters (Millions)", lambda r: r["parameters"] / 1e6, lambda r: f"{r['param_delta_pct']:+.0f}%", "Params (M)"),
        ("Compute @ 800×800 (GFLOPs)", lambda r: r["gflops"], lambda r: f"{r['gflops_delta_pct']:+.0f}%", "GFLOPs"),
        ("Measured CPU Latency (ms / img)", lambda r: r["mean_ms"], lambda r: f"{r['latency_delta_pct']:+.0f}%", "Latency (ms)"),
    ]

    for ax, (title, val_fn, delta_fn, ylabel) in zip(axes, panels, strict=True):
        y8 = [val_fn(v8[v]) for v in variants]
        y26 = [val_fn(v26[v]) for v in variants]

        b1 = ax.bar(x - w / 2, y8, w, label="YOLOv8s", color=c_v8, edgecolor="#1e40af", linewidth=0.8)
        b2 = ax.bar(x + w / 2, y26, w, label="YOLO26s", color=c_v26, edgecolor="#115e59", linewidth=0.8)

        # Subtle highlight band around our optimized {P2,P3,P4}-lite architecture
        ax.axvspan(1.52, 2.48, color="#ecfdf5", alpha=0.85, zorder=0)
        ax.set_axisbelow(True)
        ax.grid(axis="y", linestyle="--", alpha=0.45, color="#94a3b8")

        ymax = max(max(y8), max(y26))
        ax.set_ylim(0, ymax * 1.24)
        ax.set_title(title, fontsize=12.5, fontweight="bold", color="#0f172a", pad=10)
        ax.set_ylabel(ylabel, fontsize=10.5, color="#334155")
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=9, color="#1e293b")

        for bar, v in zip(b1, variants, strict=True):
            h = bar.get_height()
            dtxt = delta_fn(v8[v]) if v != variants[0] else "base"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + ymax * 0.02,
                f"{h:.1f}\n({dtxt})",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#1e3a8a",
            )
        for bar, v in zip(b2, variants, strict=True):
            h = bar.get_height()
            dtxt = delta_fn(v26[v]) if v != variants[0] else "base"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + ymax * 0.02,
                f"{h:.1f}\n({dtxt})",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#115e59",
            )

    axes[0].legend(frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=9.5, loc="upper right")
    fig.suptitle(
        "The Parameter–FLOPs Paradox: P5 Pruning vs. P2 Addition & Channel-Trimmed {P2,P3,P4}-lite",
        fontsize=14.5,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )
    fig.text(
        0.5,
        0.012,
        "Measured at 800×800 on AI-TOD-v2 frames (nc=8). Green highlight: {P2,P3,P4}-lite cuts 31–36% params and 3–7% GFLOPs below baseline while retaining a stride-4 P2 grid.",
        ha="center",
        fontsize=9.2,
        color="#475569",
    )
    plt.tight_layout(rect=(0, 0.04, 1, 0.93))
    out = OUT_DIR / "p5_pyramid_efficiency_tradeoff.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_stride_and_knockout(data: dict) -> Path:
    """Plot 75,082-box stride collapse alongside empirical P3/P4/P5 head attribution & knockout."""
    audit = data["stride_audit"]["per_stride"]
    knock = data["p5_knockout"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.1), dpi=220, gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Left panel: Stacked horizontal bar of AI-TOD-v2 validation spatial coverage per stride
    strides = ["P2 (stride 4)", "P3 (stride 8)", "P4 (stride 16)", "P5 (stride 32)"]
    sub = [audit[s]["sub_cell_pct"] for s in strides]
    marg = [audit[s]["marginal_1_to_2_pct"] for s in strides]
    well = [audit[s]["well_resolved_ge2_pct"] for s in strides]
    y = np.arange(len(strides))

    ax1.barh(y, sub, color="#ef4444", alpha=0.88, label="Sub-cell (<1 cell / axis — collapsed)")
    ax1.barh(y, marg, left=sub, color="#f59e0b", alpha=0.88, label="Marginal (1–2 cells / axis)")
    ax1.barh(y, well, left=np.array(sub) + np.array(marg), color="#10b981", alpha=0.88, label="Well-resolved (≥2 cells / axis)")

    ax1.set_yticks(y)
    ax1.set_yticklabels(
        [f"{s}\n({audit[s]['grid_at_800']}×{audit[s]['grid_at_800']} grid)" for s in strides],
        fontsize=9.5,
        fontweight="bold",
        color="#1e293b",
    )
    ax1.invert_yaxis()
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("% of 75,082 AI-TOD-v2 Validation Ground-Truth Boxes", fontsize=10, color="#334155", labelpad=8)
    ax1.set_title("A. Spatial Feature-Map Collapse by Pyramid Level", fontsize=12, fontweight="bold", color="#0f172a", pad=10)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=8.8, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    for i in range(len(strides)):
        if sub[i] >= 8:
            ax1.text(sub[i] / 2, i, f"{sub[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
        if marg[i] >= 8:
            ax1.text(sub[i] + marg[i] / 2, i, f"{marg[i]:.1f}%", ha="center", va="center", color="#1e293b", fontweight="bold", fontsize=9.5)
        if well[i] >= 8:
            ax1.text(sub[i] + marg[i] + well[i] / 2, i, f"{well[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)

    # Right panel: Empirical TP vs FP by isolated pyramid head + P5 knockout precision gain
    groups = [
        ("YOLOv8s\nP3-only", knock["YOLOv8s"]["modes"]["p3_only"]),
        ("YOLOv8s\nP4-only", knock["YOLOv8s"]["modes"]["p4_only"]),
        ("YOLOv8s\nP5-only", knock["YOLOv8s"]["modes"]["p5_only"]),
        ("YOLO26s\nP3-only", knock["YOLO26s"]["modes"]["p3_only"]),
        ("YOLO26s\nP4-only", knock["YOLO26s"]["modes"]["p4_only"]),
        ("YOLO26s\nP5-only", knock["YOLO26s"]["modes"]["p5_only"]),
    ]
    gx = np.arange(len(groups))
    tps = [g[1]["tp"] for g in groups]
    fps = [g[1]["fp"] for g in groups]
    precs = [g[1]["precision"] for g in groups]

    ax2.bar(gx, tps, width=0.58, color="#0ea5e9", edgecolor="#0369a1", label="True Positives (IoU ≥ 0.50)")
    ax2.bar(gx, fps, bottom=tps, width=0.58, color="#fb923c", edgecolor="#c2410c", label="False Positives (mapped classes)")
    ax2.axvline(2.5, color="#94a3b8", linestyle=":", linewidth=1.3)
    ax2.grid(axis="y", linestyle="--", alpha=0.45, color="#94a3b8")
    ax2.set_axisbelow(True)

    ymax = max(t + f for t, f in zip(tps, fps, strict=True))
    ax2.set_ylim(0, ymax * 1.44)
    ax2.set_xticks(gx)
    ax2.set_xticklabels([g[0] for g in groups], fontsize=9, fontweight="bold", color="#1e293b")
    ax2.set_ylabel("Mapped Detections (50 Stratified Val Frames, conf ≥ 0.25)", fontsize=9.8, color="#334155")
    ax2.set_title("B. Direct Scale Attribution & P5-Head Knock-Out", fontsize=12, fontweight="bold", color="#0f172a", pad=10)
    ax2.legend(loc="upper center", ncol=2, fontsize=8.8, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    for i, (tp, fp, pr) in enumerate(zip(tps, fps, precs, strict=True)):
        tot = tp + fp
        ax2.text(
            i,
            tot + ymax * 0.025,
            f"TP={tp}, FP={fp}\nP={pr*100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#b91c1c" if "P5" in groups[i][0] else "#0f172a",
        )

    v8_full_p = knock["YOLOv8s"]["modes"]["full_p345"]["precision"] * 100
    v8_p34_p = knock["YOLOv8s"]["modes"]["p5_pruned_p34"]["precision"] * 100
    v26_full_p = knock["YOLO26s"]["modes"]["full_p345"]["precision"] * 100
    v26_p34_p = knock["YOLO26s"]["modes"]["p5_pruned_p34"]["precision"] * 100

    ax2.text(
        0.5,
        -0.25,
        f"P5 Knock-Out ({'{P3,P4,P5} → {P3,P4}'}):  YOLOv8s Precision {v8_full_p:.1f}% → {v8_p34_p:.1f}% (40/40 TP kept, −2 FP)\n"
        f"YOLO26s Precision {v26_full_p:.1f}% → {v26_p34_p:.1f}% (−7 FP, −3 TP)  ·  COCO-pretrained zero-retraining attribution",
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=8.5,
        fontweight="bold",
        color="#1e293b",
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "#f1f5f9", "edgecolor": "#cbd5e1"},
    )

    fig.suptitle(
        "Empirical Diagnosis of P5 (Stride 32) on AI-TOD-v2: 98.3% Sub-Cell Collapse & Low Precision",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )
    plt.tight_layout(rect=(0, 0.14, 1, 0.93))
    out = OUT_DIR / "p5_head_attribution_and_knockout.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_visual_scale_attribution(data: dict) -> Path:
    """Create a 3-frame visual gallery color-coding detections by source head (P3/P4/P5)."""
    v26_examples = data["p5_knockout"]["YOLO26s"]["top_examples"]
    v8_examples = data["p5_knockout"]["YOLOv8s"]["top_examples"]

    # Pick 3 distinct clean frames (prefer ones with both P3/P4 and P5 firing so contrast is visible)
    chosen: list[tuple[str, dict]] = []
    seen: set[int] = set()
    for tag, ex_list in [("YOLO26s", v26_examples), ("YOLOv8s", v8_examples)]:
        for ex in ex_list:
            if ex["image_id"] in seen:
                continue
            if ex["p5_count"] > 0 and (ex["p3_count"] + ex["p4_count"]) >= 2:
                chosen.append((tag, ex))
                seen.add(ex["image_id"])
            if len(chosen) >= 3:
                break
        if len(chosen) >= 3:
            break
    # Fallback if fewer than 3 had both
    for tag, ex_list in [("YOLO26s", v26_examples), ("YOLOv8s", v8_examples)]:
        for ex in ex_list:
            if len(chosen) >= 3:
                break
            if ex["image_id"] not in seen:
                chosen.append((tag, ex))
                seen.add(ex["image_id"])

    fig, axes = plt.subplots(1, len(chosen), figsize=(16.0, 5.8), dpi=220)
    if len(chosen) == 1:
        axes = [axes]

    font = ImageFont.truetype(r"C:\Windows\Fonts\segoeuib.ttf", 15) if Path(r"C:\Windows\Fonts\segoeuib.ttf").exists() else ImageFont.load_default()

    for ax, (model_tag, ex) in zip(axes, chosen, strict=True):
        im = Image.open(IMG_ROOT / ex["file_name"]).convert("RGB")
        draw = ImageDraw.Draw(im)

        # Draw P3 (emerald), P4 (sky blue), P5 (crimson)
        layers = [
            ("P3", ex["p3_preds"], (16, 185, 129)),
            ("P4", ex["p4_preds"], (14, 165, 233)),
            ("P5", ex["p5_preds"], (225, 29, 72)),
        ]
        for lname, plist, col in layers:
            for p in plist:
                x, y, w, h = p["bbox"]
                draw.rectangle([x, y, x + w, y + h], outline=col, width=3)
                if lname == "P5":
                    lbl = f"P5: {p['coco_cls_name']} {p['score']:.2f}"
                    tb = draw.textbbox((0, 0), lbl, font=font)
                    tw, th = tb[2] - tb[0], tb[3] - tb[1]
                    tx = max(4, min(796 - tw, x))
                    ty = max(4, y - th - 6)
                    draw.rounded_rectangle([tx - 3, ty - 2, tx + tw + 4, ty + th + 3], radius=4, fill=col)
                    draw.text((tx, ty), lbl, fill=(255, 255, 255), font=font)

        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(
            f"{model_tag} · Val ID {ex['image_id']} ({ex['num_gt']} GT)\n"
            f"P3={ex['p3_count']}  |  P4={ex['p4_count']}  |  P5={ex['p5_count']}",
            fontsize=10.5,
            fontweight="bold",
            color="#0f172a",
            pad=8,
        )

    # Legend bar
    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor="none", edgecolor="#10b981", linewidth=2.5, label="P3 (stride 8) — tiny & small aerial targets"),
        Patch(facecolor="none", edgecolor="#0ea5e9", linewidth=2.5, label="P4 (stride 16) — medium targets"),
        Patch(facecolor="none", edgecolor="#e11d48", linewidth=2.5, label="P5 (stride 32) — coarse/background fire (labeled)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9.8, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")
    fig.suptitle(
        "Visual Scale Attribution on Real AI-TOD-v2 Validation Frames: What Does P5 Actually Fire On?",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
        y=0.97,
    )
    plt.tight_layout(rect=(0, 0.07, 1, 0.92))
    out = OUT_DIR / "p5_visual_scale_attribution.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def main() -> None:
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    f1 = plot_efficiency_tradeoff(data)
    f2 = plot_stride_and_knockout(data)
    f3 = plot_visual_scale_attribution(data)
    print("Generated figures:")
    for f in (f1, f2, f3):
        print(f"  - {f} ({f.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
