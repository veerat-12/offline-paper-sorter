"""Evaluation and error analysis script for the offline paper sorting pipeline.

Joins `ground_truth.csv` and `results.csv` on `filename`, prints Overall Accuracy,
6-class Macro-F1, Binary `is_paper` F1, per-class report, Ollama model size,
`seconds_per_file`, a table of all misclassified files, and saves a high-DPI
publication-ready `confusion_matrix.png`.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from pipeline.config import (
    ALL_LABELS,
    CONFUSION_MATRIX_PATH,
    DEFAULT_MODEL,
    GROUND_TRUTH_CSV_PATH,
    RESULTS_CSV_PATH,
    RUN_METRICS_JSON_PATH,
)

DISPLAY_LABELS = {
    "computer_vision": "Computer\nVision",
    "natural_language_processing": "Natural Lang.\nProcessing",
    "quantum_physics": "Quantum\nPhysics",
    "molecular_biology": "Molecular\nBiology",
    "economics": "Economics",
    "not_a_paper": "Not a\nPaper",
}


def _to_bool_series(series: pd.Series) -> pd.Series:
    """Normalize heterogeneous CSV boolean representations cleanly."""
    if series.dtype == bool:
        return series
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False})
        .fillna(False)
        .astype(bool)
    )


def parse_ollama_list_size(ollama_list_output: str, model_name: str) -> Optional[str]:
    """Parse model size (e.g. '522 MB' or '1.4 GB') from `ollama list` stdout."""
    target = model_name.strip().lower()
    target_with_latest = f"{target}:latest" if ":" not in target else target

    for line in ollama_list_output.splitlines():
        stripped = line.strip()
        if not stripped or stripped.lower().startswith("name"):
            continue
        # Columns in `ollama list`: NAME   ID   SIZE   MODIFIED
        parts = re.split(r"\s{2,}", stripped)
        if len(parts) >= 3:
            row_name = parts[0].strip().lower()
            if row_name in {target, target_with_latest}:
                return parts[2].strip()
    return None


def get_ollama_model_size(model_name: str) -> str:
    """Query local `ollama list` CLI (when daemon is active) or local manifest blob size."""
    import os
    import shutil
    import socket

    # Fast 0.3s loopback probe so `ollama list` never stalls when daemon is stopped
    daemon_up = False
    try:
        with socket.create_connection(("127.0.0.1", 11434), timeout=0.3):
            daemon_up = True
    except OSError:
        daemon_up = False

    if daemon_up:
        candidates = []
        which_ollama = shutil.which("ollama")
        if which_ollama:
            candidates.append(which_ollama)
        local_app_data = os.environ.get("LOCALAPPDATA", "")
        if local_app_data:
            win_default = Path(local_app_data) / "Programs" / "Ollama" / "ollama.exe"
            if win_default.is_file() and str(win_default) not in candidates:
                candidates.append(str(win_default))
        if not candidates:
            candidates.append("ollama")

        for exe in candidates:
            try:
                proc = subprocess.run(
                    [exe, "list"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=3,
                    check=False,
                )
                if proc.returncode == 0 and proc.stdout:
                    parsed = parse_ollama_list_size(proc.stdout, model_name)
                    if parsed:
                        return parsed
            except (FileNotFoundError, subprocess.SubprocessError, OSError):
                continue

    # Offline fallback: inspect local ~/.ollama/models manifest directly
    try:
        name_part, tag_part = (model_name.split(":", 1) + ["latest"])[:2]
        ollama_models = Path.home() / ".ollama" / "models"
        manifest_file = (
            ollama_models / "manifests" / "registry.ollama.ai" / "library" / name_part / tag_part
        )
        if manifest_file.is_file():
            manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
            total_bytes = sum(int(layer.get("size", 0)) for layer in manifest_data.get("layers", []))
            if total_bytes > 0:
                mb = total_bytes / 1_000_000
                return f"{mb / 1000:.1f} GB" if mb >= 1000 else f"{int(round(mb))} MB"
    except Exception:
        pass

    return "Unavailable (ollama CLI not running or model not listed)"


def save_confusion_matrix_plot(
    cm: np.ndarray,
    labels: List[str],
    output_path: Path,
    model_name: str,
    accuracy: float,
    macro_f1: float,
) -> None:
    """Render and export a 300-DPI publication-ready confusion matrix figure."""
    fig, ax = plt.subplots(figsize=(8.8, 7.4), dpi=300)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("Document Count", rotation=270, labelpad=16, fontsize=10)

    tick_labels = [DISPLAY_LABELS.get(lbl, lbl) for lbl in labels]
    ticks = np.arange(len(labels))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(tick_labels, fontsize=9.5)
    ax.set_yticklabels([ lbl.replace("\n", " ") for lbl in tick_labels ], fontsize=9.5)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")

    row_sums = cm.sum(axis=1, keepdims=True)
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = int(cm[i, j])
            pct = (100.0 * count / row_sums[i, 0]) if row_sums[i, 0] > 0 else 0.0
            cell_text = f"{count}\n({pct:.0f}%)" if row_sums[i, 0] > 0 else f"{count}"
            ax.text(
                j,
                i,
                cell_text,
                ha="center",
                va="center",
                fontsize=9,
                fontweight="bold" if i == j and count > 0 else "normal",
                color="white" if count > thresh else "#1f2937",
            )

    ax.set_ylabel("Ground Truth Topic", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_xlabel("Predicted Topic", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_title(
        f"Offline Paper Sorter Confusion Matrix — {model_name}\n"
        f"Accuracy: {accuracy * 100:.2f}%   |   Macro-F1: {macro_f1:.4f}",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def evaluate_predictions(
    ground_truth_csv: Path = GROUND_TRUTH_CSV_PATH,
    results_csv: Path = RESULTS_CSV_PATH,
    metrics_json: Path = RUN_METRICS_JSON_PATH,
    output_plot: Path = CONFUSION_MATRIX_PATH,
    model_override: Optional[str] = None,
) -> dict:
    """Evaluate `results.csv` against `ground_truth.csv` and generate plots & error reports."""
    gt_df = pd.read_csv(ground_truth_csv)
    res_df = pd.read_csv(results_csv)

    merged = pd.merge(
        gt_df,
        res_df,
        on="filename",
        how="inner",
        suffixes=("_true", "_pred"),
    ).sort_values("filename")

    if merged.empty:
        raise ValueError(
            "Joining ground_truth.csv and results.csv on `filename` produced 0 matching rows."
        )

    if len(merged) != len(gt_df):
        print(
            f"[WARN] Joined {len(merged)} rows out of {len(gt_df)} ground-truth files "
            f"(results has {len(res_df)} rows)."
        )

    y_true_topic = merged["topic_true"].astype(str).str.strip()
    y_pred_topic = merged["topic_pred"].astype(str).str.strip()

    y_true_paper = _to_bool_series(merged["is_paper_true"])
    y_pred_paper = _to_bool_series(merged["is_paper_pred"])

    overall_acc = float(accuracy_score(y_true_topic, y_pred_topic))
    macro_f1 = float(f1_score(y_true_topic, y_pred_topic, labels=ALL_LABELS, average="macro", zero_division=0))
    binary_is_paper_f1 = float(f1_score(y_true_paper, y_pred_paper, pos_label=True, zero_division=0))

    run_info = {}
    if metrics_json.exists():
        try:
            run_info = json.loads(metrics_json.read_text(encoding="utf-8"))
        except Exception:
            run_info = {}

    model_name = model_override or run_info.get("model", DEFAULT_MODEL)
    seconds_per_file = run_info.get("seconds_per_file", None)
    total_runtime = run_info.get("total_runtime_seconds", None)
    model_size = get_ollama_model_size(model_name)

    print("=" * 78)
    print("OFFLINE RESEARCH PAPER SORTER - EVALUATION SUMMARY")
    print("=" * 78)
    print(f"Evaluated Files     : {len(merged)}")
    print(f"Ollama Model        : {model_name}")
    print(f"Ollama Model Size   : {model_size}")
    if seconds_per_file is not None:
        print(
            f"Throughput          : {seconds_per_file:.4f} sec/file "
            f"(total: {total_runtime:.2f}s)"
        )
    else:
        print("Throughput          : N/A (run_metrics.json not found)")
    print("-" * 78)
    print(f"Overall Accuracy    : {overall_acc * 100:.2f}% ({overall_acc:.4f})")
    print(f"6-Class Macro-F1    : {macro_f1:.4f}")
    print(f"Binary is_paper F1  : {binary_is_paper_f1:.4f}")
    print("-" * 78)
    print("\nPer-Class Classification Report:")
    print(
        classification_report(
            y_true_topic,
            y_pred_topic,
            labels=ALL_LABELS,
            digits=4,
            zero_division=0,
        )
    )

    misclassified = merged[y_true_topic != y_pred_topic][
        ["filename", "title", "topic_true", "topic_pred", "confidence"]
    ].copy()

    print("-" * 78)
    if misclassified.empty:
        print("Misclassified Files : 0 (Perfect 100% classification!)")
    else:
        print(f"Misclassified Files ({len(misclassified)} total):")
        misclassified["title"] = misclassified["title"].astype(str).str.slice(0, 48)
        print(misclassified.to_string(index=False))
    print("=" * 78)

    cm = confusion_matrix(y_true_topic, y_pred_topic, labels=ALL_LABELS)
    save_confusion_matrix_plot(
        cm=cm,
        labels=ALL_LABELS,
        output_path=output_plot,
        model_name=model_name,
        accuracy=overall_acc,
        macro_f1=macro_f1,
    )
    print(f"Saved 300-DPI confusion matrix to: {output_plot}")

    return {
        "evaluated_files": len(merged),
        "model": model_name,
        "model_size": model_size,
        "seconds_per_file": seconds_per_file,
        "overall_accuracy": overall_acc,
        "macro_f1": macro_f1,
        "binary_is_paper_f1": binary_is_paper_f1,
        "misclassified_count": len(misclassified),
        "confusion_matrix_path": str(output_plot),
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate results.csv against ground_truth.csv and save confusion_matrix.png."
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=GROUND_TRUTH_CSV_PATH,
        help=f"Path to ground_truth.csv (default: {GROUND_TRUTH_CSV_PATH}).",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=RESULTS_CSV_PATH,
        help=f"Path to results.csv (default: {RESULTS_CSV_PATH}).",
    )
    parser.add_argument(
        "--metrics-json",
        type=Path,
        default=RUN_METRICS_JSON_PATH,
        help=f"Path to run_metrics.json (default: {RUN_METRICS_JSON_PATH}).",
    )
    parser.add_argument(
        "--output-plot",
        type=Path,
        default=CONFUSION_MATRIX_PATH,
        help=f"Output path for confusion_matrix.png (default: {CONFUSION_MATRIX_PATH}).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model name override if run_metrics.json is unavailable.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    evaluate_predictions(
        ground_truth_csv=args.ground_truth,
        results_csv=args.results,
        metrics_json=args.metrics_json,
        output_plot=args.output_plot,
        model_override=args.model,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
