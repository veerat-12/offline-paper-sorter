#!/usr/bin/env python3
"""Evaluate classification results against ground truth and generate confusion_matrix.png."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib

matplotlib.use("Agg")  # Headless-safe backend for CLI and Colab
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from pipeline.config import (
    ALL_LABELS,
    CONFUSION_MATRIX_PNG,
    GROUND_TRUTH_CSV,
    RESULTS_CSV,
    RUN_METRICS_JSON,
)


def _to_bool(series: pd.Series) -> pd.Series:
    """Normalize boolean / string representations ('True', 'false', 1, 0) to bool."""
    return series.map(
        lambda v: v
        if isinstance(v, bool)
        else str(v).strip().lower() in {"true", "1", "yes"}
    )


def parse_ollama_list_output(stdout: str, model_name: str) -> Optional[str]:
    """Parse model size for `model_name` from `ollama list` tabular output."""
    for line in stdout.splitlines()[1:]:
        parts = re.split(r"\s{2,}", line.strip())
        if len(parts) >= 3:
            listed_name = parts[0].strip()
            if listed_name == model_name or listed_name.split(":")[0] == model_name:
                return parts[2].strip()
    return None


def get_ollama_model_size(model_name: Optional[str]) -> str:
    """Parse model size from `ollama list` output if available (non-blocking on Windows)."""
    if not model_name:
        return "N/A"
    try:
        kwargs: Dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
        }
        if hasattr(subprocess, "CREATE_NO_WINDOW"):
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

        proc = subprocess.Popen(["ollama", "list"], **kwargs)
        try:
            stdout, _ = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            return "Unavailable (ollama list timed out)"

        if proc.returncode != 0:
            return "Unavailable (ollama list failed)"

        size = parse_ollama_list_output(stdout, model_name)
        return size if size is not None else f"Not found in `ollama list` ({model_name})"
    except FileNotFoundError:
        return "Unavailable (ollama CLI not installed)"
    except Exception as exc:
        return f"Unavailable ({exc})"


def plot_confusion_matrix(
    y_true: pd.Series,
    y_pred: pd.Series,
    output_png: Path,
    model_name: str = "",
    macro_f1: float = 0.0,
    accuracy: float = 0.0,
) -> None:
    """Save a high-DPI, publication-ready confusion matrix figure."""
    cm = confusion_matrix(y_true, y_pred, labels=ALL_LABELS)
    display_labels = [lbl.replace("_", "\n") for lbl in ALL_LABELS]

    fig, ax = plt.subplots(figsize=(9.5, 7.8), dpi=300)
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Document Count", fontsize=10)

    ax.set_xticks(np.arange(len(ALL_LABELS)))
    ax.set_yticks(np.arange(len(ALL_LABELS)))
    ax.set_xticklabels(display_labels, fontsize=9.5, rotation=25, ha="right")
    ax.set_yticklabels(display_labels, fontsize=9.5)

    ax.set_xlabel("Predicted Label", fontsize=11.5, fontweight="bold", labelpad=10)
    ax.set_ylabel("True Label", fontsize=11.5, fontweight="bold", labelpad=10)

    title_str = "Offline Research Paper Sorter — Confusion Matrix"
    subtitle = f"Model: {model_name or 'N/A'}  |  Accuracy: {accuracy:.4f}  |  Macro-F1: {macro_f1:.4f}"
    ax.set_title(f"{title_str}\n{subtitle}", fontsize=12, fontweight="bold", pad=14)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = cm[i, j]
            row_sum = cm[i].sum()
            pct = (100.0 * count / row_sum) if row_sum > 0 else 0.0
            cell_text = f"{count}\n({pct:.0f}%)" if count > 0 else "0"
            ax.text(
                j,
                i,
                cell_text,
                ha="center",
                va="center",
                fontsize=9,
                fontweight="bold" if i == j and count > 0 else "normal",
                color="white" if count > thresh else "#1a1a1a",
            )

    ax.set_xticks(np.arange(-0.5, len(ALL_LABELS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(ALL_LABELS), 1), minor=True)
    ax.grid(which="minor", color="#d9d9d9", linestyle="-", linewidth=0.6)
    ax.tick_params(which="minor", bottom=False, left=False)

    plt.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def evaluate(
    ground_truth_csv: Path = GROUND_TRUTH_CSV,
    results_csv: Path = RESULTS_CSV,
    metrics_json: Path = RUN_METRICS_JSON,
    output_png: Path = CONFUSION_MATRIX_PNG,
    model_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Join ground_truth.csv and results.csv, print metrics & errors, and save confusion matrix."""
    gt_df = pd.read_csv(ground_truth_csv)
    res_df = pd.read_csv(results_csv)

    merged = pd.merge(
        gt_df,
        res_df,
        on="filename",
        how="inner",
        suffixes=("_true", "_pred"),
    )
    if merged.empty:
        raise ValueError(
            f"No matching filenames found between {ground_truth_csv} and {results_csv}."
        )

    y_true = merged["topic_true"].astype(str).str.strip()
    y_pred = merged["topic_pred"].astype(str).str.strip()
    is_paper_true = _to_bool(merged["is_paper_true"])
    is_paper_pred = _to_bool(merged["is_paper_pred"])

    overall_acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=ALL_LABELS, average="macro", zero_division=0))
    binary_is_paper_f1 = float(f1_score(is_paper_true, is_paper_pred, zero_division=0))

    run_metrics: Dict[str, Any] = {}
    if metrics_json.exists():
        run_metrics = json.loads(metrics_json.read_text(encoding="utf-8"))

    model_name = model_override or run_metrics.get("model", "")
    model_size = get_ollama_model_size(model_name)
    quant_level = run_metrics.get("quantization_level", "")
    seconds_per_file = run_metrics.get("seconds_per_file", None)

    print("=" * 72)
    print("OFFLINE RESEARCH PAPER SORTER — EVALUATION REPORT")
    print("=" * 72)
    print(f"Evaluated Files     : {len(merged)}")
    print(f"Model               : {model_name or 'N/A'}")
    print(f"Ollama Model Size   : {model_size}")
    if quant_level:
        print(f"Quantization Level  : {quant_level}")
    if seconds_per_file is not None:
        print(f"Latency (s/file)    : {seconds_per_file:.4f} s/file")
    else:
        print("Latency (s/file)    : N/A (run_metrics.json not found)")
    print("-" * 72)
    print(f"Overall Accuracy    : {overall_acc:.4f} ({overall_acc * 100:.2f}%)")
    print(f"Macro-F1 (6 classes): {macro_f1:.4f}")
    print(f"Binary is_paper F1  : {binary_is_paper_f1:.4f}")
    print("-" * 72)
    print("Per-Class Classification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=ALL_LABELS,
            digits=4,
            zero_division=0,
        )
    )

    misclassified = merged[y_true != y_pred][
        ["filename", "title", "topic_true", "topic_pred", "confidence"]
    ].copy()
    print("-" * 72)
    print(f"Misclassified Files ({len(misclassified)} / {len(merged)}):")
    if misclassified.empty:
        print("  None! 100% classification accuracy.")
    else:
        misclassified["title"] = misclassified["title"].fillna("").astype(str).str.slice(0, 60)
        print(misclassified.to_string(index=False))
    print("=" * 72)

    plot_confusion_matrix(
        y_true=y_true,
        y_pred=y_pred,
        output_png=output_png,
        model_name=model_name,
        macro_f1=macro_f1,
        accuracy=overall_acc,
    )
    print(f"Saved confusion matrix to: {output_png}")

    return {
        "evaluated_files": len(merged),
        "model": model_name,
        "model_size": model_size,
        "seconds_per_file": seconds_per_file,
        "overall_accuracy": round(overall_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "binary_is_paper_f1": round(binary_is_paper_f1, 4),
        "misclassified_count": len(misclassified),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate offline paper sorting predictions against ground_truth.csv."
    )
    parser.add_argument("--ground-truth", type=Path, default=GROUND_TRUTH_CSV)
    parser.add_argument("--results", type=Path, default=RESULTS_CSV)
    parser.add_argument("--metrics-json", type=Path, default=RUN_METRICS_JSON)
    parser.add_argument("--output-png", type=Path, default=CONFUSION_MATRIX_PNG)
    parser.add_argument("--model", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate(
        ground_truth_csv=args.ground_truth,
        results_csv=args.results,
        metrics_json=args.metrics_json,
        output_png=args.output_png,
        model_override=args.model,
    )


if __name__ == "__main__":
    main()
