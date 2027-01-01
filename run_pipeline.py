#!/usr/bin/env python3
"""100% offline research paper sorting pipeline CLI.

Makes ZERO external network or cloud API calls — communicates strictly with
the local Ollama server at http://127.0.0.1:11434/api/chat.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from pipeline.classifier import ClassificationOutput, classify_document
from pipeline.config import (
    ALL_LABELS,
    DATA_RAW_DIR,
    DEFAULT_MODEL,
    MIN_READABLE_WORDS,
    NOT_A_PAPER_LABEL,
    OLLAMA_URL,
    RESULTS_CSV,
    RUN_METRICS_JSON,
    SORTED_DIR,
)
from pipeline.extractor import extract_pdf

RESULT_COLUMNS = ["filename", "is_paper", "title", "topic", "confidence"]


def _fetch_local_model_details(
    model: str,
    ollama_url: str,
    http_session: requests.Session,
) -> Dict[str, str]:
    """Query local Ollama /api/show for parameter_size and quantization_level (e.g., Q4_K_M)."""
    show_url = ollama_url.replace("/api/chat", "/api/show")
    try:
        resp = http_session.post(show_url, json={"name": model}, timeout=3)
        if getattr(resp, "status_code", 0) == 200:
            details = resp.json().get("details", {}) or {}
            return {
                "parameter_size": str(details.get("parameter_size", "")),
                "quantization_level": str(details.get("quantization_level", "")),
            }
    except Exception:
        pass
    return {"parameter_size": "", "quantization_level": ""}


def run_pipeline(
    input_dir: Path,
    output_csv: Path,
    sorted_dir: Path,
    model: str = DEFAULT_MODEL,
    metrics_json: Path = RUN_METRICS_JSON,
    ollama_url: str = OLLAMA_URL,
    session: Optional[requests.Session] = None,
) -> Dict[str, Any]:
    """Run offline PDF extraction, local LLM classification, CSV export, and folder sorting."""
    input_dir = Path(input_dir)
    output_csv = Path(output_csv)
    sorted_dir = Path(sorted_dir)
    metrics_json = Path(metrics_json)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    pdf_files = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")
    if not pdf_files:
        raise FileNotFoundError(f"No .pdf files found in {input_dir}")

    # Ensure output directories exist
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    for label in ALL_LABELS:
        (sorted_dir / label).mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    total_extract_sec = 0.0
    total_llm_sec = 0.0
    short_circuited = 0
    errors = 0

    own_session = session is None
    http_session = session if session is not None else requests.Session()
    pipeline_start = time.perf_counter()

    try:
        for idx, pdf_path in enumerate(pdf_files, start=1):
            t0 = time.perf_counter()
            doc = extract_pdf(pdf_path)
            t1 = time.perf_counter()
            total_extract_sec += t1 - t0

            if not doc.is_readable or doc.word_count < MIN_READABLE_WORDS:
                # Short-circuit unreadable, corrupt, encrypted, or blank/scanned PDFs
                short_circuited += 1
                classification = ClassificationOutput(
                    is_paper=False,
                    topic=NOT_A_PAPER_LABEL,
                    confidence=1.0,
                )
                llm_elapsed = 0.0
            else:
                t_llm_start = time.perf_counter()
                try:
                    classification = classify_document(
                        doc=doc,
                        model=model,
                        ollama_url=ollama_url,
                        session=http_session,
                    )
                except Exception as exc:
                    errors += 1
                    print(f"[WARN] Classification failed for {pdf_path.name}: {exc}")
                    classification = ClassificationOutput(
                        is_paper=False,
                        topic=NOT_A_PAPER_LABEL,
                        confidence=0.0,
                    )
                llm_elapsed = time.perf_counter() - t_llm_start
                total_llm_sec += llm_elapsed

            # Copy PDF into sorted/<topic>/ (or sorted/not_a_paper/)
            dest_dir = sorted_dir / classification.topic
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(pdf_path, dest_dir / pdf_path.name)

            rows.append(
                {
                    "filename": pdf_path.name,
                    "is_paper": classification.is_paper,
                    "title": doc.title,
                    "topic": classification.topic,
                    "confidence": round(float(classification.confidence), 4),
                }
            )
            print(
                f"[{idx:03d}/{len(pdf_files):03d}] {pdf_path.name} -> "
                f"{classification.topic} (is_paper={classification.is_paper}, "
                f"conf={classification.confidence:.2f}, llm={llm_elapsed:.2f}s)"
            )
    finally:
        if own_session:
            http_session.close()

    total_sec = time.perf_counter() - pipeline_start
    num_files = len(pdf_files)

    # Write results.csv with exact required columns
    with output_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    model_details = _fetch_local_model_details(model, ollama_url, http_session) if own_session else {"parameter_size": "", "quantization_level": ""}

    metrics: Dict[str, Any] = {
        "model": model,
        "parameter_size": model_details["parameter_size"],
        "quantization_level": model_details["quantization_level"],
        "input_dir": str(input_dir),
        "output_csv": str(output_csv),
        "sorted_dir": str(sorted_dir),
        "num_files": num_files,
        "short_circuited_count": short_circuited,
        "error_count": errors,
        "total_seconds": round(total_sec, 4),
        "extraction_seconds": round(total_extract_sec, 4),
        "llm_seconds": round(total_llm_sec, 4),
        "seconds_per_file": round(total_sec / num_files, 4),
        "extraction_seconds_per_file": round(total_extract_sec / num_files, 4),
        "llm_seconds_per_file": round(total_llm_sec / num_files, 4),
    }

    metrics_json.parent.mkdir(parents=True, exist_ok=True)
    metrics_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(
        f"\nDone! Processed {num_files} files in {total_sec:.2f}s "
        f"({metrics['seconds_per_file']:.3f} s/file)."
    )
    print(f"Results CSV : {output_csv}")
    print(f"Sorted dir  : {sorted_dir}")
    print(f"Run metrics : {metrics_json}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the 100% offline research paper sorting pipeline via local Ollama."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Local Ollama model tag (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DATA_RAW_DIR,
        help=f"Directory containing input PDFs (default: {DATA_RAW_DIR}).",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=RESULTS_CSV,
        help=f"Path to write classification results CSV (default: {RESULTS_CSV}).",
    )
    parser.add_argument(
        "--sorted-dir",
        type=Path,
        default=SORTED_DIR,
        help=f"Root directory for sorted topic subfolders (default: {SORTED_DIR}).",
    )
    parser.add_argument(
        "--metrics-json",
        type=Path,
        default=RUN_METRICS_JSON,
        help=f"Path to save runtime metrics JSON (default: {RUN_METRICS_JSON}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pipeline(
        input_dir=args.input_dir,
        output_csv=args.output_csv,
        sorted_dir=args.sorted_dir,
        model=args.model,
        metrics_json=args.metrics_json,
    )


if __name__ == "__main__":
    main()
