"""100% offline research paper sorting CLI powered by local Ollama.

Guarantees zero external network calls: communicates strictly with the local
Ollama chat endpoint (`http://127.0.0.1:11434/api/chat`).
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path
from typing import List, Optional

import requests

from pipeline.classifier import ClassificationOutput, assert_local_ollama_url, classify_document
from pipeline.config import (
    ALL_LABELS,
    DEFAULT_MODEL,
    MIN_WORD_COUNT_FOR_LLM,
    NOT_A_PAPER_LABEL,
    OLLAMA_URL,
    RAW_DATA_DIR,
    RESULTS_CSV_PATH,
    RUN_METRICS_JSON_PATH,
    SORTED_DIR,
)
from pipeline.extractor import extract_pdf_features


def run_sorting_pipeline(
    model: str = DEFAULT_MODEL,
    input_dir: Path = RAW_DATA_DIR,
    output_csv: Path = RESULTS_CSV_PATH,
    sorted_dir: Path = SORTED_DIR,
    metrics_json: Path = RUN_METRICS_JSON_PATH,
    ollama_url: str = OLLAMA_URL,
) -> dict:
    """Run offline extraction, classification, CSV logging, and folder sorting."""
    assert_local_ollama_url(ollama_url)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    pdf_files = sorted(input_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in input directory: {input_dir}")

    # Reset sorted destination cleanly so runs are deterministic and reproducible
    if sorted_dir.exists():
        shutil.rmtree(sorted_dir)
    for label in ALL_LABELS:
        (sorted_dir / label).mkdir(parents=True, exist_ok=True)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    metrics_json.parent.mkdir(parents=True, exist_ok=True)

    rows: List[dict] = []
    total_extraction_sec = 0.0
    total_llm_sec = 0.0
    short_circuited_count = 0

    pipeline_start = time.perf_counter()
    session = requests.Session()

    for idx, pdf_path in enumerate(pdf_files, start=1):
        t0 = time.perf_counter()
        extracted = extract_pdf_features(pdf_path)
        t_extract = time.perf_counter() - t0
        total_extraction_sec += t_extract

        # Short-circuit unreadable, scanned, or near-empty PDFs (< 15 words)
        if (not extracted.is_readable) or (extracted.word_count < MIN_WORD_COUNT_FOR_LLM):
            prediction = ClassificationOutput(
                is_paper=False,
                topic=NOT_A_PAPER_LABEL,
                confidence=1.0,
            )
            t_llm = 0.0
            short_circuited_count += 1
        else:
            t1 = time.perf_counter()
            try:
                prediction = classify_document(
                    doc=extracted,
                    model=model,
                    ollama_url=ollama_url,
                    max_retries=2,
                    session=session,
                )
            except requests.RequestException as exc:
                raise RuntimeError(
                    f"Failed to reach local Ollama server at {ollama_url}. "
                    f"Ensure `ollama serve` is running and model '{model}' is pulled. "
                    f"Details: {exc}"
                ) from exc
            except ValueError as exc:
                print(
                    f"[WARN] {pdf_path.name}: JSON validation failed after retries ({exc}); "
                    f"defaulting to '{NOT_A_PAPER_LABEL}'.",
                    file=sys.stderr,
                )
                prediction = ClassificationOutput(
                    is_paper=False,
                    topic=NOT_A_PAPER_LABEL,
                    confidence=0.0,
                )
            t_llm = time.perf_counter() - t1
            total_llm_sec += t_llm

        dest_folder = sorted_dir / prediction.topic
        dest_folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pdf_path, dest_folder / pdf_path.name)

        clean_title = " ".join(extracted.title.split())
        rows.append(
            {
                "filename": pdf_path.name,
                "is_paper": prediction.is_paper,
                "title": clean_title,
                "topic": prediction.topic,
                "confidence": round(float(prediction.confidence), 4),
            }
        )

        print(
            f"[{idx:03d}/{len(pdf_files):03d}] {pdf_path.name} -> {prediction.topic:<28} "
            f"(conf={prediction.confidence:.2f}, extract={t_extract:.2f}s, llm={t_llm:.2f}s)"
        )

    total_runtime_sec = time.perf_counter() - pipeline_start
    num_files = len(pdf_files)
    seconds_per_file = total_runtime_sec / num_files if num_files > 0 else 0.0

    with output_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["filename", "is_paper", "title", "topic", "confidence"],
        )
        writer.writeheader()
        writer.writerows(rows)

    metrics = {
        "model": model,
        "ollama_url": ollama_url,
        "total_files": num_files,
        "short_circuited_files": short_circuited_count,
        "total_runtime_seconds": round(total_runtime_sec, 4),
        "extraction_seconds": round(total_extraction_sec, 4),
        "llm_seconds": round(total_llm_sec, 4),
        "seconds_per_file": round(seconds_per_file, 4),
        "output_csv": str(output_csv),
        "sorted_dir": str(sorted_dir),
    }

    metrics_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(
        f"\n[DONE] Processed {num_files} PDFs in {total_runtime_sec:.2f}s "
        f"({seconds_per_file:.3f}s/file) using model '{model}'."
    )
    print(f"Results CSV : {output_csv}")
    print(f"Sorted PDFs : {sorted_dir}")
    print(f"Run Metrics : {metrics_json}")
    return metrics


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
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
        default=RAW_DATA_DIR,
        help=f"Directory containing input PDFs (default: {RAW_DATA_DIR}).",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=RESULTS_CSV_PATH,
        help=f"Path to write classification results CSV (default: {RESULTS_CSV_PATH}).",
    )
    parser.add_argument(
        "--sorted-dir",
        type=Path,
        default=SORTED_DIR,
        help=f"Output folder for topic-sorted PDFs (default: {SORTED_DIR}).",
    )
    parser.add_argument(
        "--metrics-json",
        type=Path,
        default=RUN_METRICS_JSON_PATH,
        help=f"Path to write timing metrics JSON (default: {RUN_METRICS_JSON_PATH}).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    try:
        run_sorting_pipeline(
            model=args.model,
            input_dir=args.input_dir,
            output_csv=args.output_csv,
            sorted_dir=args.sorted_dir,
            metrics_json=args.metrics_json,
        )
        return 0
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
