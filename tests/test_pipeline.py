"""Unit tests for the 100% offline research paper sorting pipeline."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24.3 / 2.x
except ImportError:  # pragma: no cover
    import fitz  # Legacy PyMuPDF
import pytest
from pydantic import ValidationError

from evaluate import evaluate_predictions, parse_ollama_list_size
from pipeline.classifier import (
    ClassificationOutput,
    assert_local_ollama_url,
    classify_document,
    strip_think_tags,
)
from pipeline.config import ALL_LABELS, NOT_A_PAPER_LABEL
from pipeline.extractor import ExtractedDocument, extract_pdf_features
from run_pipeline import run_sorting_pipeline
from scripts.prepare_dataset import generate_dummy_non_papers


def _create_mock_academic_pdf(pdf_path: Path) -> None:
    """Create a realistic 2-page academic paper PDF with a rotated arXiv margin stamp."""
    doc = fitz.open()
    page1 = doc.new_page(width=612, height=792)

    # Top header boilerplate and rotated vertical arXiv stamp (larger font to test filtering!)
    page1.insert_text(fitz.Point(54, 36), "Preprint. Under review.", fontsize=10)
    page1.insert_text(
        fitz.Point(24, 520),
        "arXiv:2502.12345v1 [cs.CV] 14 Feb 2025",
        fontsize=22,
        rotate=90,
    )

    # Multi-line main title in upper 55% of page 1 (fontsize=17)
    page1.insert_text(
        fitz.Point(72, 110),
        "Sparse 3D Gaussian Splatting for",
        fontsize=17,
    )
    page1.insert_text(
        fitz.Point(72, 134),
        "Real-Time Radiance Field Rendering",
        fontsize=17,
    )

    # Authors & DOI
    page1.insert_text(fitz.Point(72, 170), "Alice Chen, Bob Martinez", fontsize=11)
    page1.insert_text(fitz.Point(72, 188), "DOI: 10.1109/CVPR52729.2025.00123", fontsize=9)

    # Abstract section followed by 1. Introduction
    body_text = (
        "Abstract\n"
        "We present an efficient sparse 3D Gaussian splatting representation for real-time "
        "novel view synthesis and multi-view computer vision scene reconstruction from "
        "uncalibrated RGB camera frames.\n\n"
        "1. Introduction\n"
        "Recent advances in differentiable rendering have enabled fast visual reconstruction "
        "across complex indoor and outdoor benchmarks."
    )
    page1.insert_textbox(fitz.Rect(72, 220, 540, 520), body_text, fontsize=11)

    # Page 2 with References section
    page2 = doc.new_page(width=612, height=792)
    refs_text = (
        "5. Conclusion\n"
        "Our sparse pruning pipeline reduces GPU memory by 60%.\n\n"
        "References\n"
        "[1] Kerbl et al., 3D Gaussian Splatting for Real-Time Radiance Field Rendering, 2023.\n"
    )
    page2.insert_textbox(fitz.Rect(72, 72, 540, 400), refs_text, fontsize=11)

    doc.save(str(pdf_path))
    doc.close()


def _create_mock_non_paper_pdf(pdf_path: Path, long_body: bool = True) -> None:
    """Create a synthetic invoice PDF with no Abstract, no References, and no academic ID."""
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text(fitz.Point(54, 80), "INVOICE #INV-88412", fontsize=16)

    filler = (
        "Bill To: Meridian Retail Corp. Payment due within 30 days via wire transfer. "
        "Itemized charges: 4x Wireless Barcode Scanners ($360.00), Annual POS Support ($200.00). "
    )
    if long_body:
        filler = filler * 20  # > 1,600 chars to verify fallback truncation limit

    page.insert_textbox(fitz.Rect(54, 115, 558, 740), filler, fontsize=10)
    doc.save(str(pdf_path))
    doc.close()


def _create_near_empty_pdf(pdf_path: Path) -> None:
    """Create a scanned/stub PDF containing fewer than 15 words."""
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text(fitz.Point(72, 100), "Scanned image page", fontsize=12)
    doc.save(str(pdf_path))
    doc.close()


class DummyResponse:
    """Mock HTTP response emulating local Ollama `/api/chat`."""

    def __init__(self, content: str, status_code: int = 200) -> None:
        self._content = content
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> Dict[str, Any]:
        return {"message": {"role": "assistant", "content": self._content}}


class DummyOllamaSession:
    """Records payloads and returns queued responses for deterministic unit testing."""

    def __init__(self, responses: List[str]) -> None:
        self.responses = list(responses)
        self.calls: List[Dict[str, Any]] = []

    def post(self, url: str, json: Dict[str, Any], timeout: float = 90.0) -> DummyResponse:
        self.calls.append({"url": url, "json": json, "timeout": timeout})
        content = self.responses.pop(0)
        return DummyResponse(content)


def test_extractor_academic_paper_ignores_rotated_arxiv_stamp(tmp_path: Path) -> None:
    pdf_path = tmp_path / "paper_cv.pdf"
    _create_mock_academic_pdf(pdf_path)

    feat = extract_pdf_features(pdf_path)

    assert feat.is_readable is True
    assert feat.page_count == 2
    assert feat.word_count > 40
    assert feat.title == "Sparse 3D Gaussian Splatting for Real-Time Radiance Field Rendering"
    assert "arXiv:" not in feat.title
    assert "Preprint" not in feat.title
    assert feat.has_abstract_header is True
    assert feat.abstract_or_excerpt.startswith("We present an efficient sparse 3D Gaussian")
    assert "1. Introduction" not in feat.abstract_or_excerpt
    assert feat.has_references is True
    assert feat.has_academic_id is True


def test_extractor_non_paper_fallback_excerpt_and_corrupt_pdf(tmp_path: Path) -> None:
    non_paper_path = tmp_path / "invoice.pdf"
    _create_mock_non_paper_pdf(non_paper_path, long_body=True)

    feat = extract_pdf_features(non_paper_path)
    assert feat.is_readable is True
    assert feat.title == "INVOICE #INV-88412"
    assert feat.has_abstract_header is False
    assert feat.has_references is False
    assert feat.has_academic_id is False
    assert 0 < len(feat.abstract_or_excerpt) <= 1600

    # Corrupt PDF bytes must not raise
    corrupt_path = tmp_path / "corrupt.pdf"
    corrupt_path.write_bytes(b"NOT_A_VALID_PDF_BINARY_HEADER_12345")
    corrupt_feat = extract_pdf_features(corrupt_path)
    assert corrupt_feat.is_readable is False
    assert corrupt_feat.word_count == 0
    assert corrupt_feat.page_count == 0

    # Missing file must not raise
    missing_feat = extract_pdf_features(tmp_path / "does_not_exist.pdf")
    assert missing_feat.is_readable is False


def test_schema_validation_and_is_paper_consistency() -> None:
    valid = ClassificationOutput(
        is_paper=True,
        topic="quantum_physics",
        confidence=0.92,
    )
    assert valid.is_paper is True
    assert valid.topic == "quantum_physics"

    # Rule: if is_paper is False -> normalize topic to "not_a_paper"
    norm_from_false = ClassificationOutput(
        is_paper=False,
        topic="economics",
        confidence=0.85,
    )
    assert norm_from_false.is_paper is False
    assert norm_from_false.topic == NOT_A_PAPER_LABEL

    # Rule: if topic == "not_a_paper" -> normalize is_paper to False
    norm_from_topic = ClassificationOutput(
        is_paper=True,
        topic="not_a_paper",
        confidence=0.77,
    )
    assert norm_from_topic.is_paper is False
    assert norm_from_topic.topic == NOT_A_PAPER_LABEL

    # Confidence bounds [0.0, 1.0] and fixed topic literal enforced
    with pytest.raises(ValidationError):
        ClassificationOutput(is_paper=True, topic="economics", confidence=1.2)

    with pytest.raises(ValidationError):
        ClassificationOutput(is_paper=True, topic="economics", confidence=-0.05)

    with pytest.raises(ValidationError):
        ClassificationOutput(is_paper=True, topic="astrophysics", confidence=0.5)  # type: ignore[arg-type]


def test_classifier_payload_think_stripping_retries_and_offline_guard() -> None:
    sample_doc = ExtractedDocument(
        filename="doc_001.pdf",
        title="Quantum Error Mitigation on Superconducting Qubits",
        abstract_or_excerpt="We analyze stabilizer circuits and qubit decoherence.",
        page_count=8,
        word_count=3200,
        has_abstract_header=True,
        has_references=True,
        has_academic_id=True,
    )

    # First attempt returns broken JSON; second attempt includes <think> tags + valid JSON
    mock_session = DummyOllamaSession(
        responses=[
            "{broken json output",
            '<think>Let me check topic...</think>\n{"is_paper": true, "topic": "quantum_physics", "confidence": 0.94}',
        ]
    )

    result = classify_document(
        doc=sample_doc,
        model="qwen3:0.6b",
        session=mock_session,  # type: ignore[arg-type]
    )
    assert result.is_paper is True
    assert result.topic == "quantum_physics"
    assert result.confidence == pytest.approx(0.94)
    assert len(mock_session.calls) == 2

    sent_payload = mock_session.calls[0]["json"]
    assert sent_payload["think"] is False
    assert sent_payload["stream"] is False
    assert sent_payload["options"]["temperature"] == 0.0
    assert sent_payload["options"]["seed"] == 42
    assert sent_payload["options"]["num_ctx"] == 2048
    assert sent_payload["options"]["num_predict"] == 120
    assert sent_payload["format"] == ClassificationOutput.model_json_schema()

    # Exhausting max_retries=2 (3 total attempts) raises ValueError
    failing_session = DummyOllamaSession(responses=["bad1", "bad2", "bad3"])
    with pytest.raises(ValueError):
        classify_document(doc=sample_doc, max_retries=2, session=failing_session)  # type: ignore[arg-type]
    assert len(failing_session.calls) == 3

    # External cloud URL must be blocked to guarantee 100% offline execution
    with pytest.raises(ValueError, match="Offline guarantee violation"):
        assert_local_ollama_url("https://api.openai.com/v1/chat/completions")

    assert strip_think_tags("<think>hidden</think>{\"a\": 1}") == "{\"a\": 1}"


def test_end_to_end_pipeline_csv_sorting_and_evaluation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_dir = tmp_path / "raw"
    input_dir.mkdir()

    # 1. Academic paper (>= 15 words -> sent to LLM)
    _create_mock_academic_pdf(input_dir / "doc_001.pdf")
    # 2. Invoice non-paper (>= 15 words -> sent to LLM)
    _create_mock_non_paper_pdf(input_dir / "doc_002.pdf", long_body=False)
    # 3. Near-empty PDF (< 15 words -> short-circuited without calling LLM!)
    _create_near_empty_pdf(input_dir / "doc_003.pdf")
    # 4. Corrupt PDF (unreadable -> short-circuited without calling LLM!)
    (input_dir / "doc_004.pdf").write_bytes(b"corrupt-bytes")

    llm_called_for: List[str] = []

    def fake_classify_document(doc: ExtractedDocument, **kwargs: Any) -> ClassificationOutput:
        llm_called_for.append(doc.filename)
        if doc.filename == "doc_001.pdf":
            return ClassificationOutput(
                is_paper=True,
                topic="computer_vision",
                confidence=0.96,
            )
        return ClassificationOutput(
            is_paper=False,
            topic="not_a_paper",
            confidence=0.91,
        )

    monkeypatch.setattr("run_pipeline.classify_document", fake_classify_document)

    output_csv = tmp_path / "results.csv"
    sorted_dir = tmp_path / "sorted"
    metrics_json = tmp_path / "run_metrics.json"

    metrics = run_sorting_pipeline(
        model="qwen3:0.6b",
        input_dir=input_dir,
        output_csv=output_csv,
        sorted_dir=sorted_dir,
        metrics_json=metrics_json,
    )

    # Verify short-circuiting skipped LLM calls for doc_003.pdf and doc_004.pdf
    assert llm_called_for == ["doc_001.pdf", "doc_002.pdf"]
    assert metrics["total_files"] == 4
    assert metrics["short_circuited_files"] == 2
    assert "seconds_per_file" in metrics

    # Verify exact CSV columns and values
    with output_csv.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == ["filename", "is_paper", "title", "topic", "confidence"]
        rows = list(reader)

    assert len(rows) == 4
    by_name = {r["filename"]: r for r in rows}
    assert by_name["doc_001.pdf"]["topic"] == "computer_vision"
    assert by_name["doc_001.pdf"]["is_paper"] == "True"
    assert by_name["doc_002.pdf"]["topic"] == "not_a_paper"
    assert by_name["doc_003.pdf"]["topic"] == "not_a_paper"
    assert by_name["doc_004.pdf"]["topic"] == "not_a_paper"

    # Verify folder sorting
    for label in ALL_LABELS:
        assert (sorted_dir / label).is_dir()
    assert (sorted_dir / "computer_vision" / "doc_001.pdf").is_file()
    assert (sorted_dir / "not_a_paper" / "doc_002.pdf").is_file()
    assert (sorted_dir / "not_a_paper" / "doc_003.pdf").is_file()
    assert (sorted_dir / "not_a_paper" / "doc_004.pdf").is_file()

    # Verify evaluation pipeline + confusion matrix export
    gt_csv = tmp_path / "ground_truth.csv"
    gt_csv.write_text(
        "filename,is_paper,topic\n"
        "doc_001.pdf,True,computer_vision\n"
        "doc_002.pdf,False,not_a_paper\n"
        "doc_003.pdf,False,not_a_paper\n"
        "doc_004.pdf,False,not_a_paper\n",
        encoding="utf-8",
    )
    cm_plot = tmp_path / "confusion_matrix.png"
    eval_summary = evaluate_predictions(
        ground_truth_csv=gt_csv,
        results_csv=output_csv,
        metrics_json=metrics_json,
        output_plot=cm_plot,
    )
    assert eval_summary["overall_accuracy"] == pytest.approx(1.0)
    assert eval_summary["binary_is_paper_f1"] == pytest.approx(1.0)
    assert eval_summary["misclassified_count"] == 0
    assert cm_plot.is_file() and cm_plot.stat().st_size > 5000

    # Verify `ollama list` parser
    sample_ollama_list = (
        "NAME              ID              SIZE      MODIFIED\n"
        "qwen2.5:0.5b      a8b0c5157701    397 MB    2 hours ago\n"
        "qwen3:0.6b        7df6b6e09427    522 MB    1 hour ago\n"
    )
    assert parse_ollama_list_size(sample_ollama_list, "qwen3:0.6b") == "522 MB"
    assert parse_ollama_list_size(sample_ollama_list, "qwen2.5:0.5b") == "397 MB"


def test_dummy_non_papers_generator(tmp_path: Path) -> None:
    created = generate_dummy_non_papers(tmp_path / "non_papers")
    assert len(created) == 10
    for pdf in created:
        feat = extract_pdf_features(pdf)
        assert feat.is_readable is True
        assert feat.word_count >= 25
