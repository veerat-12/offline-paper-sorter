"""Deterministic local Ollama classifier using Pydantic v2 structured JSON output."""

from __future__ import annotations

import re
from typing import Literal, Optional
from urllib.parse import urlparse

import requests
from pydantic import BaseModel, Field, ValidationError, model_validator

from pipeline.config import DEFAULT_MODEL, NOT_A_PAPER_LABEL, OLLAMA_URL
from pipeline.extractor import ExtractedDocument

TopicLiteral = Literal[
    "computer_vision",
    "natural_language_processing",
    "quantum_physics",
    "molecular_biology",
    "economics",
    "not_a_paper",
]

_THINK_TAG_RE = re.compile(r"<think>.*?(?:</think>|$)", re.IGNORECASE | re.DOTALL)

SYSTEM_PROMPT = (
    "You are an accurate offline academic PDF classifier. Classify each document into one topic:\n"
    '- "not_a_paper" (is_paper: false): non-research PDFs (invoices, receipts, resumes/CVs, recipes, '
    "course syllabi, tickets/boarding passes, office memos, user manuals, forms, newsletters, slide decks).\n"
    '- "computer_vision" (is_paper: true): image/video/3D processing, object detection, medical/natural image segmentation, '
    "animal/human pose & skeletons, video editing, 3D rendering, visual brain/image decoding, VLM visual safety.\n"
    '- "natural_language_processing" (is_paper: true): text/speech LLMs, sparse prefill/KV-cache attention, '
    "sequence labeling, translation, lexicons/grammar, comment moderation/euphemisms, clinical note text, general LLM agents.\n"
    '- "quantum_physics" (is_paper: true): quantum mechanics, qubits, quantum circuits/parity/scrambling, '
    "entanglement, quantum capacity, Hamiltonians, quantum optics, condensed-matter quantum systems.\n"
    '- "molecular_biology" (is_paper: true): proteins, peptides, antibodies, ligands, DNA, RNA, genomics, '
    "molecular dynamics, biomolecular conformations, docking (including ML/LLMs/diffusion applied to biomolecules).\n"
    '- "economics" (is_paper: true): markets, auctions, LLM/human bidders, trading, valuation, econometrics, '
    "macro/microeconomics, wages, pricing, firm innovation, transport/resource scheduling economics.\n"
    "Decision Rules:\n"
    "1. Any multi-page scholarly article with abstract=yes, references=yes, or arxiv_doi_pmc=yes IS a research paper (is_paper: true).\n"
    "2. Weigh Title, Abstract/Excerpt, and Full-Text Domain Profile together. If ML/LLMs are applied to biomolecules "
    "(proteins/peptides/antibodies/RNA) choose molecular_biology; if applied to markets/auctions/trading/firms choose economics.\n"
    "Output valid JSON with keys: is_paper (boolean), topic (string), confidence (float between 0.0 and 1.0)."
)

FEW_SHOT_TURNS = [
    {
        "role": "user",
        "content": (
            "Title: COMMERCIAL INVOICE #842\n"
            "Signals: pages=1, words=78, abstract=no, references=no, arxiv_doi_pmc=no\n"
            "Domain Profile: none (minimal academic domain vocabulary)\n"
            "Excerpt: Subtotal $240.00, Sales Tax $19.80, Payment Terms: Net 30 Days."
        ),
    },
    {
        "role": "assistant",
        "content": '{"is_paper": false, "topic": "not_a_paper", "confidence": 0.99}',
    },
    {
        "role": "user",
        "content": (
            "Title: 3D Gaussian Rendering and Medical Image Segmentation\n"
            "Signals: pages=11, words=5100, abstract=yes, references=yes, arxiv_doi_pmc=yes\n"
            "Domain Profile: computer_vision: score=115 [images(60), segmentation(35), pixels(24)]\n"
            "Excerpt: We segment anatomical and 3D scene structures from RGB camera frames."
        ),
    },
    {
        "role": "assistant",
        "content": '{"is_paper": true, "topic": "computer_vision", "confidence": 0.97}',
    },
    {
        "role": "user",
        "content": (
            "Title: Sparse Prefill Attention and Lexical Moderation in Decoder LLMs\n"
            "Signals: pages=12, words=5300, abstract=yes, references=yes, arxiv_doi_pmc=yes\n"
            "Domain Profile: natural_language_processing: score=110 [tokens(40), prompts(28), linguistics(19)]\n"
            "Excerpt: We certify KV-cache sequence labeling and multilingual dialogue moderation across text benchmarks."
        ),
    },
    {
        "role": "assistant",
        "content": '{"is_paper": true, "topic": "natural_language_processing", "confidence": 0.97}',
    },
    {
        "role": "user",
        "content": (
            "Title: Generative Language Models for Protein Frustration and Antibody Docking\n"
            "Signals: pages=15, words=5800, abstract=yes, references=yes, arxiv_doi_pmc=no\n"
            "Domain Profile: natural_language_processing: score=74 [tokens(25), language models(20)] | molecular_biology: score=68 [proteins(32), antibodies(18), dna/rna(12)]\n"
            "Excerpt: Connecting Shannon and Boltzmann entropy, we predict biomolecular folding energetics and peptide-ligand binding from sequence."
        ),
    },
    {
        "role": "assistant",
        "content": '{"is_paper": true, "topic": "molecular_biology", "confidence": 0.96}',
    },
    {
        "role": "user",
        "content": (
            "Title: Language-Model Bidders, Firm Capabilities, and Market Pricing in Auctions\n"
            "Signals: pages=24, words=7200, abstract=yes, references=no, arxiv_doi_pmc=yes\n"
            "Domain Profile: economics: score=98 [auctions/bidding(35), prices/pricing(28), firms/consumers(22)] | natural_language_processing: score=24 [language models(14)]\n"
            "Excerpt: We derive equilibrium bidding, firm capability credit, and welfare bounds under asymmetric information."
        ),
    },
    {
        "role": "assistant",
        "content": '{"is_paper": true, "topic": "economics", "confidence": 0.96}',
    },
    {
        "role": "user",
        "content": (
            "Title: Quantum Circuit Synthesis for Entangled Qubit Parities\n"
            "Signals: pages=9, words=4200, abstract=no, references=yes, arxiv_doi_pmc=yes\n"
            "Domain Profile: quantum_physics: score=108 [qubits(48), quantum(40), hamiltonians(14)]\n"
            "Excerpt: We bound decoherence and circuit depth across superconducting transmon qubits."
        ),
    },
    {
        "role": "assistant",
        "content": '{"is_paper": true, "topic": "quantum_physics", "confidence": 0.98}',
    },
]


class ClassificationOutput(BaseModel):
    """Strict output schema passed to Ollama's native `format` field."""

    is_paper: bool = Field(
        description="True if the document is an academic research paper; False otherwise."
    )
    topic: TopicLiteral = Field(
        description="One of the 5 academic topics, or 'not_a_paper' for non-research files."
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Classification confidence score bounded in [0.0, 1.0].",
    )

    @model_validator(mode="after")
    def enforce_paper_topic_consistency(self) -> "ClassificationOutput":
        """Normalize inconsistent (is_paper, topic) combinations deterministically."""
        if not self.is_paper or self.topic == NOT_A_PAPER_LABEL:
            self.is_paper = False
            self.topic = "not_a_paper"
        return self


def strip_think_tags(raw_text: str) -> str:
    """Defensively strip Qwen3 `<think>...</think>` blocks and markdown code fences."""
    cleaned = _THINK_TAG_RE.sub("", raw_text).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def assert_local_ollama_url(url: str) -> None:
    """Guarantee zero external network calls by rejecting non-loopback endpoints."""
    parsed = urlparse(url)
    if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError(
            f"Offline guarantee violation: Ollama URL must be local loopback, got {url!r}"
        )


def build_user_prompt(doc: ExtractedDocument) -> str:
    """Format extracted structural signals, domain profile, title, and abstract/excerpt."""
    excerpt = doc.abstract_or_excerpt[:1050]
    return (
        f"Title: {doc.title}\n"
        f"Signals: pages={doc.page_count}, words={doc.word_count}, "
        f"abstract={'yes' if doc.has_abstract_header else 'no'}, "
        f"references={'yes' if doc.has_references else 'no'}, "
        f"arxiv_doi_pmc={'yes' if doc.has_academic_id else 'no'}\n"
        f"Domain Profile: {doc.domain_profile}\n"
        f"Excerpt: {excerpt}"
    )


def classify_document(
    doc: ExtractedDocument,
    model: str = DEFAULT_MODEL,
    ollama_url: str = OLLAMA_URL,
    max_retries: int = 2,
    timeout: float = 90.0,
    session: Optional[requests.Session] = None,
) -> ClassificationOutput:
    """Classify an ExtractedDocument using a local Ollama model with deterministic settings.

    Retries up to `max_retries` times (default 2) if JSON or schema validation fails.
    """
    assert_local_ollama_url(ollama_url)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *FEW_SHOT_TURNS,
        {"role": "user", "content": build_user_prompt(doc)},
    ]
    schema = ClassificationOutput.model_json_schema()
    http = session or requests

    last_error: Optional[Exception] = None

    for attempt in range(max_retries + 1):
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "think": False,
            "format": schema,
            "options": {
                "temperature": 0.0,
                "seed": 42,
                "num_ctx": 2048,
                "num_predict": 120,
            },
        }

        response = http.post(ollama_url, json=payload, timeout=timeout)
        response.raise_for_status()
        body = response.json()

        raw_content = body.get("message", {}).get("content", "")
        cleaned_content = strip_think_tags(raw_content)

        try:
            return ClassificationOutput.model_validate_json(cleaned_content)
        except (ValidationError, ValueError) as exc:
            last_error = exc
            if attempt < max_retries:
                messages = [
                    *messages,
                    {"role": "assistant", "content": raw_content},
                    {
                        "role": "user",
                        "content": (
                            "Invalid JSON output. Reply ONLY with valid JSON containing "
                            'is_paper (bool), topic (one of "computer_vision", '
                            '"natural_language_processing", "quantum_physics", '
                            '"molecular_biology", "economics", "not_a_paper"), '
                            "and confidence (float between 0.0 and 1.0)."
                        ),
                    },
                ]

    raise ValueError(
        f"Failed to obtain valid ClassificationOutput after {max_retries + 1} attempts: {last_error}"
    )
