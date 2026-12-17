"""PDF metadata, title, abstract, and structural signal extraction via PyMuPDF."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24.3 / 2.x
except ImportError:  # pragma: no cover
    import fitz  # Legacy PyMuPDF

from pipeline.config import EXCERPT_FALLBACK_CHARS

# Boilerplate/watermark patterns ignored during title detection in the upper 55% of page 1
_WATERMARK_OR_HEADER_RE = re.compile(
    r"^(?:"
    r"arxiv\s*:|"
    r"preprint\b|"
    r"under\s+review\b|"
    r"published\s+as\s+a\s+conference\s+paper\b|"
    r"accepted\s+(?:at|to|by|for)\b|"
    r"submitted\s+to\b|"
    r"page\s+\d+(?:\s+of\s+\d+)?$|"
    r"\d+$|"
    r"vol(?:ume)?\.?\s*\d+|"
    r"issn\b|isbn\b|doi\s*:|"
    r"https?://|"
    r"copyright\b|©"
    r")",
    re.IGNORECASE,
)

# Academic identifier regex: arXiv ID (new & legacy), DOI, or PubMed Central (PMC) ID
_ACADEMIC_ID_RE = re.compile(
    r"(?:"
    r"\barxiv\s*:\s*(?:\d{4}\.\d{4,5}|[a-z\-]+(?:\.[a-z]{2})?/\d{7})(?:v\d+)?\b|"
    r"\b(?:doi\s*:\s*|https?://(?:dx\.)?doi\.org/)?10\.\d{4,9}/[-._;()/:A-Za-z0-9]+\b|"
    r"\bPMC\d{5,9}\b"
    r")",
    re.IGNORECASE,
)

# Explicit Abstract section header detection and capture
_ABSTRACT_HEADER_RE = re.compile(
    r"(?:^|\n)\s*(?:a\s*b\s*s\s*t\s*r\s*a\s*c\s*t|abstract)(?:\s*[:.\-—]|\s*\n)",
    re.IGNORECASE,
)

_ABSTRACT_SECTION_RE = re.compile(
    r"(?:^|\n)\s*(?:a\s*b\s*s\s*t\s*r\s*a\s*c\s*t|abstract)\s*(?:[:.\-—]\s*|\n\s*)"
    r"(.+?)"
    r"(?=\n\s*(?:"
    r"(?:1|I)\.?\s*(?:Introduction|INTRODUCTION)\b|"
    r"Introduction\s*\n|"
    r"Keywords?\s*[:.\-—\n]|"
    r"Index\s+Terms\s*[:.\-—\n]|"
    r"CCS\s+Concepts\b|"
    r"JEL\s+Classification\b|"
    r"PACS\s+numbers\b|"
    r"1\s+[A-Z][a-z]+\b"
    r")|\Z)",
    re.IGNORECASE | re.DOTALL,
)

# References / Bibliography section detection
_REFERENCES_RE = re.compile(
    r"(?:^|\n)\s*(?:\d+\.?\s+|[IVX]+\.?\s+)?(?:references|bibliography|literature\s+cited|works\s+cited)\s*(?:\n|$)",
    re.IGNORECASE,
)

# Strip arXiv margin stamp lines before computing domain term frequencies (prevents category watermark leakage)
_ARXIV_STAMP_STRIP_RE = re.compile(r"arXiv\s*:\s*\S+(?:\s*\[[^\]]+\])?", re.IGNORECASE)

# Universal textbook & bibliography domain lexicons across the 5 target disciplines
_DOMAIN_LEXICONS: dict[str, List[Tuple[str, re.Pattern[str]]]] = {
    "computer_vision": [
        ("images", re.compile(r"\bimages?\b", re.IGNORECASE)),
        ("videos", re.compile(r"\bvideos?\b", re.IGNORECASE)),
        ("visual", re.compile(r"\bvisual\b", re.IGNORECASE)),
        ("pixels", re.compile(r"\bpixels?\b", re.IGNORECASE)),
        ("cameras", re.compile(r"\bcameras?\b", re.IGNORECASE)),
        ("segmentation", re.compile(r"\bsegmentation\b", re.IGNORECASE)),
        ("object detection", re.compile(r"\bobject\s+detection\b", re.IGNORECASE)),
        ("pose/skeleton", re.compile(r"\bpose\s+estimation\b|\bskeletons?\b", re.IGNORECASE)),
        (
            "3d/rendering",
            re.compile(
                r"\b3d\b|\brendering\b|\bradiance\b|\bnerf\b|\bgaussian\s+splatting\b",
                re.IGNORECASE,
            ),
        ),
        ("rgb", re.compile(r"\brgb\b", re.IGNORECASE)),
        (
            "vision venues",
            re.compile(r"\bimagenet\b|\bcoco\b|\bcvpr\b|\biccv\b|\beccv\b|\btpami\b", re.IGNORECASE),
        ),
        ("optical flow", re.compile(r"\boptical\s+flow\b", re.IGNORECASE)),
        ("computer vision", re.compile(r"\bcomputer\s+vision\b", re.IGNORECASE)),
        ("vlm", re.compile(r"\bvision[- ]language\b|\bvlms?\b", re.IGNORECASE)),
    ],
    "natural_language_processing": [
        ("natural language", re.compile(r"\bnatural\s+language\b", re.IGNORECASE)),
        ("language models", re.compile(r"\blanguage\s+models?\b|\bllms?\b", re.IGNORECASE)),
        ("tokens", re.compile(r"\btokens?\b|\btokenization\b", re.IGNORECASE)),
        ("prompts", re.compile(r"\bprompts?\b|\bprompting\b", re.IGNORECASE)),
        ("translation", re.compile(r"\btranslation\b|\bmultilingual\b", re.IGNORECASE)),
        (
            "linguistics",
            re.compile(
                r"\blinguistics?\b|\blexical\b|\blexicons?\b|\bgrammar\b|\bsyntax\b",
                re.IGNORECASE,
            ),
        ),
        (
            "semantics",
            re.compile(r"\bsemantics?\b|\bpragmatics?\b|\beuphemisms?\b", re.IGNORECASE),
        ),
        (
            "dialogue/speech",
            re.compile(r"\bdialogue\b|\bspeech\b|\bconversations?\b", re.IGNORECASE),
        ),
        ("text/corpus", re.compile(r"\btext\b|\bcorpora\b|\bcorpus\b", re.IGNORECASE)),
        (
            "llm attention/cache",
            re.compile(r"\bprefill\b|\bkv[- ]cache\b|\bsequence\s+labell?ing\b", re.IGNORECASE),
        ),
        (
            "nlp venues",
            re.compile(r"\bacl\b|\bemnlp\b|\bnaacl\b|\btacl\b|\bcoling\b", re.IGNORECASE),
        ),
    ],
    "quantum_physics": [
        ("quantum", re.compile(r"\bquantum\b", re.IGNORECASE)),
        ("qubits", re.compile(r"\bqubits?\b", re.IGNORECASE)),
        (
            "entanglement",
            re.compile(r"\bentanglement\b|\bentangled\b|\bbell\s+states?\b", re.IGNORECASE),
        ),
        ("hamiltonians", re.compile(r"\bhamiltonians?\b", re.IGNORECASE)),
        ("hilbert/unitary", re.compile(r"\bhilbert\b|\bunitary\b", re.IGNORECASE)),
        ("decoherence", re.compile(r"\bdecoherence\b|\blindblad\b", re.IGNORECASE)),
        ("pauli/stabilizer", re.compile(r"\bpauli\b|\bstabilizers?\b", re.IGNORECASE)),
        ("wavefunction", re.compile(r"\bwavefunctions?\b", re.IGNORECASE)),
        (
            "photons/superconducting",
            re.compile(r"\bphotons?\b|\bsuperconducting\b", re.IGNORECASE),
        ),
        ("quantum circuits", re.compile(r"\bquantum\s+circuits?\b", re.IGNORECASE)),
        (
            "phys. rev.",
            re.compile(r"\bphys\.?\s*rev\.?\s*(?:a|b|x|e|lett)\b", re.IGNORECASE),
        ),
    ],
    "molecular_biology": [
        ("proteins", re.compile(r"\bproteins?\b", re.IGNORECASE)),
        ("peptides", re.compile(r"\bpeptides?\b", re.IGNORECASE)),
        (
            "dna/rna",
            re.compile(r"\bdna\b|\brna\b|\bmrna\b|\bnucleic\s+acids?\b", re.IGNORECASE),
        ),
        ("amino acids", re.compile(r"\bamino\s+acids?\b|\bresidues?\b", re.IGNORECASE)),
        ("antibodies", re.compile(r"\bantibod(?:y|ies)\b|\bantigens?\b", re.IGNORECASE)),
        (
            "ligands/docking",
            re.compile(r"\bligands?\b|\bdocking\b|\bbinding\s+affinity\b", re.IGNORECASE),
        ),
        (
            "biomolecules",
            re.compile(r"\bbiomolecul(?:e|es|ar)\b|\bmolecular\s+dynamics\b", re.IGNORECASE),
        ),
        (
            "genomics",
            re.compile(r"\bgenom(?:e|es|ic|ics)\b|\bgenes?\b|\bcrispr\b", re.IGNORECASE),
        ),
        ("ribosomes/enzymes", re.compile(r"\bribosom(?:e|es|al)\b|\benzymes?\b", re.IGNORECASE)),
        ("pdb/alphafold", re.compile(r"\balphafold\b|\bpdb\b", re.IGNORECASE)),
    ],
    "economics": [
        ("economics", re.compile(r"\beconomics?\b|\beconomic\b", re.IGNORECASE)),
        ("econometrics", re.compile(r"\beconometrics?\b|\beconometric\b", re.IGNORECASE)),
        ("markets", re.compile(r"\bmarkets?\b", re.IGNORECASE)),
        ("prices/pricing", re.compile(r"\bprices?\b|\bpricing\b", re.IGNORECASE)),
        ("wages/labor", re.compile(r"\bwages?\b|\blabor\b|\bemployment\b", re.IGNORECASE)),
        ("welfare", re.compile(r"\bwelfare\b|\butility\b", re.IGNORECASE)),
        ("equilibrium", re.compile(r"\bequilibri(?:um|a)\b", re.IGNORECASE)),
        (
            "auctions/bidding",
            re.compile(r"\bauctions?\b|\bbidding\b|\bbidders?\b", re.IGNORECASE),
        ),
        (
            "macro/monetary",
            re.compile(
                r"\bfiscal\b|\bmonetary\b|\binflation\b|\bgdp\b|\bliquidity\b",
                re.IGNORECASE,
            ),
        ),
        (
            "firms/consumers",
            re.compile(r"\bfirms?\b|\bconsumers?\b|\bhouseholds?\b", re.IGNORECASE),
        ),
        ("trade/tariffs", re.compile(r"\btrade\b|\btariffs?\b", re.IGNORECASE)),
        (
            "econ venues",
            re.compile(
                r"\beconometrica\b|\bamerican\s+economic\s+review\b|"
                r"\bquarterly\s+journal\s+of\s+economics\b|"
                r"\bjournal\s+of\s+political\s+economy\b|\bnber\b|\bjel\b",
                re.IGNORECASE,
            ),
        ),
    ],
}


@dataclass
class ExtractedDocument:
    """Structured extraction output for a single PDF document."""

    filename: str
    title: str
    abstract_or_excerpt: str
    page_count: int
    word_count: int
    has_abstract_header: bool
    has_references: bool
    has_academic_id: bool
    domain_profile: str = "none"
    is_readable: bool = True
    error: Optional[str] = None


def _clean_whitespace(text: str) -> str:
    """Normalize hyphenated line breaks and collapse redundant whitespace."""
    # Rejoin words hyphenated across line breaks (e.g. "classifi-\ncation")
    text = re.sub(r"([A-Za-z])-\s*\n\s*([a-z])", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _is_boilerplate_line(text: str) -> bool:
    """Return True if a candidate line looks like a margin stamp, header, or noise."""
    stripped = text.strip()
    if len(stripped) < 3:
        return True
    # Must contain at least two alphabetic characters
    if sum(ch.isalpha() for ch in stripped) < 2:
        return True
    if _WATERMARK_OR_HEADER_RE.search(stripped):
        return True
    return False


def _extract_title_from_page1(page: fitz.Page) -> str:
    """Extract the largest font-size non-watermark horizontal text block in upper 55% of page 1."""
    page_height = float(page.rect.height) if page.rect.height > 0 else 792.0
    upper_cutoff = 0.55 * page_height

    try:
        text_dict = page.get_text("dict")
    except Exception:
        return "Untitled"

    # Collect candidate horizontal lines: (y0, y1, font_size, line_text)
    candidates: List[Tuple[float, float, float, str]] = []

    for block in text_dict.get("blocks", []):
        if block.get("type", 0) != 0:  # Only text blocks
            continue
        for line in block.get("lines", []):
            bbox = line.get("bbox", (0.0, 0.0, 0.0, 0.0))
            y0, y1 = float(bbox[1]), float(bbox[3])
            if y0 > upper_cutoff:
                continue

            # Ignore rotated margin stamps (e.g. vertical arXiv stamps have dir=(0, -1) or (0, 1))
            direction = line.get("dir", (1.0, 0.0))
            if abs(float(direction[1])) >= 0.15 or float(direction[0]) < 0.5:
                continue

            spans = line.get("spans", [])
            if not spans:
                continue

            span_texts: List[str] = []
            weighted_size_sum = 0.0
            alpha_count = 0

            for span in spans:
                s_text = span.get("text", "")
                if not s_text.strip():
                    continue
                span_texts.append(s_text)
                s_size = float(span.get("size", 0.0))
                s_alpha = max(1, sum(c.isalpha() for c in s_text))
                weighted_size_sum += s_size * s_alpha
                alpha_count += s_alpha

            line_text = re.sub(r"\s+", " ", " ".join(span_texts)).strip()
            if not line_text or _is_boilerplate_line(line_text):
                continue

            effective_size = weighted_size_sum / alpha_count if alpha_count > 0 else 0.0
            if effective_size <= 0.0:
                continue

            candidates.append((y0, y1, effective_size, line_text))

    if not candidates:
        # Fallback: first non-boilerplate horizontal line anywhere on page 1
        raw_lines = [ln.strip() for ln in page.get_text("text").splitlines() if ln.strip()]
        for ln in raw_lines:
            if not _is_boilerplate_line(ln):
                return ln[:220]
        return "Untitled"

    # Sort top-to-bottom by vertical position
    candidates.sort(key=lambda item: (round(item[0], 1), item[1]))
    max_font_size = max(item[2] for item in candidates)

    # Tolerance allows minor superscript/math span fluctuations within multi-line titles
    size_threshold = max(max_font_size - 0.75, max_font_size * 0.94)

    title_lines: List[str] = []
    last_y1: Optional[float] = None

    for y0, y1, size, text in candidates:
        if size >= size_threshold:
            if last_y1 is None:
                title_lines.append(text)
                last_y1 = y1
            else:
                vertical_gap = y0 - last_y1
                # Merge contiguous title lines; stop if another large block appears far below
                if vertical_gap <= max_font_size * 2.8:
                    title_lines.append(text)
                    last_y1 = max(last_y1, y1)
                else:
                    break
        elif title_lines and last_y1 is not None and (y0 - last_y1) > max_font_size * 1.2:
            # Once we've captured the main title block and moved into smaller body/author text, stop
            break

    title = re.sub(r"\s+", " ", " ".join(title_lines)).strip()

    # If the top largest-font title is a brief hook/quote (e.g. `"He deserved that."`),
    # append an immediately following subtitle line if present right below it.
    if title and len(title) < 28 and last_y1 is not None:
        for y0, y1, size, text in candidates:
            if y0 >= last_y1 - 1.0 and (y0 - last_y1) <= max_font_size * 2.2:
                if size >= max_font_size * 0.72 and text not in title_lines:
                    title = f"{title} {text}".strip()
                    break

    return title[:250] if title else "Untitled"


def _compute_domain_profile(full_text: str) -> str:
    """Summarize full-document + bibliography domain vocabulary hits without watermark leakage."""
    sanitized = _ARXIV_STAMP_STRIP_RE.sub("", full_text)
    scores: dict[str, int] = {}
    top_terms: dict[str, List[str]] = {}

    for topic, patterns in _DOMAIN_LEXICONS.items():
        matched_terms: List[Tuple[int, str]] = []
        distinct_groups = 0
        capped_hits = 0
        for label, rx in patterns:
            count = len(rx.findall(sanitized))
            if count > 0:
                distinct_groups += 1
                capped_hits += min(count, 25)
                matched_terms.append((count, label))
        matched_terms.sort(reverse=True)
        scores[topic] = capped_hits + 5 * distinct_groups
        top_terms[topic] = [f"{lbl}({cnt})" for cnt, lbl in matched_terms[:4]]

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    parts = [
        f"{topic}: score={sc} [{', '.join(top_terms[topic])}]"
        for topic, sc in ranked[:3]
        if sc >= 8
    ]
    return " | ".join(parts) if parts else "none (minimal academic domain vocabulary)"


def _extract_horizontal_page_text(page: fitz.Page) -> str:
    """Extract horizontal text from a page while filtering vertical margin stamps."""
    try:
        text_dict = page.get_text("dict")
    except Exception:
        return page.get_text("text")

    lines_out: List[str] = []
    for block in text_dict.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        block_lines: List[str] = []
        for line in block.get("lines", []):
            direction = line.get("dir", (1.0, 0.0))
            if abs(float(direction[1])) >= 0.15 or float(direction[0]) < 0.5:
                continue
            line_str = "".join(span.get("text", "") for span in line.get("spans", [])).strip()
            if line_str:
                block_lines.append(line_str)
        if block_lines:
            lines_out.append("\n".join(block_lines))

    return "\n\n".join(lines_out)


def _extract_abstract_or_excerpt(
    front_pages_text: str,
    fallback_limit: int = EXCERPT_FALLBACK_CHARS,
) -> Tuple[str, bool]:
    """Extract the Abstract section via regex, falling back to the first 1,600 cleaned chars."""
    has_header = bool(_ABSTRACT_HEADER_RE.search(front_pages_text))

    if has_header:
        match = _ABSTRACT_SECTION_RE.search(front_pages_text)
        if match:
            abstract_body = _clean_whitespace(match.group(1))
            abstract_body = re.sub(r"\s+", " ", abstract_body).strip()
            if len(abstract_body) >= 40:
                return abstract_body[:1800], True

    # Fallback: first 1,600 cleaned characters (crucial for non-papers & headerless abstracts)
    cleaned_full = _clean_whitespace(front_pages_text)
    cleaned_single_space = re.sub(r"\s+", " ", cleaned_full).strip()
    return cleaned_single_space[:fallback_limit], has_header


def extract_pdf_features(pdf_path: Path | str) -> ExtractedDocument:
    """Safely extract title, abstract/excerpt, and structural signals from a PDF file.

    Never raises on corrupt, encrypted, empty, or scanned PDFs.
    """
    path = Path(pdf_path)
    filename = path.name

    if not path.exists() or not path.is_file():
        return ExtractedDocument(
            filename=filename,
            title="Unreadable PDF",
            abstract_or_excerpt="",
            page_count=0,
            word_count=0,
            has_abstract_header=False,
            has_references=False,
            has_academic_id=False,
            is_readable=False,
            error="File does not exist",
        )

    doc: Optional[fitz.Document] = None
    try:
        doc = fitz.open(str(path))
        if doc.is_encrypted and not doc.authenticate(""):
            return ExtractedDocument(
                filename=filename,
                title="Encrypted PDF",
                abstract_or_excerpt="",
                page_count=0,
                word_count=0,
                has_abstract_header=False,
                has_references=False,
                has_academic_id=False,
                is_readable=False,
                error="Encrypted PDF requires password",
            )

        page_count = len(doc)
        if page_count == 0:
            return ExtractedDocument(
                filename=filename,
                title="Empty PDF",
                abstract_or_excerpt="",
                page_count=0,
                word_count=0,
                has_abstract_header=False,
                has_references=False,
                has_academic_id=False,
                is_readable=False,
                error="PDF contains zero pages",
            )

        title = _extract_title_from_page1(doc[0])

        # Collect raw page texts from front matter (first 10 pages) and back matter (last 3 pages)
        # to capture title/abstract, academic IDs, and References rapidly without scanning 80-page appendices.
        max_pages_to_scan = min(page_count, 10)
        raw_page_texts: List[str] = []
        for idx in range(max_pages_to_scan):
            try:
                raw_page_texts.append(doc[idx].get_text("text") or "")
            except Exception:
                raw_page_texts.append("")

        tail_texts: List[str] = []
        if page_count > max_pages_to_scan:
            for idx in range(max(max_pages_to_scan, page_count - 3), page_count):
                try:
                    tail_texts.append(doc[idx].get_text("text") or "")
                except Exception:
                    pass

        full_raw_text = "\n".join(raw_page_texts + tail_texts)
        words = full_raw_text.split()
        word_count = len(words)

        # Horizontal front-matter text (pages 1-2) avoids rotated arXiv stamps polluting excerpts
        front_pages_horizontal = "\n\n".join(
            _extract_horizontal_page_text(doc[idx]) for idx in range(min(page_count, 2))
        )
        if not front_pages_horizontal.strip():
            front_pages_horizontal = "\n\n".join(raw_page_texts[:2])

        abstract_or_excerpt, has_abstract_header = _extract_abstract_or_excerpt(
            front_pages_horizontal,
            fallback_limit=EXCERPT_FALLBACK_CHARS,
        )

        has_references = bool(_REFERENCES_RE.search(full_raw_text))
        has_academic_id = bool(_ACADEMIC_ID_RE.search(full_raw_text))
        domain_profile = _compute_domain_profile(full_raw_text)

        return ExtractedDocument(
            filename=filename,
            title=title,
            abstract_or_excerpt=abstract_or_excerpt,
            page_count=page_count,
            word_count=word_count,
            has_abstract_header=has_abstract_header,
            has_references=has_references,
            has_academic_id=has_academic_id,
            domain_profile=domain_profile,
            is_readable=True,
            error=None,
        )

    except Exception as exc:
        return ExtractedDocument(
            filename=filename,
            title="Corrupt PDF",
            abstract_or_excerpt="",
            page_count=0,
            word_count=0,
            has_abstract_header=False,
            has_references=False,
            has_academic_id=False,
            is_readable=False,
            error=str(exc),
        )
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass
