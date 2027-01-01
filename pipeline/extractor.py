"""Robust PDF text and structural signal extractor using PyMuPDF (fitz).

Handles real-world edge cases cleanly:
- Corrupt, truncated, zero-byte, non-PDF files renamed to .pdf
- Password-protected / encrypted PDFs
- Blank or scanned image-only PDFs (< 15 words), with CJK-aware word counting
- Rotated arXiv margin stamps and boilerplate headers (stripped to avoid topic leakage)
- Dominant-orientation detection so rotated/landscape scanned body pages are preserved
- True two-column layout block sorting (avoids interleaving left/right columns)
- Multi-line titles and publisher cover sheets (falls back to page 2 when page 1 is a cover)
- Extracts section headings, keywords/JEL/index terms, and non-paper structural cues
- Broken font encodings / ligatures / (cid:XX) tokens / hyphenated line breaks
- Very large PDFs (books/theses): bounds page scanning so runtime stays fast
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import fitz  # PyMuPDF

from pipeline.config import (
    EXCERPT_CHAR_LIMIT,
    MAX_BACK_PAGES_TO_SCAN,
    MAX_FRONT_PAGES_TO_SCAN,
)

# Regex patterns for structural signals
_ARXIV_ID_RE = re.compile(
    r"\barXiv\s*:\s*\d{4}\.\d{4,5}(?:v\d+)?(?:\s*\[[a-zA-Z\-]+(?:\.[a-zA-Z\-]+)?\])?",
    re.IGNORECASE,
)
_ARXIV_OLD_ID_RE = re.compile(
    r"\barXiv\s*:\s*[a-z\-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?",
    re.IGNORECASE,
)
_DOI_RE = re.compile(
    r"\b(?:doi\s*:\s*|https?://(?:dx\.)?doi\.org/)?10\.\d{4,9}/[-._;()/:A-Z0-9]+",
    re.IGNORECASE,
)
_PMC_RE = re.compile(r"\bPMC\d{5,9}\b", re.IGNORECASE)

# Strip arXiv category tags like "[cs.CV]" or "arXiv:2401.12345v1 [quant-ph]" so they don't leak labels
_ARXIV_LEAK_RE = re.compile(
    r"arXiv\s*:\s*(?:\d{4}\.\d{4,5}(?:v\d+)?|[a-z\-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?)"
    r"(?:\s*\[[^\]]+\])?(?:\s+\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})?",
    re.IGNORECASE,
)
_BRACKET_CAT_RE = re.compile(
    r"\[(?:cs|quant-ph|q-bio|econ|stat|math|physics|astro-ph|cond-mat|hep-[a-z]+)(?:\.[A-Za-z\-]+)?\]",
    re.IGNORECASE,
)

# Abstract header and section stop markers
_ABSTRACT_HEADER_RE = re.compile(
    r"(?:^|\n)\s*(?:A\s*B\s*S\s*T\s*R\s*A\s*C\s*T|Abstract|ABSTRACT|Summary|SUMMARY)\s*[:.\-—]?\s*",
    re.MULTILINE,
)
_ABSTRACT_END_RE = re.compile(
    r"\n\s*(?:"
    r"(?:1\.?\s+|I\.?\s+)?Introduction|"
    r"INTRODUCTION|"
    r"Keywords?\s*[:.\-—]|"
    r"Index\s+Terms\s*[:.\-—]|"
    r"CCS\s+Concepts|"
    r"JEL\s+Classification|"
    r"Significance|"
    r"1\.?\s+Background|"
    r"Contents"
    r")\b",
    re.IGNORECASE,
)

# Keywords / Index Terms / JEL Classification line extractor
_KEYWORDS_RE = re.compile(
    r"(?:^|\n)\s*(?:Keywords?|Index\s+Terms|JEL\s+Classification|Subject\s+Terms)\s*[:.\-—]\s*([^\n]{5,240})",
    re.IGNORECASE,
)

# References / bibliography markers
_REFERENCES_HEADER_RE = re.compile(
    r"(?:^|\n)\s*(?:\d+\.?\s+)?(?:References|REFERENCES|Bibliography|BIBLIOGRAPHY|Works\s+Cited|Literature\s+Cited)\s*(?:\n|$)",
    re.MULTILINE,
)

# Common section heading pattern (useful structural fingerprint for tiny LLMs)
_SECTION_HEADING_RE = re.compile(
    r"^(?:(?:\d+(?:\.\d+)?|[IVX]+)\.?\s+)?([A-Z][A-Za-z0-9 &/\-]{2,48})$"
)

# Non-paper structural cue patterns (high-precision indicators)
_NON_PAPER_CUE_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("invoice/billing", re.compile(r"\b(?:invoice\s*#|bill\s+to\s*:|total\s+amount\s+due|subtotal\s*:|remit\s+payment)\b", re.IGNORECASE)),
    ("resume/cv", re.compile(r"\b(?:curriculum\s+vitae|work\s+experience|selected\s+publications\s*&\s*projects|skills\s*:)\b", re.IGNORECASE)),
    ("syllabus/course", re.compile(r"\b(?:syllabus|office\s+hours\s*:|grading\s+breakdown|late\s+policy\s*:|midterm\s+exam)\b", re.IGNORECASE)),
    ("recipe", re.compile(r"\b(?:prep\s+time\s*:|cook\s+time\s*:|servings\s*:|ingredients\b.*\binstructions)\b", re.IGNORECASE | re.DOTALL)),
    ("ticket/boarding", re.compile(r"\b(?:boarding\s+pass|boarding\s+time|gate\s*:|seat\s*:|baggage\s+allowance|booking\s+ref)\b", re.IGNORECASE)),
    ("memo", re.compile(r"\b(?:internal\s+memorandum|action\s+items\s+for\s+employees)\b", re.IGNORECASE)),
    ("manual/warranty", re.compile(r"\b(?:user\s+manual|safety\s+precautions|troubleshooting|limited\s+.*warranty)\b", re.IGNORECASE)),
    ("form/application", re.compile(r"\b(?:application\s+form|applicant\s+signature|liability\s+waiver)\b", re.IGNORECASE)),
    ("newsletter", re.compile(r"\b(?:neighborhood\s+newsletter|community\s+updates|volunteers\s+needed)\b", re.IGNORECASE)),
    ("slide_deck", re.compile(r"\b(?:slide\s+1\s*:|executive\s+slide\s+deck|roadmap\s+review)\b", re.IGNORECASE)),
    ("patent", re.compile(r"\b(?:united\s+states\s+patent|patent\s+no\.|what\s+is\s+claimed\s+is|assignee\s*:|int\.\s*cl\.)\b", re.IGNORECASE)),
]

# Boilerplate lines to ignore when identifying the title on Page 1
_BOILERPLATE_LINE_RE = re.compile(
    r"^(?:"
    r"arXiv\s*:|"
    r"preprint\b|"
    r"under\s+review\b|"
    r"published\s+as\b|"
    r"accepted\s+(?:at|for|to)\b|"
    r"proceedings\s+of\b|"
    r"page\s+\d+(?:\s+of\s+\d+)?$|"
    r"copyright\b|©|"
    r"manuscript\b|"
    r"working\s+paper\b|"
    r"draft\b|"
    r"confidential\b|"
    r"doi\s*:|https?://|"
    r"issn\b|isbn\b|"
    r"vol(?:ume)?\.?\s*\d+|"
    r"journal\s+of\b|"
    r"transactions\s+on\b|"
    r"ieee\b|acm\b|springer\b|elsevier\b|nature\b|science\b|"
    r"research\s+article$|review\s+article$|original\s+article$|letter$|brief\s+report$"
    r")",
    re.IGNORECASE,
)

# Cover-sheet / download-notice heuristics (e.g., JSTOR, ResearchGate, publisher license page)
_COVER_SHEET_RE = re.compile(
    r"(?:"
    r"downloaded\s+from\b|"
    r"this\s+(?:article|content)\s+was\s+downloaded|"
    r"terms\s+and\s+conditions\s+of\s+use|"
    r"see\s+discussions,\s+stats,\s+and\s+author\s+profiles|"
    r"view\s+the\s+article\s+online|"
    r"jstor\s+is\s+a\s+not-for-profit|"
    r"provided\s+for\s+non-commercial\s+research|"
    r"author'?s?\s+personal\s+copy"
    r")",
    re.IGNORECASE,
)

# Broken encoding / ligature / hyphenation cleanup
_CID_RE = re.compile(r"\(cid:\d+\)")
_HYPHEN_LINEBREAK_RE = re.compile(r"([A-Za-z])-\s*\n\s*([a-z])")
_HYPHEN_SPACE_SPLIT_RE = re.compile(r"([A-Za-z]{3,})-\s+([a-z]{3,})")
_MULTI_SPACE_RE = re.compile(r"[ \t\r\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
# Word tokenizer that counts Latin/alphanumeric words AND individual CJK characters
_WORD_OR_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]|\b\w+\b")


@dataclass
class ExtractedDocument:
    """Structured extraction result for a single PDF file."""

    filename: str
    title: str
    abstract_or_excerpt: str
    page_count: int
    word_count: int
    has_abstract_header: bool
    has_references: bool
    has_academic_id: bool
    is_readable: bool = True
    error: Optional[str] = None
    keywords: str = ""
    section_headings: List[str] = field(default_factory=list)
    non_paper_cues: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def clean_text(text: str, strip_arxiv_leak: bool = True) -> str:
    """Normalize Unicode, fix broken ligatures/hyphenation, and strip (cid:XX) artifacts."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = cleaned.replace("\x00", " ")
    cleaned = _CID_RE.sub(" ", cleaned)
    cleaned = _HYPHEN_LINEBREAK_RE.sub(r"\1\2", cleaned)
    cleaned = _HYPHEN_SPACE_SPLIT_RE.sub(r"\1\2", cleaned)
    if strip_arxiv_leak:
        cleaned = _ARXIV_LEAK_RE.sub("", cleaned)
        cleaned = _BRACKET_CAT_RE.sub("", cleaned)
    cleaned = cleaned.replace("</document>", "[/document]").replace("<document>", "[document]")
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = re.sub(r" *\n *", "\n", cleaned)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def count_words(text: str) -> int:
    """Count words accurately across both whitespace-delimited and CJK languages."""
    if not text:
        return 0
    return len(_WORD_OR_CJK_RE.findall(text))


def _is_valid_pdf_header(path: Path) -> bool:
    """Verify file exists, is non-empty, and starts with a PDF magic header within first 1KB."""
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        with path.open("rb") as fh:
            head = fh.read(1024)
        return b"%PDF-" in head
    except OSError:
        return False


def _line_orientation(line: Dict[str, Any]) -> str:
    """Classify a PyMuPDF line as 'horizontal', 'vertical', or 'other'."""
    direction = line.get("dir")
    if not direction or len(direction) < 2:
        return "horizontal"
    dx, dy = abs(float(direction[0])), abs(float(direction[1]))
    if dx >= 0.85 and dy <= 0.35:
        return "horizontal"
    if dy >= 0.85 and dx <= 0.35:
        return "vertical"
    return "other"


def _dominant_page_orientation(page_dict: Dict[str, Any]) -> str:
    """Detect whether the body text on a page is horizontal or rotated 90° vertical."""
    horiz_chars = 0
    vert_chars = 0
    for block in page_dict.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        for line in block.get("lines", []):
            char_len = sum(len(s.get("text", "").strip()) for s in line.get("spans", []))
            orient = _line_orientation(line)
            if orient == "horizontal":
                horiz_chars += char_len
            elif orient == "vertical":
                vert_chars += char_len
    # Only treat page as rotated vertical if vertical text strongly dominates horizontal text
    if vert_chars > horiz_chars * 2 and vert_chars >= 80:
        return "vertical"
    return "horizontal"


def _sort_blocks_column_aware(
    blocks: List[Tuple[Tuple[float, float, float, float], str]],
    page_width: float,
) -> List[str]:
    """Sort text blocks respecting two-column academic layouts (left col then right col)."""
    if not blocks or page_width <= 0:
        return [b[1] for b in blocks]

    mid_x = page_width * 0.5
    header_blocks: List[Tuple[float, float, str]] = []
    left_blocks: List[Tuple[float, float, str]] = []
    right_blocks: List[Tuple[float, float, str]] = []
    full_width_lower: List[Tuple[float, float, str]] = []

    # Check if there are genuine two-column blocks (narrow blocks strictly left and right of center)
    narrow_left = sum(1 for (x0, _, x1, _), _ in blocks if x1 <= mid_x + page_width * 0.05)
    narrow_right = sum(1 for (x0, _, x1, _), _ in blocks if x0 >= mid_x - page_width * 0.05)
    is_two_column = narrow_left >= 2 and narrow_right >= 2

    if not is_two_column:
        blocks_sorted = sorted(blocks, key=lambda b: (round(b[0][1], 1), round(b[0][0], 1)))
        return [b[1] for b in blocks_sorted]

    # Find top y where two-column body starts
    col_start_y = min(
        y0
        for (x0, y0, x1, _), _ in blocks
        if x1 <= mid_x + page_width * 0.05 or x0 >= mid_x - page_width * 0.05
    )

    for (x0, y0, x1, _), text in blocks:
        width = x1 - x0
        if width > page_width * 0.62:
            if y0 <= col_start_y + 10:
                header_blocks.append((y0, x0, text))
            else:
                full_width_lower.append((y0, x0, text))
        elif (x0 + x1) * 0.5 < mid_x:
            left_blocks.append((y0, x0, text))
        else:
            right_blocks.append((y0, x0, text))

    header_blocks.sort()
    left_blocks.sort()
    right_blocks.sort()
    full_width_lower.sort()

    return (
        [t for _, _, t in header_blocks]
        + [t for _, _, t in left_blocks]
        + [t for _, _, t in right_blocks]
        + [t for _, _, t in full_width_lower]
    )


def _extract_page_text_clean_order(page: fitz.Page) -> str:
    """Extract text preserving dominant orientation (dropping margin stamps) and column order."""
    try:
        page_dict = page.get_text("dict")
    except Exception:
        return page.get_text("text") or ""

    dominant_orient = _dominant_page_orientation(page_dict)
    page_width = float(page.rect.width) if page.rect.width else 612.0

    collected_blocks: List[Tuple[Tuple[float, float, float, float], str]] = []
    for block in page_dict.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        block_lines: List[str] = []
        for line in block.get("lines", []):
            if _line_orientation(line) != dominant_orient:
                continue
            span_text = "".join(span.get("text", "") for span in line.get("spans", [])).strip()
            if span_text:
                block_lines.append(span_text)
        if block_lines:
            bbox = block.get("bbox", (0.0, 0.0, 0.0, 0.0))
            collected_blocks.append(
                ((float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])), "\n".join(block_lines))
            )

    if dominant_orient == "horizontal":
        ordered = _sort_blocks_column_aware(collected_blocks, page_width)
    else:
        ordered = [b[1] for b in collected_blocks]
    return "\n\n".join(ordered)


def _is_boilerplate_title_candidate(text: str) -> bool:
    """Filter out watermarks, page numbers, URLs, and header/publisher boilerplate."""
    stripped = text.strip()
    if not stripped:
        return True
    alnum = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", "", stripped)
    if len(alnum) < 3 or alnum.isdigit():
        return True
    if _BOILERPLATE_LINE_RE.match(stripped):
        return True
    if _ARXIV_ID_RE.search(stripped) or _ARXIV_OLD_ID_RE.search(stripped):
        return True
    if stripped.upper() in {"DRAFT", "SAMPLE", "CONFIDENTIAL", "PREPRINT", "WATERMARK", "COPY"}:
        return True
    return False


def _extract_title_from_page(page: fitz.Page) -> str:
    """Extract title as the largest font-size non-watermark block in the upper 55% of page."""
    try:
        page_dict = page.get_text("dict")
    except Exception:
        return ""

    dominant_orient = _dominant_page_orientation(page_dict)
    page_height = float(page.rect.height) if page.rect.height else 1.0
    upper_limit_y = page_height * 0.55

    candidates: List[Tuple[float, float, str]] = []  # (font_size, y0, text)

    for block in page_dict.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        bbox = block.get("bbox", (0, 0, 0, 0))
        if dominant_orient == "horizontal" and bbox[1] > upper_limit_y:
            continue
        for line in block.get("lines", []):
            if _line_orientation(line) != dominant_orient:
                continue
            line_bbox = line.get("bbox", bbox)
            if dominant_orient == "horizontal" and line_bbox[1] > upper_limit_y:
                continue
            spans = line.get("spans", [])
            if not spans:
                continue
            line_text = clean_text("".join(s.get("text", "") for s in spans), strip_arxiv_leak=True)
            line_text = re.sub(r"\s+", " ", line_text).strip()
            if not line_text or _is_boilerplate_title_candidate(line_text):
                continue
            non_empty_sizes = [float(s.get("size", 0.0)) for s in spans if s.get("text", "").strip()]
            if not non_empty_sizes:
                continue
            max_size = max(non_empty_sizes)
            if max_size > 48.0 and len(line_text.split()) <= 2:
                continue
            candidates.append((max_size, float(line_bbox[1]), line_text))

    if not candidates:
        return ""

    max_font_size = max(c[0] for c in candidates)
    tolerance = max(1.2, max_font_size * 0.10)
    title_lines = [c for c in candidates if (max_font_size - c[0]) <= tolerance]
    title_lines.sort(key=lambda item: item[1])

    merged: List[str] = [title_lines[0][2]]
    prev_y = title_lines[0][1]
    max_gap = max(max_font_size * 2.8, 45.0)
    for _, y0, text in title_lines[1:]:
        if (y0 - prev_y) <= max_gap and len(" ".join(merged)) < 260:
            merged.append(text)
            prev_y = y0
        else:
            break

    title = re.sub(r"\s+", " ", " ".join(merged)).strip()
    return title[:300]


def _looks_like_cover_sheet(page_text: str) -> bool:
    """Detect publisher cover sheets / license pages placed before the actual title page."""
    if not page_text:
        return False
    if _COVER_SHEET_RE.search(page_text):
        if not _ABSTRACT_HEADER_RE.search(page_text) and count_words(page_text) < 350:
            return True
    return False


def _extract_abstract(full_front_text: str) -> Tuple[str, bool]:
    """Extract Abstract section (plus intro context if short); fallback to first 1,600 chars."""
    match = _ABSTRACT_HEADER_RE.search(full_front_text)
    if match:
        after_header = full_front_text[match.end():].strip()
        end_match = _ABSTRACT_END_RE.search(after_header)
        if end_match and end_match.start() >= 80:
            abstract_text = after_header[: end_match.start()].strip()
            # If the abstract is short (< 700 chars), append a brief snippet of the following section
            if len(abstract_text) < 700:
                tail = after_header[end_match.start():].strip()
                combined = f"{abstract_text}\n\n{tail}"
                return combined[:EXCERPT_CHAR_LIMIT].strip(), True
        else:
            abstract_text = after_header[:EXCERPT_CHAR_LIMIT].strip()

        if len(abstract_text) >= 40:
            return abstract_text[:EXCERPT_CHAR_LIMIT], True

    return full_front_text[:EXCERPT_CHAR_LIMIT].strip(), False


def _extract_keywords(text: str) -> str:
    """Extract explicit Keywords / Index Terms / JEL Classification if present."""
    match = _KEYWORDS_RE.search(text)
    if not match:
        return ""
    kw = re.sub(r"\s+", " ", match.group(1)).strip()
    return kw[:220]


def _extract_section_headings(text: str, max_headings: int = 8) -> List[str]:
    """Extract up to `max_headings` short section headings as a document-structure fingerprint."""
    headings: List[str] = []
    seen = set()
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not (3 <= len(line) <= 55):
            continue
        if line.endswith(".") or line.endswith(","):
            continue
        m = _SECTION_HEADING_RE.match(line)
        if m:
            heading = m.group(1).strip()
            key = heading.lower()
            if key not in seen and len(heading.split()) <= 6:
                seen.add(key)
                headings.append(heading)
                if len(headings) >= max_headings:
                    break
    return headings


def _detect_non_paper_cues(text: str) -> List[str]:
    """Detect high-precision structural cues characteristic of non-research documents."""
    cues: List[str] = []
    for label, pattern in _NON_PAPER_CUE_PATTERNS:
        if pattern.search(text):
            cues.append(label)
    return cues[:4]


def extract_pdf(pdf_path: Union[str, Path]) -> ExtractedDocument:
    """Extract title, abstract/excerpt, and structural signals from a PDF safely."""
    path = Path(pdf_path)
    filename = path.name

    if not _is_valid_pdf_header(path):
        return ExtractedDocument(
            filename=filename,
            title="",
            abstract_or_excerpt="",
            page_count=0,
            word_count=0,
            has_abstract_header=False,
            has_references=False,
            has_academic_id=False,
            is_readable=False,
            error="Invalid, empty, or non-PDF file",
        )

    doc: Optional[fitz.Document] = None
    try:
        doc = fitz.open(str(path))
        if doc.is_encrypted and not doc.authenticate(""):
            return ExtractedDocument(
                filename=filename,
                title="",
                abstract_or_excerpt="",
                page_count=0,
                word_count=0,
                has_abstract_header=False,
                has_references=False,
                has_academic_id=False,
                is_readable=False,
                error="Password-protected or encrypted PDF",
            )

        page_count = len(doc)
        if page_count == 0:
            return ExtractedDocument(
                filename=filename,
                title="",
                abstract_or_excerpt="",
                page_count=0,
                word_count=0,
                has_abstract_header=False,
                has_references=False,
                has_academic_id=False,
                is_readable=False,
                error="PDF has zero pages",
            )

        front_end = min(page_count, MAX_FRONT_PAGES_TO_SCAN)
        front_raw_pages: List[str] = []
        front_clean_pages: List[str] = []

        for idx in range(front_end):
            page = doc[idx]
            front_raw_pages.append(page.get_text("text") or "")
            ordered_text = _extract_page_text_clean_order(page)
            front_clean_pages.append(clean_text(ordered_text, strip_arxiv_leak=True))

        title_page_idx = 0
        if page_count > 1 and _looks_like_cover_sheet(front_clean_pages[0]):
            title_page_idx = 1

        title = _extract_title_from_page(doc[title_page_idx])
        if not title and title_page_idx == 0 and page_count > 1:
            title = _extract_title_from_page(doc[1])

        relevant_front_clean = "\n\n".join(p for p in front_clean_pages[title_page_idx:] if p).strip()
        if not relevant_front_clean:
            relevant_front_clean = "\n\n".join(p for p in front_clean_pages if p).strip()

        abstract_or_excerpt, has_abstract_header = _extract_abstract(relevant_front_clean)
        keywords = _extract_keywords(relevant_front_clean)

        if not title and relevant_front_clean:
            first_line = relevant_front_clean.splitlines()[0].strip()
            if not _is_boilerplate_title_candidate(first_line):
                title = first_line[:200]

        back_start = max(front_end, page_count - MAX_BACK_PAGES_TO_SCAN)
        back_raw_pages: List[str] = []
        for idx in range(back_start, page_count):
            back_raw_pages.append(doc[idx].get_text("text") or "")

        all_scanned_raw = "\n".join(front_raw_pages + back_raw_pages)
        has_academic_id = bool(
            _ARXIV_ID_RE.search(all_scanned_raw)
            or _ARXIV_OLD_ID_RE.search(all_scanned_raw)
            or _DOI_RE.search(all_scanned_raw)
            or _PMC_RE.search(all_scanned_raw)
        )
        has_references = bool(_REFERENCES_HEADER_RE.search(all_scanned_raw))

        scanned_clean_text = relevant_front_clean
        if back_raw_pages:
            scanned_clean_text += "\n" + clean_text("\n".join(back_raw_pages), strip_arxiv_leak=True)

        word_count = count_words(scanned_clean_text)
        section_headings = _extract_section_headings(scanned_clean_text)
        non_paper_cues = _detect_non_paper_cues(relevant_front_clean)

        return ExtractedDocument(
            filename=filename,
            title=title,
            abstract_or_excerpt=abstract_or_excerpt,
            page_count=page_count,
            word_count=word_count,
            has_abstract_header=has_abstract_header,
            has_references=has_references,
            has_academic_id=has_academic_id,
            is_readable=True,
            error=None,
            keywords=keywords,
            section_headings=section_headings,
            non_paper_cues=non_paper_cues,
        )
    except Exception as exc:
        return ExtractedDocument(
            filename=filename,
            title="",
            abstract_or_excerpt="",
            page_count=0,
            word_count=0,
            has_abstract_header=False,
            has_references=False,
            has_academic_id=False,
            is_readable=False,
            error=f"Failed to parse PDF: {exc}",
        )
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass
