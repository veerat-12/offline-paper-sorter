"""Central configuration for the 100% offline research paper sorting pipeline."""

from pathlib import Path
from typing import Final, List

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent

# Fixed topic taxonomy (5 academic topics + 1 non-paper class)
TOPICS: Final[List[str]] = [
    "computer_vision",
    "natural_language_processing",
    "quantum_physics",
    "molecular_biology",
    "economics",
]

NOT_A_PAPER_LABEL: Final[str] = "not_a_paper"

ALL_LABELS: Final[List[str]] = [*TOPICS, NOT_A_PAPER_LABEL]

# Mapping from arXiv primary categories to internal topic labels (used only in online dataset prep)
ARXIV_CATEGORY_MAP: Final[dict[str, str]] = {
    "cs.CV": "computer_vision",
    "cs.CL": "natural_language_processing",
    "quant-ph": "quantum_physics",
    "q-bio.BM": "molecular_biology",
    "econ.GN": "economics",
}

# Standard workspace paths
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
RAW_DATA_DIR: Final[Path] = DATA_DIR / "raw"
NON_PAPERS_SOURCE_DIR: Final[Path] = DATA_DIR / "non_papers_source"
SORTED_DIR: Final[Path] = PROJECT_ROOT / "sorted"

RESULTS_CSV_PATH: Final[Path] = PROJECT_ROOT / "results.csv"
GROUND_TRUTH_CSV_PATH: Final[Path] = PROJECT_ROOT / "ground_truth.csv"
RUN_METRICS_JSON_PATH: Final[Path] = PROJECT_ROOT / "run_metrics.json"
CONFUSION_MATRIX_PATH: Final[Path] = PROJECT_ROOT / "confusion_matrix.png"

# Local-only Ollama chat endpoint (zero external network calls during classification)
OLLAMA_URL: Final[str] = "http://127.0.0.1:11434/api/chat"
OLLAMA_TAGS_URL: Final[str] = "http://127.0.0.1:11434/api/tags"

DEFAULT_MODEL: Final[str] = "qwen3:0.6b"
CANDIDATE_MODELS: Final[List[str]] = [
    "qwen2.5:0.5b",
    "qwen3:0.6b",
    "qwen3.5:0.8b",
    "qwen3:1.7b",  # Fallback only
]

# Short-circuit threshold for unreadable or scanned/empty PDFs
MIN_WORD_COUNT_FOR_LLM: Final[int] = 15
EXCERPT_FALLBACK_CHARS: Final[int] = 1600
