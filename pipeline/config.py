"""Central configuration for the offline research paper sorting pipeline."""

from pathlib import Path
from typing import Dict, List

# Fixed 5 research topics + non-paper label
TOPICS: List[str] = [
    "computer_vision",
    "natural_language_processing",
    "quantum_physics",
    "molecular_biology",
    "economics",
]

NOT_A_PAPER_LABEL: str = "not_a_paper"
ALL_LABELS: List[str] = TOPICS + [NOT_A_PAPER_LABEL]

# Mapping from arXiv primary category to our fixed topic labels (used only in online dataset prep)
ARXIV_CATEGORY_TO_TOPIC: Dict[str, str] = {
    "cs.CV": "computer_vision",
    "cs.CL": "natural_language_processing",
    "quant-ph": "quantum_physics",
    "q-bio.BM": "molecular_biology",
    "econ.GN": "economics",
}

# Project paths (relative to repository root)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
NON_PAPERS_SOURCE_DIR: Path = DATA_DIR / "non_papers_source"
SORTED_DIR: Path = PROJECT_ROOT / "sorted"
RESULTS_CSV: Path = PROJECT_ROOT / "results.csv"
GROUND_TRUTH_CSV: Path = PROJECT_ROOT / "ground_truth.csv"
RUN_METRICS_JSON: Path = PROJECT_ROOT / "run_metrics.json"
CONFUSION_MATRIX_PNG: Path = PROJECT_ROOT / "confusion_matrix.png"

# Local Ollama endpoint (100% offline guarantee: localhost loopback only)
OLLAMA_URL: str = "http://127.0.0.1:11434/api/chat"
DEFAULT_MODEL: str = "qwen3:0.6b"

# Deterministic LLM inference parameters
LLM_TEMPERATURE: float = 0.0
LLM_SEED: int = 42
LLM_NUM_CTX: int = 2048
LLM_NUM_PREDICT: int = 120
LLM_TIMEOUT_SECONDS: int = 120
LLM_MAX_RETRIES: int = 2

# Extraction thresholds
MIN_READABLE_WORDS: int = 15
EXCERPT_CHAR_LIMIT: int = 1600
MAX_FRONT_PAGES_TO_SCAN: int = 5
MAX_BACK_PAGES_TO_SCAN: int = 3
