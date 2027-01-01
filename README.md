# Offline Research Paper Sorting Pipeline

A reproducible, **100% offline research paper sorting pipeline** powered by a tiny local open-weight LLM via Ollama (`http://127.0.0.1:11434/api/chat`).

## Features & Guarantees

- **100% Offline Classification:** `run_pipeline.py` and `pipeline/classifier.py` strictly enforce loopback-only communication (`127.0.0.1` / `localhost`) and make **zero** external network or cloud API calls.
- **Deterministic Structured Output:** Uses `temperature: 0.0`, `seed: 42`, `num_ctx: 2048`, `num_predict: 120`, and strict Pydantic v2 JSON Schema output (`format` parameter on Ollama's native `/api/chat` endpoint). For Qwen3 models, `"think": false` is passed at the top level and any `<think>...</think>` blocks are defensively stripped.
- **Fixed 6-Class Taxonomy:**
  - `computer_vision`
  - `natural_language_processing`
  - `quantum_physics`
  - `molecular_biology`
  - `economics`
  - `not_a_paper`
- **Edge-Case Hardening:** Safely handles corrupt/zero-byte/non-PDF files, password-protected PDFs, blank/scanned image-only PDFs (`word_count < 15` short-circuit), sideways arXiv margin stamps & category-tag redaction, top-of-page boilerplate, multi-line titles, publisher cover sheets, broken font ligatures/`(cid:XX)`/hyphenated line breaks, very large PDFs (bounded front/back page scanning), and prompt-injection delimiters (`<document>...</document>`).

## Target Local Models

Smaller model size + higher Macro-F1 = higher score:

| Model Tag | Approximate Size (`ollama list`) | Role |
|---|---|---|
| `qwen2.5:0.5b` | ~398 MB | Ultra-tiny sub-1B baseline |
| `qwen3:0.6b` | ~523 MB | Default sub-1B target (`think: false`) |
| `qwen3.5:0.8b` | ~600–800 MB | Sub-1B candidate (if available in Ollama registry) |
| `qwen3:1.7b` | ~1.4 GB | Fallback only |

## Project Structure

```text
.
├── pipeline/
│   ├── __init__.py
│   ├── config.py          # Topics, paths, Ollama localhost URL, deterministic params
│   ├── extractor.py       # PyMuPDF title/abstract/structural signal extractor
│   └── classifier.py      # Pydantic v2 schema + Ollama /api/chat client + retry logic
├── scripts/
│   └── prepare_dataset.py # Online-only arXiv downloader + non-paper collector + shuffler
├── tests/
│   └── test_pipeline.py   # Pytest unit suite (extraction, edge cases, schema, sorting)
├── run_pipeline.py        # Offline CLI runner -> results.csv, sorted/<topic>/, run_metrics.json
├── evaluate.py            # Accuracy, Macro-F1, binary F1, error table, confusion_matrix.png
├── colab_setup.ipynb      # Google Colab GPU starter notebook
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Pull a Local Sub-1B Model in Ollama

```bash
ollama serve
ollama pull qwen3:0.6b
ollama pull qwen2.5:0.5b
```

### 3. Prepare the 110-PDF Dataset (Online Setup Step)

Place your 10 non-paper PDFs (e.g., invoice, resume, recipe, syllabus, ticket, memo, manual, form, newsletter, slides) in `data/non_papers_source/`, then run:

```bash
python scripts/prepare_dataset.py
```

If you want to test immediately with 10 synthetic non-paper PDFs before uploading real ones:

```bash
python scripts/prepare_dataset.py --generate-dummy-non-papers
```

This creates `data/raw/doc_001.pdf` through `data/raw/doc_110.pdf` (shuffled with `seed=42`) and writes a draft `ground_truth.csv` for manual hand-verification.

### 4. Run the 100% Offline Sorting Pipeline

```bash
python run_pipeline.py --model qwen3:0.6b --input-dir data/raw --output-csv results.csv --sorted-dir sorted
```

Outputs:
- `results.csv` (`filename,is_paper,title,topic,confidence`)
- `sorted/<topic>/` and `sorted/not_a_paper/`
- `run_metrics.json` (total runtime, extraction time, LLM time, `seconds_per_file`)

### 5. Evaluate & Generate Confusion Matrix

```bash
python evaluate.py
```

Outputs metrics (Overall Accuracy, 6-class Macro-F1, Binary `is_paper` F1, per-class report, Ollama model size, `seconds_per_file`), a misclassified files table, and a high-DPI `confusion_matrix.png`.

### 6. Run Unit Tests

```bash
pytest tests/test_pipeline.py -v
```

## Offline Proof

- `pipeline/classifier.py` validates `urlparse(ollama_url).hostname in {"127.0.0.1", "localhost", "::1"}` before every HTTP request and raises `ValueError` otherwise.
- `run_pipeline.py` only imports local modules (`pipeline.*`) and standard/local libraries; it can be run with Wi-Fi / internet completely disconnected once Ollama has pulled the model weights.
