# 100% Offline Research Paper Sorting Pipeline (Sub-1B Ollama LLMs)

A deterministic, reproducible, **100% offline research paper classification and folder-sorting pipeline** powered by tiny open-weight language models running locally via Ollama (`http://127.0.0.1:11434/api/chat`).

---

## Winning Model Recommendation & Final Benchmark Results

**Recommended Winning Model:** **`qwen2.5:0.5b`** (`494.03M` parameters, `Q4_K_M` quantization, `397 MB` / `0.397 GB` disk footprint).

- **Why `qwen2.5:0.5b` Wins the Size-vs-Macro-F1 Trade-Off:** Paired with full-document + bibliography domain profiling and balanced 6-class conversational exemplars, **`qwen2.5:0.5b` (`0.397 GB`)** is **24% smaller on disk (`397 MB` vs. `522 MB`) and 34% smaller in parameter count (`494M` vs. `752M`)** than `qwen3:0.6b`, while achieving **91.82% Overall Accuracy (`101/110`)**, **0.9269 6-Class Macro-F1** (vs. `0.9060` for `qwen3:0.6b`), **perfect `1.0000` Binary `is_paper` F1** (`10/10` non-papers and `100/100` papers separated with zero binary errors), and **0.97s/file** throughput on a Google Colab Tesla T4 GPU (~`0.15s` LLM time per PDF after initial model load).

### Benchmark Hardware & Runtime Environment

| Specification | Exact Value |
| :--- | :--- |
| **GPU (Colab Benchmark)** | NVIDIA Tesla T4 (`15,360 MiB` VRAM, Driver `580.82.07`, CUDA `13.0`, Google Colab) |
| **CPU Verification** | Also verified 100% offline on 2-core Intel Core i3-1115G4 CPU (`8 GB` RAM, no GPU, `4.19s/file`) |
| **Inference Settings** | `temperature: 0.0`, `seed: 42`, `num_ctx: 2048`, `num_predict: 120`, `"think": false`, Pydantic v2 JSON Schema |

### Sub-1B Model Comparison Summary (110 Shuffled PDFs: 100 arXiv + 10 Non-Papers, Tesla T4 GPU)

| Model Configuration | Parameters | Quantization | Disk Size | Accuracy | 6-Class Macro-F1 | Binary `is_paper` F1 | Seconds / File |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen2.5:0.5b` (Winner — Full-Text Profile + 6-Shot)** | **494.03M** | **`Q4_K_M`** | **397 MB (0.397 GB)** | **91.82%** | **0.9269** | **1.0000** | **0.97s** |
| `qwen3:0.6b` (Full-Text Profile + 6-Shot) | 751.63M | `Q4_K_M` | 522 MB (0.522 GB) | 90.91% | 0.9060 | 0.9848 | 1.51s |

### Winning Model (`qwen2.5:0.5b`) Per-Class Performance (Tesla T4 GPU)

| Class Label | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `computer_vision` (`cs.CV`) | 0.7143 | 1.0000 | 0.8333 | 20 |
| `natural_language_processing` (`cs.CL`) | 0.9375 | 0.7500 | 0.8333 | 20 |
| `quantum_physics` (`quant-ph`) | 1.0000 | 0.9000 | 0.9474 | 20 |
| `molecular_biology` (`q-bio.BM`) | 1.0000 | 0.9000 | 0.9474 | 20 |
| `economics` (`econ.GN`) | 1.0000 | 1.0000 | **1.0000** | 20 |
| `not_a_paper` (Non-research PDFs) | 1.0000 | 1.0000 | **1.0000** | 10 |
| **Macro Average / Total** | **0.9420** | **0.9250** | **0.9269** | **110** |

---

## Architecture & Offline Guarantee Proof

1. **Layout-Aware PDF Feature & Domain Profile Extraction (`pipeline/extractor.py`):** PyMuPDF (`pymupdf`) extracts the largest horizontal (`|dir_y| < 0.15`) non-watermark title block in the upper 55% of page 1 (ignoring rotated vertical `arXiv:` margin stamps and `Preprint`/`Page` headers, while merging subtitles below short callout hooks), isolates the `Abstract` section via regex (falling back to 1,600 cleaned characters), computes structural signals (`page_count`, `word_count`, `has_abstract_header`, `has_references`, `has_academic_id`), and summarizes full-document + bibliography domain vocabulary hits across front/back matter (with `arXiv:` stamps stripped to prevent category watermark leakage). Unreadable or `< 15`-word PDFs short-circuit directly to `not_a_paper`.
2. **Zero External Network Calls (`pipeline/classifier.py` & `run_pipeline.py`):**
   - `requirements.txt` contains zero cloud AI SDKs (`pymupdf`, `pydantic`, `requests`, `pandas`, `scikit-learn`, `matplotlib`, `pytest`).
   - `assert_local_ollama_url()` parses `OLLAMA_URL` (`http://127.0.0.1:11434/api/chat`) and raises `ValueError` on any non-loopback host (`127.0.0.1`, `localhost`, `::1`).
   - `ClassificationOutput` normalizes `is_paper == False` or `topic == "not_a_paper"` to `(is_paper=False, topic="not_a_paper")` via Pydantic v2 `@model_validator` and passes `ClassificationOutput.model_json_schema()` to Ollama's native `format` grammar sampler.

---

## Directory Structure

```text
PAPER SORTER/
├── README.md                  # Setup guide, offline proof, hardware specs & winning metrics
├── report.md                  # Concise 1-page markdown benchmark & error-analysis report
├── report.pdf                 # Strictly 1-page publication-ready PDF submission report
├── requirements.txt           # Minimal offline-ready Python dependencies
├── colab_setup.ipynb          # Turnkey Google Colab T4 GPU notebook
├── run_pipeline.py            # 100% offline classification & folder-sorting CLI
├── evaluate.py                # Metrics, misclassified table & 300-DPI confusion_matrix.png
├── ground_truth.csv           # Shuffled 110-document ground truth labels
├── results.csv                # Winning model (qwen2.5:0.5b) predictions for doc_001..doc_110.pdf
├── run_metrics.json           # Timing breakdown & seconds_per_file for winning run
├── confusion_matrix.png       # 300-DPI confusion matrix for winning model (qwen2.5:0.5b)
├── sorted/                    # 110 PDFs sorted into 6 topic subfolders by qwen2.5:0.5b
├── pipeline/
│   ├── __init__.py
│   ├── config.py
│   ├── extractor.py
│   └── classifier.py
├── scripts/
│   ├── prepare_dataset.py     # Online-only arXiv single-category fetcher & deterministic shuffler
│   └── generate_report_pdf.py # Single-page PDF generator for report.pdf
├── tests/
│   └── test_pipeline.py       # Offline pytest unit & integration suite (6/6 passing)
└── data/
    ├── non_papers_source/     # 10 non-paper source PDFs
    └── raw/                   # Shuffled doc_001.pdf .. doc_110.pdf
```

---

## Reproduction Commands

```powershell
# 1. Install dependencies & pull sub-1B models (one-time setup)
python -m pip install -r requirements.txt
ollama pull qwen2.5:0.5b
ollama pull qwen3:0.6b

# 2. Prepare shuffled 110-PDF dataset (100 single-topic arXiv papers + 10 non-papers)
python scripts/prepare_dataset.py

# 3. Run 100% offline classification & sorting with the winning 397 MB model (Wi-Fi/Ethernet can be off)
python run_pipeline.py --model qwen2.5:0.5b

# 4. Evaluate metrics, error-analysis table, and save 300-DPI confusion_matrix.png
python evaluate.py

# 5. Run unit test suite & regenerate 1-page submission report
python -m pytest tests/test_pipeline.py -v
python scripts/generate_report_pdf.py
```
