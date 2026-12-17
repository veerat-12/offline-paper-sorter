# 100% Offline Research Paper Sorting Pipeline — Benchmark Report

**Winning Model:** `qwen2.5:0.5b` (494.03M params, Q4_K_M, 0.397 GB) &nbsp;|&nbsp; **Accuracy:** 91.82% (Macro-F1: 0.9269) &nbsp;|&nbsp; **Hardware:** Tesla T4 GPU (Google Colab)

### 1. Pipeline Architecture & 100% Offline Verification
PyMuPDF (`pipeline/extractor.py`) extracts the largest horizontal upper-page-1 non-watermark title (ignoring rotated arXiv stamps), regex `Abstract` (or 1,600-char excerpt fallback), structural signals (`page_count`, `word_count`, `has_abstract_header`, `has_references`, `has_academic_id`), and a watermark-stripped full-document + bibliography domain profile, short-circuiting unreadable/`<15`-word PDFs to `not_a_paper`. Valid PDFs are classified via a balanced 6-shot prompt sent strictly to local Ollama (`http://127.0.0.1:11434/api/chat`) with Pydantic v2 JSON Schema (`format`), `temperature=0.0`, `seed=42`, `num_ctx=2048`, and `"think": false`. Loopback-only host validation (`assert_local_ollama_url`) and zero cloud SDKs guarantee 100% offline operation.

### 2. Sub-1B Model & Feature Ablation Comparison (110 PDFs: 100 arXiv + 10 Non-Papers)

| Model Name & Configuration | Parameters | Disk Size (GB) | Accuracy | Macro-F1 | `is_paper` F1 | Seconds/File |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen2.5:0.5b` (Winner, Q4_K_M + Domain Profile)** | **494.03M (0.49B)** | **0.397 GB** | **91.82%** | **0.9269** | **1.0000** | **0.97s** |
| `qwen3:0.6b` (Q4_K_M + Domain Profile) | 751.63M (0.75B) | 0.522 GB | 90.91% | 0.9060 | 0.9848 | 1.51s |

**Pareto Winner:** Full-document domain profiling + balanced 6-shot exemplars lifted `qwen2.5:0.5b` to **91.82% Accuracy / 0.9269 Macro-F1 / 1.0000 `is_paper` F1** at just **0.397 GB** (`0.97s/file` on Tesla T4 GPU; ~`0.15s` LLM latency/file), outperforming `qwen3:0.6b` across every metric at 24% smaller disk size.

![Winning Model Confusion Matrix](confusion_matrix.png)

### 3. Winning Model (`qwen2.5:0.5b`) Per-Class Performance

| Topic Class | Prec. | Rec. | F1 | N |
| :--- | :---: | :---: | :---: | :---: |
| `not_a_paper` | 1.00 | 1.00 | **1.000** | 10 |
| `economics` | 1.00 | 1.00 | **1.000** | 20 |
| `quantum_physics` | 1.00 | 0.90 | **0.947** | 20 |
| `molecular_biology` | 1.00 | 0.90 | **0.947** | 20 |
| `nat_lang_proc` | 0.94 | 0.75 | **0.833** | 20 |
| `computer_vision` | 0.71 | 1.00 | **0.833** | 20 |
| **Macro Avg / Total** | **0.94** | **0.93** | **0.927** | **110** |

**Zero Precision Leaks on 4 Classes:** `qwen2.5:0.5b` achieved **1.000 precision** across `not_a_paper`, `economics`, `quantum_physics`, and `molecular_biology` (`101/110` exact matches).

### 4. Concrete Error Analysis (`qwen2.5:0.5b` — Only 9/110 Misclassifications)

- **Multimodal & Visual-Context NLP Papers (`doc_008.pdf`, `doc_009.pdf`, `doc_012.pdf`, `doc_037.pdf`, `doc_086.pdf`):** `cs.CL` papers evaluating language models on visual diagrams, video-platform comment moderation, false-photograph probes, or headerless APS layouts shifted to `computer_vision` due to visual context cues and first-exemplar tie-breaking.
- **Experimental Quantum Imaging & Headerless Capacity (`doc_026.pdf`, `doc_079.pdf`):** `doc_026.pdf` (*"Overcoming Thermal Noise with Quantum Imaging with Undetected Photons"*) accumulated higher camera/image body frequency than quantum terms, while headerless `doc_079.pdf` (*"Single-letter quantum capacity..."*) defaulted to `computer_vision`.
- **Cross-Disciplinary Biomolecule Architectures (`doc_019.pdf`, `doc_022.pdf`):** `doc_019.pdf` (*"Boltzmann Is All You Need"*) opens with 1877 Boltzmann/Shannon statistical entropy history (`→ computer_vision`), while `doc_022.pdf` (*"Retrieval-Augmented Activation Steering for Fine-Grained Molecule Editing"*) uses LLM activation-steering terminology without protein/DNA terms (`→ natural_language_processing`).
