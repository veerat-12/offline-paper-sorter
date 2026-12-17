"""Generate a strictly single-page, publication-grade `report.pdf` using PyMuPDF."""

from __future__ import annotations

from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFUSION_MATRIX_PNG = PROJECT_ROOT / "confusion_matrix.png"
OUTPUT_PDF = PROJECT_ROOT / "report.pdf"

CSS = """
body {
    font-family: sans-serif;
    color: #111827;
    margin: 0;
    padding: 0;
}
h1 {
    font-size: 14.5pt;
    font-weight: bold;
    color: #0f172a;
    margin: 0 0 2.5pt 0;
}
.subtitle {
    font-size: 8.3pt;
    color: #334155;
    margin: 0;
}
h2 {
    font-size: 9.8pt;
    font-weight: bold;
    color: #1e3a8a;
    margin: 0 0 3.5pt 0;
    border-bottom: 0.8pt solid #cbd5e1;
    padding-bottom: 1.8pt;
}
p {
    font-size: 8.25pt;
    line-height: 1.28;
    margin: 0 0 3pt 0;
}
table {
    width: 100%;
    border-collapse: collapse;
    font-size: 8.0pt;
    margin-top: 2pt;
    margin-bottom: 3.5pt;
}
th {
    background-color: #1e3a8a;
    color: #ffffff;
    font-weight: bold;
    padding: 3.5pt 4pt;
    border: 0.5pt solid #1e3a8a;
    text-align: center;
}
td {
    padding: 3.2pt 4pt;
    border: 0.5pt solid #cbd5e1;
    text-align: center;
}
td.left, th.left {
    text-align: left;
}
tr.winner td {
    background-color: #eff6ff;
    font-weight: bold;
    color: #0f172a;
}
ul {
    margin: 2.5pt 0 0 13pt;
    padding: 0;
}
li {
    font-size: 8.25pt;
    line-height: 1.32;
    margin-bottom: 4.5pt;
}
code {
    font-family: monospace;
    font-size: 7.7pt;
    background-color: #f1f5f9;
    padding: 0.4pt 2pt;
}
"""


def build_single_page_report(
    output_pdf: Path = OUTPUT_PDF,
    confusion_matrix_png: Path = CONFUSION_MATRIX_PNG,
) -> Path:
    if not confusion_matrix_png.is_file():
        raise FileNotFoundError(f"Missing confusion matrix image: {confusion_matrix_png}")

    doc = fitz.open()
    # US Letter portrait: 612 x 792 pt (strictly 1 page)
    page = doc.new_page(width=612, height=792)

    # Top accent bar
    page.draw_rect(
        fitz.Rect(28, 22, 584, 25),
        color=(0.118, 0.227, 0.541),
        fill=(0.118, 0.227, 0.541),
    )

    # 1. Header block
    header_html = """
    <h1>100% Offline Research Paper Sorting Pipeline &mdash; Benchmark Report</h1>
    <p class="subtitle">
        <b>Winning Model:</b> <code>qwen2.5:0.5b</code> (494.03M params, Q4_K_M, 0.397 GB) &nbsp;|&nbsp;
        <b>Accuracy:</b> 91.82% (Macro-F1: 0.9269) &nbsp;|&nbsp;
        <b>Hardware:</b> Tesla T4 GPU (Google Colab)
    </p>
    """
    r_head = page.insert_htmlbox(fitz.Rect(28, 29, 584, 68), header_html, css=CSS)
    assert r_head[0] >= 0, f"Header overflowed: {r_head}"

    # 2. Architecture & Offline Verification Note (strictly <= 5 lines)
    arch_html = """
    <h2>1. Pipeline Architecture &amp; 100% Offline Verification</h2>
    <p>
        PyMuPDF (<code>pipeline/extractor.py</code>) extracts the largest horizontal upper-page-1 non-watermark title (ignoring rotated arXiv stamps), regex <code>Abstract</code> (or 1,600-char excerpt fallback), structural signals (<code>page_count</code>, <code>word_count</code>, <code>has_abstract_header</code>, <code>has_references</code>, <code>has_academic_id</code>), and a watermark-stripped full-document + bibliography domain profile, short-circuiting unreadable/<code>&lt;15</code>-word PDFs to <code>not_a_paper</code>. Valid PDFs are classified via a balanced 6-shot prompt sent strictly to local Ollama (<code>http://127.0.0.1:11434/api/chat</code>) with Pydantic v2 JSON Schema (<code>format</code>), <code>temperature=0.0</code>, <code>seed=42</code>, <code>num_ctx=2048</code>, and <code>"think": false</code>. Loopback-only host validation (<code>assert_local_ollama_url</code>) and zero cloud SDKs guarantee 100% offline operation.
    </p>
    """
    r_arch = page.insert_htmlbox(fitz.Rect(28, 70, 584, 144), arch_html, css=CSS)
    assert r_arch[0] >= 0, f"Architecture section overflowed: {r_arch}"

    # 3. Sub-1B Model Comparison Table
    table_html = """
    <h2>2. Sub-1B Model &amp; Feature Ablation Comparison (110 PDFs: 100 arXiv + 10 Non-Papers)</h2>
    <table>
        <tr>
            <th class="left">Model Name &amp; Configuration</th>
            <th>Parameters</th>
            <th>Disk Size (GB)</th>
            <th>Accuracy</th>
            <th>Macro-F1</th>
            <th>is_paper F1</th>
            <th>Seconds/File</th>
        </tr>
        <tr class="winner">
            <td class="left">qwen2.5:0.5b (Winner, Q4_K_M + Domain Profile)</td>
            <td>494.03M (0.49B)</td>
            <td>0.397 GB</td>
            <td>91.82%</td>
            <td>0.9269</td>
            <td>1.0000</td>
            <td>0.97s</td>
        </tr>
        <tr>
            <td class="left">qwen3:0.6b (Q4_K_M + Domain Profile)</td>
            <td>751.63M (0.75B)</td>
            <td>0.522 GB</td>
            <td>90.91%</td>
            <td>0.9060</td>
            <td>0.9848</td>
            <td>1.51s</td>
        </tr>
    </table>
    <p>
        <b>Pareto Winner:</b> Full-document domain profiling + balanced 6-shot exemplars lifted <code>qwen2.5:0.5b</code> to <b>91.82% Accuracy / 0.9269 Macro-F1 / 1.0000 <code>is_paper</code> F1</b> at just <b>0.397 GB</b> (<code>0.97s/file</code> on Tesla T4 GPU; ~<code>0.15s</code> LLM latency/file), outperforming <code>qwen3:0.6b</code> at 24% smaller disk size.
    </p>
    """
    r_table = page.insert_htmlbox(fitz.Rect(28, 147, 584, 256), table_html, css=CSS)
    assert r_table[0] >= 0, f"Results table overflowed: {r_table}"

    # 4. Middle Two-Column Band: 91.82% Confusion Matrix (Left) + Per-Class F1 Table (Right)
    cm_title_html = "<h2>3. Winning Model (<code>qwen2.5:0.5b</code>) Confusion Matrix &amp; Class F1</h2>"
    r_cm_head = page.insert_htmlbox(fitz.Rect(28, 260, 584, 279), cm_title_html, css=CSS)
    assert r_cm_head[0] >= 0

    page.insert_image(
        fitz.Rect(28, 281, 344, 545),
        filename=str(confusion_matrix_png),
        keep_proportion=True,
    )

    per_class_html = """
    <table>
        <tr>
            <th class="left">Topic Class</th>
            <th>Prec.</th>
            <th>Rec.</th>
            <th>F1</th>
            <th>N</th>
        </tr>
        <tr>
            <td class="left">not_a_paper</td>
            <td>1.00</td>
            <td>1.00</td>
            <td><b>1.000</b></td>
            <td>10</td>
        </tr>
        <tr>
            <td class="left">economics</td>
            <td>1.00</td>
            <td>1.00</td>
            <td><b>1.000</b></td>
            <td>20</td>
        </tr>
        <tr>
            <td class="left">quantum_physics</td>
            <td>1.00</td>
            <td>0.90</td>
            <td><b>0.947</b></td>
            <td>20</td>
        </tr>
        <tr>
            <td class="left">molecular_biology</td>
            <td>1.00</td>
            <td>0.90</td>
            <td><b>0.947</b></td>
            <td>20</td>
        </tr>
        <tr>
            <td class="left">nat_lang_proc</td>
            <td>0.94</td>
            <td>0.75</td>
            <td><b>0.833</b></td>
            <td>20</td>
        </tr>
        <tr>
            <td class="left">computer_vision</td>
            <td>0.71</td>
            <td>1.00</td>
            <td><b>0.833</b></td>
            <td>20</td>
        </tr>
        <tr class="winner">
            <td class="left">Macro Avg / Total</td>
            <td>0.94</td>
            <td>0.93</td>
            <td>0.927</td>
            <td>110</td>
        </tr>
    </table>
    <p style="font-size: 7.8pt; color: #334155; margin-top: 4pt;">
        <b>Zero Precision Leaks on 4 Classes:</b> <code>qwen2.5:0.5b</code> achieved <b>1.000 precision</b> across <code>not_a_paper</code>, <code>economics</code>, <code>quantum_physics</code>, and <code>molecular_biology</code>, with <code>101/110</code> total exact matches.
    </p>
    """
    r_pc = page.insert_htmlbox(fitz.Rect(352, 285, 584, 545), per_class_html, css=CSS)
    assert r_pc[0] >= 0, f"Per-class summary overflowed: {r_pc}"

    # 5. Concrete Error Analysis (all 9 misclassified files from Cell 6)
    err_html = """
    <h2>4. Concrete Error Analysis (<code>qwen2.5:0.5b</code> &mdash; Only 9/110 Misclassifications)</h2>
    <ul>
        <li><b>Multimodal &amp; Visual-Context NLP Papers (<code>doc_008.pdf</code>, <code>doc_009.pdf</code>, <code>doc_012.pdf</code>, <code>doc_037.pdf</code>, <code>doc_086.pdf</code>):</b> <code>cs.CL</code> papers evaluating language models on Bangla geometric diagrams (<code>doc_008.pdf</code>), video-platform comment moderation (<code>doc_009.pdf</code>), false-photograph belief probes (<code>doc_012.pdf</code>), or headerless APS/prototype representations (<code>doc_037.pdf</code>, <code>doc_086.pdf</code>) shifted to <code>computer_vision</code> due to prominent visual context cues.</li>
        <li><b>Experimental Quantum Imaging &amp; Headerless Capacity (<code>doc_026.pdf</code>, <code>doc_079.pdf</code>):</b> <code>doc_026.pdf</code> (<i>"Overcoming Thermal Noise with Quantum Imaging with Undetected Photons"</i>) accumulated higher camera/image body term frequency (<code>score=69</code>) than quantum terms (<code>score=61</code>), while headerless <code>doc_079.pdf</code> (<i>"Single-letter quantum capacity..."</i>) defaulted to <code>computer_vision</code>.</li>
        <li><b>Cross-Disciplinary Biomolecule Architectures (<code>doc_019.pdf</code>, <code>doc_022.pdf</code>):</b> <code>doc_019.pdf</code> (<i>"Boltzmann Is All You Need"</i>) opens with 1877 Boltzmann/Shannon statistical entropy derivations before biological sequences (<code>&rarr; computer_vision</code>), while <code>doc_022.pdf</code> (<i>"Retrieval-Augmented Activation Steering for Fine-Grained Molecule Editing"</i>) uses pure LLM activation-steering terminology without protein/DNA terms (<code>&rarr; natural_language_processing</code>).</li>
    </ul>
    """
    r_err = page.insert_htmlbox(fitz.Rect(28, 550, 584, 772), err_html, css=CSS)
    assert r_err[0] >= 0, f"Error analysis section overflowed: {r_err}"

    assert len(doc) == 1, f"Expected strictly 1 page, got {len(doc)}"
    doc.save(str(output_pdf), deflate=True)
    doc.close()
    return output_pdf


if __name__ == "__main__":
    out = build_single_page_report()
    with fitz.open(str(out)) as check_doc:
        print(f"Generated {out} ({len(check_doc)} page, {out.stat().st_size:,} bytes)")
