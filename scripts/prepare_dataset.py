"""Online-only dataset preparation script.

Downloads 20 single-topic arXiv PDFs for each of the 5 target categories (100 papers),
combines them with 10 non-paper PDFs from `data/non_papers_source/` (or generates 10
realistic synthetic non-papers when `--generate-dummy-non-papers` is passed), shuffles
all 110 files deterministically (`random.seed(42)`), copies them to
`data/raw/doc_001.pdf` .. `data/raw/doc_110.pdf`, and writes a draft `ground_truth.csv`.
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24.3 / 2.x
except ImportError:  # pragma: no cover
    import fitz  # Legacy PyMuPDF
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.config import (
    ARXIV_CATEGORY_MAP,
    DATA_DIR,
    GROUND_TRUTH_CSV_PATH,
    NON_PAPERS_SOURCE_DIR,
    NOT_A_PAPER_LABEL,
    RAW_DATA_DIR,
)

ARXIV_API_URL = "http://export.arxiv.org/api/query"
USER_AGENT = "OfflinePaperSorterSetup/1.0 (Academic Research Benchmark; mailto:research@example.org)"
RATE_LIMIT_SECONDS = 3.0
PAPERS_PER_TOPIC = 20
NON_PAPERS_REQUIRED = 10

ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}

ARXIV_CACHE_DIR = DATA_DIR / "arxiv_cache"


SYNTHETIC_NON_PAPERS: List[Tuple[str, str, List[str]]] = [
    (
        "dummy_01_invoice.pdf",
        "COMMERCIAL TAX INVOICE #INV-2026-0842",
        [
            "Vendor: Apex Cloud Hardware & Office Supplies Ltd., 420 Industrial Pkwy, Austin, TX",
            "Bill To: Northwind Logistics Operations Dept., 88 Harbor Blvd, Suite 400",
            "Invoice Date: October 14, 2026   |   Payment Terms: Net 30 Days   |   PO #: NW-9931",
            "Line Items:",
            "1. Ergonomic Standing Desk Converters (Qty: 6 @ $245.00) ............... $1,470.00",
            "2. USB-C Dual 4K Docking Stations (Qty: 12 @ $129.00) .................. $1,548.00",
            "3. Annual Onsite Printer Maintenance Retainer (Qty: 1) ................. $450.00",
            "Subtotal: $3,468.00   |   Sales Tax (8.25%): $286.11   |   Total Due: $3,754.11",
            "Remittance Instructions: Wire via ACH Routing #111000025, Account #489201847.",
        ],
    ),
    (
        "dummy_02_resume.pdf",
        "MARCUS VANCE - SENIOR FULL-STACK SOFTWARE ENGINEER",
        [
            "Contact: marcus.vance.dev@example.com | (555) 234-9812 | Seattle, WA | github.com/mvance",
            "Professional Summary: Pragmatic software engineer with 7 years of experience designing",
            "distributed web backends, React dashboards, and PostgreSQL data pipelines.",
            "Work Experience:",
            "- Staff Engineer, Cascade Retail Systems (2023-Present): Led checkout latency reduction",
            "  by 42%, mentored 5 junior developers, and migrated legacy REST services to Go.",
            "- Software Engineer II, BluePeak Analytics (2019-2023): Built automated billing portals.",
            "Education: B.S. in Information Technology, University of Washington (Graduated 2019).",
            "Technical Skills: TypeScript, Go, Python, PostgreSQL, Docker, Kubernetes, Terraform.",
        ],
    ),
    (
        "dummy_03_recipe.pdf",
        "ROASTED GARLIC & SUN-DRIED TOMATO TUSCAN PASTA RECIPE",
        [
            "Prep Time: 15 mins  |  Cook Time: 25 mins  |  Servings: 4 hungry adults",
            "Ingredients:",
            "- 12 oz rigatoni or penne pasta, bronze-die extruded",
            "- 1 whole bulb fresh garlic, top sliced off and drizzled with extra-virgin olive oil",
            "- 3/4 cup julienned oil-packed sun-dried tomatoes, drained",
            "- 1 cup heavy whipping cream, 1/2 cup freshly grated Parmigiano-Reggiano",
            "- 2 cups baby spinach leaves, 1 tsp crushed red pepper flakes, sea salt & black pepper",
            "Cooking Instructions: Roast wrapped garlic at 400F for 25 minutes until caramelized.",
            "Boil pasta in salted water until al dente, reserving 1/2 cup starchy pasta water.",
            "Simmer garlic paste, tomatoes, and cream in a skillet; toss pasta, spinach, and cheese.",
        ],
    ),
    (
        "dummy_04_syllabus.pdf",
        "HIST 204: MODERN EUROPEAN URBAN HISTORY - FALL COURSE SYLLABUS",
        [
            "Instructor: Dr. Eleanor Whitaker | Office: Humanities Hall Rm 312 | Hours: Tue/Thu 2-4 PM",
            "Course Description: Survey of European metropolitan life, transit, sanitation, and",
            "architecture from 1848 to 1989 across London, Paris, Vienna, and Berlin.",
            "Grading Breakdown:",
            "- Weekly Primary Source Reading Responses (20%)",
            "- Midterm In-Class Essay Examination - October 22 (25%)",
            "- Archival Map Walk Project & Oral Presentation (25%)",
            "- Cumulative Final Exam - December 14 (30%)",
            "Attendance & Late Policy: Two unexcused absences permitted; late essays lose 5% per day.",
        ],
    ),
    (
        "dummy_05_ticket.pdf",
        "ELECTRONIC BOARDING PASS & ITINERARY CONFIRMATION",
        [
            "Passenger Name: PRIYA NAIR           Booking Reference (PNR): K8M4QZ",
            "Carrier: Pacific Horizon Airlines    Flight: PH 418 (Non-Stop)",
            "Departure: San Francisco Intl (SFO) - Terminal 2, Gate D14 - 08:35 AM, Nov 19, 2026",
            "Arrival: Denver International (DEN) - Concourse B - 12:10 PM Local Time",
            "Cabin Class: Economy Plus   |   Seat Assignment: 14A (Window)   |   Boarding Group: 2",
            "Baggage Allowance: 1 Personal Item + 1 Carry-On Bag (max 22 x 14 x 9 inches).",
            "Important Notice: Boarding doors close strictly 15 minutes prior to scheduled departure.",
            "Present government-issued photo ID and barcode at TSA security checkpoint.",
        ],
    ),
    (
        "dummy_06_memo.pdf",
        "INTERNAL OFFICE MEMORANDUM",
        [
            "TO: All Headquarters Staff & Regional Team Leads",
            "FROM: Facilities Management & Workplace Operations",
            "DATE: November 3, 2026",
            "SUBJECT: Updated Parking Garage Access Badges and Winter Holiday Office Closure",
            "Effective November 16, the underground West Wing parking gate will transition to RFID smart",
            "badges. Employees must visit the 2nd floor reception desk between 9:00 AM and 4:00 PM",
            "this week to exchange legacy magnetic keycards.",
            "Additionally, corporate offices will close for winter break from December 24 through",
            "January 1. Please submit PTO carry-over requests in Workday before December 5.",
        ],
    ),
    (
        "dummy_07_manual.pdf",
        "BARISTAPRO EM-900 ESPRESSO MACHINE OWNER'S MANUAL",
        [
            "Important Safety Safeguards: Read all instructions before plugging into a grounded 120V",
            "outlet. Never immerse the power cord or stainless boiler chassis in water.",
            "Initial First-Use Priming:",
            "1. Wash the removable 2.0L rear water reservoir with mild dish soap and fill to MAX line.",
            "2. Lock the 58mm portafilter onto the group head without coffee grounds.",
            "3. Press the Single-Cup button to flush hot water through the thermoblock heating coil.",
            "Descaling & Maintenance: When the amber CALC indicator illuminates after 200 brew cycles,",
            "dissolve one citric acid descaling tablet in warm water and run the 12-minute clean mode.",
        ],
    ),
    (
        "dummy_08_form.pdf",
        "EMPLOYEE TRAVEL & EXPENSE REIMBURSEMENT CLAIM FORM",
        [
            "Employee Full Name: _______________________   Employee ID #: _____________",
            "Department / Cost Center: 4410 - Field Sales   Manager Approval: _____________________",
            "Trip Destination & Business Purpose: Client onboarding workshop in Chicago, IL",
            "Itemized Expense Schedule:",
            "[x] 10/08/2026 - Airport Express Rail Ticket ............................ $36.00",
            "[x] 10/08/2026 - Courtyard Downtown Hotel (2 Nights Lodging + Tax) ...... $418.50",
            "[x] 10/09/2026 - Client Working Lunch (3 Attendees - Receipt Attached) .. $94.20",
            "Total Claimed Reimbursement: $548.70",
            "Certification: I certify these business expenses comply with corporate travel policy.",
        ],
    ),
    (
        "dummy_09_newsletter.pdf",
        "OAKRIDGE NEIGHBORHOOD ASSOCIATION - MONTHLY COMMUNITY NEWSLETTER",
        [
            "Issue #48 - Autumn Edition | Serving Oakridge, Maple Creek, and Cedar Park Residents",
            "1. Saturday Farmers Market Moves Indoors: Starting this weekend, local produce, honey,",
            "   and sourdough vendors will set up inside the Community Center Gymnasium (8 AM - 1 PM).",
            "2. Annual Leaf Collection Schedule: Municipal vacuum trucks will sweep Zone A curbs on",
            "   Mondays and Zone B curbs on Wednesdays. Please keep storm drains clear of branches.",
            "3. Volunteer Spotlight: Huge thanks to the 28 neighbors who planted tulip bulbs along",
            "   Greenway Trail last Sunday! Next board meeting is Thursday at 7:00 PM at the library.",
        ],
    ),
    (
        "dummy_10_slides.pdf",
        "Q4 CUSTOMER ONBOARDING REDESIGN - EXECUTIVE SLIDE DECK",
        [
            "Slide 1 - Q3 Funnel Takeaways:",
            "  * Self-serve signups grew 28% QoQ, but workspace activation stalled at Step 3.",
            "  * Top support ticket driver: CSV team roster import errors.",
            "Slide 2 - Q4 Product Milestones:",
            "  * Ship interactive guided checklist & one-click Google Workspace directory sync.",
            "  * Target KPI: Lift Day-7 activation rate from 46% to 62% by December 15.",
            "Slide 3 - Resource Allocation & Next Steps:",
            "  * Design freeze: Friday | QA bug bash: Nov 12 | Staged 10% rollout: Nov 18.",
        ],
    ),
]


def generate_dummy_non_papers(target_dir: Path) -> List[Path]:
    """Create 10 realistic synthetic non-paper PDFs for offline testing."""
    target_dir.mkdir(parents=True, exist_ok=True)
    created: List[Path] = []

    for filename, heading, paragraphs in SYNTHETIC_NON_PAPERS:
        out_path = target_dir / filename
        doc = fitz.open()
        page = doc.new_page(width=612, height=792)

        page.insert_text(
            fitz.Point(54, 72),
            heading,
            fontsize=15,
            fontname="helv",
        )
        y = 112
        for para in paragraphs:
            rect = fitz.Rect(54, y, 558, y + 60)
            page.insert_textbox(rect, para, fontsize=11, fontname="helv")
            y += 48

        doc.save(str(out_path))
        doc.close()
        created.append(out_path)

    return created


def is_valid_pdf(pdf_path: Path, min_words: int = 40) -> bool:
    """Verify a downloaded PDF opens cleanly in PyMuPDF and contains extractable text."""
    if not pdf_path.exists() or pdf_path.stat().st_size < 1024:
        return False
    try:
        with fitz.open(str(pdf_path)) as doc:
            if len(doc) == 0:
                return False
            sample_text = "\n".join(doc[i].get_text("text") for i in range(min(len(doc), 3)))
            return len(sample_text.split()) >= min_words
    except Exception:
        return False


def fetch_arxiv_candidates(
    arxiv_cat: str,
    start: int,
    max_results: int,
    target_categories: Set[str],
    seen_ids: Set[str],
    session: requests.Session,
) -> List[Tuple[str, str]]:
    """Query arXiv Atom API and return `(arxiv_id, pdf_url)` pairs without target cross-listings."""
    params = {
        "search_query": f"cat:{arxiv_cat}",
        "start": start,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    resp = session.get(ARXIV_API_URL, params=params, timeout=45)
    resp.raise_for_status()

    root = ET.fromstring(resp.text)
    valid_entries: List[Tuple[str, str]] = []

    for entry in root.findall("atom:entry", ATOM_NS):
        id_elem = entry.find("atom:id", ATOM_NS)
        if id_elem is None or not id_elem.text:
            continue
        raw_id = id_elem.text.strip().rsplit("/", 1)[-1]
        base_id = raw_id.split("v")[0]
        if base_id in seen_ids:
            continue

        primary_elem = entry.find("arxiv:primary_category", ATOM_NS)
        primary_cat = primary_elem.attrib.get("term", "") if primary_elem is not None else ""
        if primary_cat != arxiv_cat:
            continue

        all_cats = {
            cat_elem.attrib.get("term", "")
            for cat_elem in entry.findall("atom:category", ATOM_NS)
            if cat_elem.attrib.get("term")
        }

        # Skip any paper cross-listed in more than one of our 5 target categories
        overlap = all_cats.intersection(target_categories)
        if overlap != {arxiv_cat}:
            continue

        pdf_url: Optional[str] = None
        for link in entry.findall("atom:link", ATOM_NS):
            if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
                pdf_url = link.attrib.get("href")
                break
        if not pdf_url:
            pdf_url = f"https://arxiv.org/pdf/{raw_id}.pdf"
        elif not pdf_url.endswith(".pdf"):
            pdf_url = f"{pdf_url}.pdf"

        valid_entries.append((base_id, pdf_url))

    return valid_entries


def download_arxiv_papers(
    papers_per_topic: int = PAPERS_PER_TOPIC,
    force_download: bool = False,
) -> Dict[str, List[Path]]:
    """Download `papers_per_topic` single-category PDFs per topic with 3s rate-limit delays."""
    target_categories = set(ARXIV_CATEGORY_MAP.keys())
    seen_ids: Set[str] = set()
    collected: Dict[str, List[Path]] = {}

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    for arxiv_cat, topic_label in ARXIV_CATEGORY_MAP.items():
        topic_cache_dir = ARXIV_CACHE_DIR / topic_label
        topic_cache_dir.mkdir(parents=True, exist_ok=True)

        existing_pdfs: List[Path] = []
        if not force_download:
            for cached in sorted(topic_cache_dir.glob("*.pdf")):
                if is_valid_pdf(cached):
                    existing_pdfs.append(cached)
                    seen_ids.add(cached.stem)
                if len(existing_pdfs) >= papers_per_topic:
                    break

        topic_files = existing_pdfs[:papers_per_topic]
        if len(topic_files) >= papers_per_topic:
            print(
                f"[{topic_label}] Using {len(topic_files)}/{papers_per_topic} cached arXiv PDFs "
                f"from {topic_cache_dir}"
            )
            collected[topic_label] = topic_files
            continue

        print(
            f"[{topic_label}] Need {papers_per_topic - len(topic_files)} more PDFs from arXiv "
            f"(category: {arxiv_cat})..."
        )
        start_offset = 0
        batch_size = 50

        while len(topic_files) < papers_per_topic and start_offset < 400:
            time.sleep(RATE_LIMIT_SECONDS)
            candidates = fetch_arxiv_candidates(
                arxiv_cat=arxiv_cat,
                start=start_offset,
                max_results=batch_size,
                target_categories=target_categories,
                seen_ids=seen_ids,
                session=session,
            )
            start_offset += batch_size

            if not candidates:
                break

            for base_id, pdf_url in candidates:
                if len(topic_files) >= papers_per_topic:
                    break
                safe_name = base_id.replace("/", "_") + ".pdf"
                dest_path = topic_cache_dir / safe_name

                time.sleep(RATE_LIMIT_SECONDS)
                try:
                    pdf_resp = session.get(pdf_url, timeout=60)
                    pdf_resp.raise_for_status()
                    if not pdf_resp.content.startswith(b"%PDF"):
                        continue
                    dest_path.write_bytes(pdf_resp.content)
                    if is_valid_pdf(dest_path):
                        seen_ids.add(base_id)
                        topic_files.append(dest_path)
                        print(
                            f"  Downloaded {len(topic_files):02d}/{papers_per_topic}: "
                            f"{safe_name} ({topic_label})"
                        )
                    else:
                        dest_path.unlink(missing_ok=True)
                except Exception as exc:
                    dest_path.unlink(missing_ok=True)
                    print(f"  Skipping {base_id} due to download error: {exc}")

        if len(topic_files) < papers_per_topic:
            raise RuntimeError(
                f"Only collected {len(topic_files)}/{papers_per_topic} PDFs for {topic_label}."
            )
        collected[topic_label] = topic_files

    return collected


def check_or_prepare_non_papers(
    non_papers_dir: Path,
    required_count: int = NON_PAPERS_REQUIRED,
    generate_dummy: bool = False,
) -> Optional[List[Path]]:
    """Inspect `data/non_papers_source/` for 10 non-paper PDFs or generate synthetic ones."""
    non_papers_dir.mkdir(parents=True, exist_ok=True)

    if generate_dummy:
        existing_real = [
            p for p in sorted(non_papers_dir.glob("*.pdf")) if not p.name.startswith("dummy_")
        ]
        if len(existing_real) >= required_count:
            print(
                f"[non_papers] Found {len(existing_real)} user-uploaded non-paper PDFs; "
                "using real files instead of dummies."
            )
            return existing_real[:required_count]

        print(
            f"[non_papers] Generating {required_count} synthetic non-paper PDFs in "
            f"{non_papers_dir} for testing..."
        )
        generate_dummy_non_papers(non_papers_dir)

    pdf_files = sorted(non_papers_dir.glob("*.pdf"))
    found = len(pdf_files)

    if found < required_count:
        missing = required_count - found
        print(
            f"\n[ACTION REQUIRED] Found {found}/{required_count} non-paper PDFs in "
            f"'{non_papers_dir}'.\n"
            f"Please upload {missing} more non-paper PDF(s) (e.g., invoices, resumes, recipes, "
            f"syllabi, tickets, memos, manuals, forms, newsletters, slides) into:\n"
            f"  {non_papers_dir}\n"
            f"Or pass `--generate-dummy-non-papers` to generate 10 synthetic non-paper PDFs "
            f"for testing."
        )
        return None

    if found > required_count:
        print(
            f"[non_papers] Found {found} PDFs in {non_papers_dir}; selecting the first "
            f"{required_count} sorted by filename."
        )

    return pdf_files[:required_count]


def assemble_shuffled_dataset(
    papers_by_topic: Dict[str, List[Path]],
    non_papers: List[Path],
    raw_dir: Path = RAW_DATA_DIR,
    ground_truth_csv: Path = GROUND_TRUTH_CSV_PATH,
    seed: int = 42,
) -> None:
    """Shuffle all 110 PDFs with `random.seed(42)`, copy to `data/raw/doc_001..110.pdf`, and write `ground_truth.csv`."""
    records: List[Tuple[Path, bool, str]] = []
    for topic in sorted(papers_by_topic.keys()):
        for pdf_path in sorted(papers_by_topic[topic]):
            records.append((pdf_path, True, topic))

    for pdf_path in sorted(non_papers):
        records.append((pdf_path, False, NOT_A_PAPER_LABEL))

    rng = random.Random(seed)
    rng.shuffle(records)

    raw_dir.mkdir(parents=True, exist_ok=True)
    for old_pdf in raw_dir.glob("doc_*.pdf"):
        old_pdf.unlink()

    ground_truth_csv.parent.mkdir(parents=True, exist_ok=True)
    with ground_truth_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["filename", "is_paper", "topic"])

        for idx, (src_path, is_paper, topic) in enumerate(records, start=1):
            doc_name = f"doc_{idx:03d}.pdf"
            dest_path = raw_dir / doc_name
            shutil.copy2(src_path, dest_path)
            writer.writerow([doc_name, str(is_paper), topic])

    print(
        f"\n[SUCCESS] Assembled {len(records)} shuffled files into '{raw_dir}' "
        f"(doc_001.pdf .. doc_{len(records):03d}.pdf)."
    )
    print(f"[SUCCESS] Wrote draft ground truth labels to '{ground_truth_csv}'.")
    print("Please review `ground_truth.csv` to hand-verify labels before final evaluation.")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download 100 single-topic arXiv papers + combine 10 non-papers into data/raw/."
    )
    parser.add_argument(
        "--papers-per-topic",
        type=int,
        default=PAPERS_PER_TOPIC,
        help="Number of arXiv papers to fetch per target category (default: 20).",
    )
    parser.add_argument(
        "--non-papers-dir",
        type=Path,
        default=NON_PAPERS_SOURCE_DIR,
        help="Source folder containing 10 non-paper PDFs (default: data/non_papers_source).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_DATA_DIR,
        help="Destination folder for shuffled doc_001..doc_110.pdf (default: data/raw).",
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=GROUND_TRUTH_CSV_PATH,
        help="Output path for draft ground_truth.csv.",
    )
    parser.add_argument(
        "--generate-dummy-non-papers",
        action="store_true",
        help="Generate 10 realistic synthetic non-paper PDFs if real ones are not uploaded yet.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download arXiv PDFs even if already cached locally.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    non_papers = check_or_prepare_non_papers(
        non_papers_dir=args.non_papers_dir,
        required_count=NON_PAPERS_REQUIRED,
        generate_dummy=args.generate_dummy_non_papers,
    )
    if non_papers is None:
        return 1

    papers_by_topic = download_arxiv_papers(
        papers_per_topic=args.papers_per_topic,
        force_download=args.force_download,
    )

    assemble_shuffled_dataset(
        papers_by_topic=papers_by_topic,
        non_papers=non_papers,
        raw_dir=args.raw_dir,
        ground_truth_csv=args.ground_truth,
        seed=42,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
