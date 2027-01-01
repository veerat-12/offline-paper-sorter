#!/usr/bin/env python3
"""Online-only dataset preparation helper for the offline research paper sorting pipeline.

Downloads 20 single-domain arXiv PDFs for each of the 5 target categories (100 papers total),
checks `data/non_papers_source/` for 10 non-paper PDFs (or generates 10 synthetic ones with
`--generate-dummy-non-papers`), shuffles all 110 files deterministically (seed=42),
copies them to `data/raw/doc_001.pdf` .. `data/raw/doc_110.pdf`, and writes a draft
`ground_truth.csv` for manual hand-verification.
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
from typing import Dict, List, Set, Tuple

import fitz  # PyMuPDF
import requests

# Allow running directly via `python scripts/prepare_dataset.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.config import (
    ARXIV_CATEGORY_TO_TOPIC,
    DATA_DIR,
    DATA_RAW_DIR,
    GROUND_TRUTH_CSV,
    NON_PAPERS_SOURCE_DIR,
    NOT_A_PAPER_LABEL,
)

ARXIV_API_URL = "http://export.arxiv.org/api/query"
USER_AGENT = "OfflinePaperSorterPrep/1.0 (+https://localhost/offline-paper-sorter)"
RATE_LIMIT_SECONDS = 3.0
TARGET_ARXIV_CATEGORIES: Set[str] = set(ARXIV_CATEGORY_TO_TOPIC.keys())
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


def _generate_pdf_from_text(output_path: Path, title: str, body_lines: List[str]) -> None:
    """Create a realistic synthetic non-paper PDF using PyMuPDF."""
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)  # US Letter
    page.insert_text((54, 72), title, fontsize=18, fontname="helv")
    y = 112
    for line in body_lines:
        if y > 740:
            page = doc.new_page(width=612, height=792)
            y = 72
        page.insert_text((54, y), line, fontsize=11, fontname="helv")
        y += 18
    doc.save(str(output_path))
    doc.close()


def generate_dummy_non_papers(target_dir: Path) -> List[Path]:
    """Generate 10 realistic synthetic non-paper PDFs for local testing."""
    target_dir.mkdir(parents=True, exist_ok=True)
    specs: List[Tuple[str, str, List[str]]] = [
        (
            "01_invoice.pdf",
            "ACME OFFICE SUPPLIES — INVOICE #INV-2026-0842",
            [
                "Invoice Date: February 14, 2026   |   Due Date: March 16, 2026",
                "Bill To: Northwind Consulting LLC, 410 Market Street, Suite 300",
                "------------------------------------------------------------------------",
                "Item Description                           Qty    Unit Price     Total",
                "Ergonomic Desk Chair (Model EC-400)         4       $245.00     $980.00",
                "27-inch IPS Monitor Stand                   4        $65.00     $260.00",
                "Recycled Copy Paper (Case of 10 reams)      6        $42.50     $255.00",
                "------------------------------------------------------------------------",
                "Subtotal: $1,495.00   |   Sales Tax (8.25%): $123.34",
                "TOTAL AMOUNT DUE: $1,618.34",
                "Please remit payment via ACH or check payable to ACME Office Supplies.",
                "Thank you for your business! Contact billing@acme-supplies.example.",
            ],
        ),
        (
            "02_resume.pdf",
            "JORDAN PATEL — CURRICULUM VITAE",
            [
                "Email: jordan.patel@example.edu  |  Phone: (555) 234-8910  |  Boston, MA",
                "",
                "EDUCATION",
                "M.S. in Computer Science, Northeastern University (2023 - 2025)",
                "B.S. in Applied Mathematics, University of Michigan (2019 - 2023)",
                "",
                "EXPERIENCE",
                "Machine Learning Intern, Horizon Robotics (Summer 2024)",
                "- Built Python ETL pipelines and reduced inference latency by 28%.",
                "- Deployed containerized FastAPI microservices on internal Kubernetes clusters.",
                "",
                "SELECTED PUBLICATIONS & PROJECTS",
                "- J. Patel et al., 'Fast Object Detection in Low-Light Warehouse Cameras' (Workshop Poster)",
                "- J. Patel, 'Portfolio Optimization Dashboard in React and PostgreSQL'",
                "",
                "SKILLS: Python, C++, PyTorch, SQL, Docker, Git, Linux",
            ],
        ),
        (
            "03_recipe.pdf",
            "CLASSIC ROASTED GARLIC & TOMATO BASIL SOUP",
            [
                "Prep Time: 15 minutes  |  Cook Time: 45 minutes  |  Servings: 4",
                "",
                "INGREDIENTS",
                "- 2 lbs ripe Roma tomatoes, halved lengthwise",
                "- 1 whole head of garlic, top sliced off",
                "- 1 large yellow onion, quartered",
                "- 3 tablespoons extra-virgin olive oil, plus salt and black pepper",
                "- 3 cups vegetable broth and 1/2 cup fresh basil leaves",
                "- 1/4 cup heavy cream (optional) and crusty sourdough bread for serving",
                "",
                "INSTRUCTIONS",
                "1. Preheat oven to 400 F (200 C). Arrange tomatoes, onion, and garlic on a baking sheet.",
                "2. Drizzle with olive oil, season generously, and roast for 35 minutes until caramelized.",
                "3. Squeeze roasted garlic cloves into a pot with tomatoes, onion, and vegetable broth.",
                "4. Blend until smooth with an immersion blender, stir in fresh basil, and simmer 10 minutes.",
            ],
        ),
        (
            "04_syllabus.pdf",
            "CS 4100: INTRODUCTION TO ARTIFICIAL INTELLIGENCE — SYLLABUS",
            [
                "Term: Spring 2026  |  Instructor: Prof. Elena Morales  |  Room: Snell 214",
                "Office Hours: Tuesdays and Thursdays 2:00 PM - 3:30 PM",
                "",
                "COURSE DESCRIPTION",
                "This undergraduate course introduces search algorithms, constraint satisfaction,",
                "probabilistic reasoning, Markov decision processes, and supervised learning.",
                "",
                "GRADING BREAKDOWN",
                "- Weekly Programming Assignments (5 total): 40%",
                "- Midterm Exam (March 12, in-class): 25%",
                "- Final Project & Poster Presentation: 25%",
                "- Class Participation and Quizzes: 10%",
                "",
                "LATE POLICY: Each student receives 3 total late days across the semester.",
                "Academic Integrity: All submitted code must be your own individual work.",
            ],
        ),
        (
            "05_ticket.pdf",
            "BOARDING PASS — PACIFIC AIRLINES FLIGHT PA 418",
            [
                "Passenger Name: SAMIRA AL-MANSOOR          Booking Ref: K9M4QX",
                "From: SAN FRANCISCO (SFO)  --->  To: SEATTLE (SEA)",
                "Date: 19 APR 2026    |    Boarding Time: 07:45 AM    |    Departure: 08:20 AM",
                "Terminal: 2          |    Gate: D14                  |    Seat: 14A (Window)",
                "Boarding Group: 2    |    Cabin: Economy Plus        |    Seq: 047",
                "",
                "BAGGAGE ALLOWANCE: 1 Carry-on bag + 1 Personal item",
                "Important Notice: Gate closes 15 minutes prior to scheduled departure.",
                "Please present a valid government-issued photo ID at TSA security.",
                "Ticket Number: 0162394857120   |   Issued by Pacific Airlines Online Check-In",
            ],
        ),
        (
            "06_memo.pdf",
            "INTERNAL MEMORANDUM — Q2 OFFICE RELOCATION SCHEDULE",
            [
                "TO: All Engineering and Operations Staff",
                "FROM: Facilities & Workplace Operations Team",
                "DATE: March 3, 2026",
                "SUBJECT: Packing Guidelines and Badge Access for Building C Move",
                "",
                "Beginning Monday, April 6, all teams currently seated on Floors 4 and 5 of",
                "Building A will transition to the newly renovated Building C workspace.",
                "",
                "ACTION ITEMS FOR EMPLOYEES:",
                "1. Pick up color-coded moving crates from the reception desk by March 25.",
                "2. Label all monitors and docking stations with your assigned new desk ID.",
                "3. Submit IT equipment support tickets via the internal HelpDesk portal.",
                "4. Building C keycard access will activate automatically at 7:00 AM on April 6.",
                "Please reach out to facilities@company.example with any accessibility requests.",
            ],
        ),
        (
            "07_manual.pdf",
            "BREWMASTER PRO ESPRESSO MACHINE (MODEL BM-900) — USER MANUAL",
            [
                "SAFETY PRECAUTIONS AND QUICK START GUIDE",
                "Read all instructions before operating this household kitchen appliance.",
                "",
                "1. UNBOXING & WATER TANK SETUP",
                "Wash the removable 1.8L water reservoir with warm soapy water and rinse thoroughly.",
                "Fill with cold filtered water up to the MAX indicator line and lock into place.",
                "",
                "2. BREWING ESPRESSO",
                "Insert the single or double filter basket into the 58mm stainless steel portafilter.",
                "Dose 18g of finely ground coffee, tamp evenly with 30 lbs of pressure, and lock.",
                "Press the 2-CUP button. Ideal extraction time is 25 to 30 seconds at 9 bar pressure.",
                "",
                "3. DESCALING & TROUBLESHOOTING",
                "When the CLEAN light flashes amber, run a descaling cycle using citric acid solution.",
                "Warranty: 2-year limited household warranty. Support: 1-800-555-0199.",
            ],
        ),
        (
            "08_form.pdf",
            "CITY PARKS & RECREATION — FACILITY RENTAL APPLICATION FORM",
            [
                "Application ID: PR-2026-____     Submission Date: ____ / ____ / 2026",
                "",
                "SECTION A: APPLICANT INFORMATION",
                "Full Name / Organization: _____________________________________________",
                "Street Address: _______________________________________________________",
                "Phone Number: _______________________   Email: ________________________",
                "",
                "SECTION B: EVENT DETAILS",
                "Requested Facility:  [ ] Lakeside Pavilion   [ ] Community Hall   [ ] Tennis Courts",
                "Event Date: _______________  Start Time: ________  End Time: ________",
                "Estimated Attendance: ______  Will food or amplified sound be present? [ ] Yes [ ] No",
                "",
                "SECTION C: LIABILITY WAIVER & SIGNATURE",
                "I agree to abide by all municipal park ordinances and leave the facility clean.",
                "Applicant Signature: ______________________________  Date: ____________",
            ],
        ),
        (
            "09_newsletter.pdf",
            "THE GREENWOOD NEIGHBORHOOD NEWSLETTER — SPRING 2026 EDITION",
            [
                "COMMUNITY UPDATES, LOCAL EVENTS, AND FARMERS MARKET SCHEDULE",
                "",
                "SATURDAY FARMERS MARKET RETURNS APRIL 11",
                "Over 35 local farms, bakeries, and artisan coffee roasters are returning to",
                "Greenwood Plaza every Saturday from 8:00 AM to 1:00 PM through October.",
                "",
                "LIBRARY SUMMER READING VOLUNTEERS NEEDED",
                "The Greenwood Branch Library is recruiting teen and adult volunteers to help",
                "organize story hours and book drives. Sign up at the front desk by May 1.",
                "",
                "PARK CLEANUP DAY — APRIL 25 AT 9:00 AM",
                "Bring gardening gloves and reusable water bottles! Free coffee and pastries",
                "will be provided by Maple Street Bakery at the north entrance pavilion.",
                "Have a neighborhood announcement? Email editor@greenwood-news.example.",
            ],
        ),
        (
            "10_slides.pdf",
            "Q1 PRODUCT ROADMAP REVIEW — EXECUTIVE SLIDE DECK",
            [
                "Slide 1: Agenda",
                "- Q1 Customer Retention & Revenue Highlights",
                "- Mobile App v4.2 Launch Milestones",
                "- Q2 Engineering Hiring Plan & Budget Allocation",
                "",
                "Slide 2: Key Metrics Snapshot",
                "- Monthly Active Users (MAU): 142,000 (+14% QoQ)",
                "- Net Revenue Retention: 112%   |   Enterprise Churn: 1.8%",
                "- Customer Support Median First-Response Time: 22 minutes",
                "",
                "Slide 3: Next Quarter Priorities",
                "- Roll out single sign-on (SSO) and role-based permissions for enterprise plans.",
                "- Improve onboarding checklist conversion rate from 61% to 75%.",
                "- Conduct quarterly customer advisory board roundtable in Chicago.",
            ],
        ),
    ]

    created: List[Path] = []
    for filename, title, lines in specs:
        out_path = target_dir / filename
        _generate_pdf_from_text(out_path, title, lines)
        created.append(out_path)
    return created


def fetch_arxiv_papers_for_category(
    category: str,
    topic: str,
    target_count: int,
    cache_dir: Path,
    session: requests.Session,
) -> List[Path]:
    """Query arXiv API and download `target_count` single-target-category PDFs."""
    topic_cache = cache_dir / topic
    topic_cache.mkdir(parents=True, exist_ok=True)

    existing_pdfs = sorted(topic_cache.glob("*.pdf"))
    if len(existing_pdfs) >= target_count:
        print(f"[{topic}] Using {target_count} cached PDFs from {topic_cache}")
        return existing_pdfs[:target_count]

    downloaded: List[Path] = list(existing_pdfs)
    seen_ids: Set[str] = {p.stem for p in downloaded}

    start_index = 0
    batch_size = 50

    while len(downloaded) < target_count:
        params = {
            "search_query": f"cat:{category}",
            "start": start_index,
            "max_results": batch_size,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        print(f"[{topic}] Querying arXiv ({category}, start={start_index})...")
        resp = session.get(ARXIV_API_URL, params=params, timeout=30)
        resp.raise_for_status()
        time.sleep(RATE_LIMIT_SECONDS)

        root = ET.fromstring(resp.text)
        entries = root.findall("atom:entry", ATOM_NS)
        if not entries:
            print(f"[{topic}] No more arXiv entries returned (collected {len(downloaded)}/{target_count}).")
            break

        for entry in entries:
            if len(downloaded) >= target_count:
                break

            # Extract all categories on this entry and skip cross-lists across our 5 target categories
            cat_elems = entry.findall("atom:category", ATOM_NS)
            entry_cats = {elem.attrib.get("term", "") for elem in cat_elems}
            overlap = entry_cats.intersection(TARGET_ARXIV_CATEGORIES)
            if len(overlap) != 1 or category not in overlap:
                continue

            entry_id = (entry.findtext("atom:id", default="", namespaces=ATOM_NS) or "").strip()
            if not entry_id:
                continue
            arxiv_id = entry_id.rsplit("/", 1)[-1]
            safe_id = arxiv_id.replace("/", "_").replace(":", "_")
            if safe_id in seen_ids:
                continue

            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
            out_path = topic_cache / f"{safe_id}.pdf"
            try:
                pdf_resp = session.get(pdf_url, timeout=45)
                pdf_resp.raise_for_status()
                if not pdf_resp.content.startswith(b"%PDF-"):
                    print(f"[{topic}] Skipping {arxiv_id}: response is not a valid PDF")
                    time.sleep(RATE_LIMIT_SECONDS)
                    continue
                out_path.write_bytes(pdf_resp.content)
                downloaded.append(out_path)
                seen_ids.add(safe_id)
                print(f"[{topic}] Downloaded {len(downloaded)}/{target_count}: {arxiv_id}")
            except requests.RequestException as exc:
                print(f"[{topic}] Failed downloading {arxiv_id}: {exc}")
            time.sleep(RATE_LIMIT_SECONDS)

        start_index += batch_size

    if len(downloaded) < target_count:
        raise RuntimeError(
            f"Only collected {len(downloaded)}/{target_count} papers for {category} ({topic})."
        )
    return downloaded[:target_count]


def build_dataset(
    papers_per_topic: int = 20,
    non_paper_count: int = 10,
    generate_dummy: bool = False,
    seed: int = 42,
) -> None:
    """Download arXiv papers, collect non-papers, shuffle deterministically, and write ground_truth.csv."""
    NON_PAPERS_SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    existing_non_papers = sorted(NON_PAPERS_SOURCE_DIR.glob("*.pdf"))

    if len(existing_non_papers) < non_paper_count:
        if generate_dummy:
            print(
                f"Generating {non_paper_count} synthetic non-paper PDFs in {NON_PAPERS_SOURCE_DIR} "
                "for local testing..."
            )
            generate_dummy_non_papers(NON_PAPERS_SOURCE_DIR)
            existing_non_papers = sorted(NON_PAPERS_SOURCE_DIR.glob("*.pdf"))
        else:
            missing = non_paper_count - len(existing_non_papers)
            print(
                f"Found {len(existing_non_papers)}/{non_paper_count} non-paper PDFs in "
                f"{NON_PAPERS_SOURCE_DIR}."
            )
            print(
                f"Please upload {missing} more non-paper PDF(s) (e.g., invoice, resume, recipe, "
                "syllabus, ticket, memo, manual, form, newsletter, slides) into:\n"
                f"  {NON_PAPERS_SOURCE_DIR}\n"
                "Or re-run with `--generate-dummy-non-papers` to generate 10 synthetic non-paper PDFs for testing."
            )
            sys.exit(1)

    selected_non_papers = existing_non_papers[:non_paper_count]

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    cache_dir = DATA_DIR / "arxiv_cache"
    records: List[Tuple[Path, bool, str]] = []  # (source_path, is_paper, topic)

    for category, topic in ARXIV_CATEGORY_TO_TOPIC.items():
        pdfs = fetch_arxiv_papers_for_category(
            category=category,
            topic=topic,
            target_count=papers_per_topic,
            cache_dir=cache_dir,
            session=session,
        )
        for pdf_path in pdfs:
            records.append((pdf_path, True, topic))

    for non_paper_path in selected_non_papers:
        records.append((non_paper_path, False, NOT_A_PAPER_LABEL))

    # Deterministic shuffle (seed=42)
    rng = random.Random(seed)
    rng.shuffle(records)

    # Clear and repopulate data/raw/
    if DATA_RAW_DIR.exists():
        for old_pdf in DATA_RAW_DIR.glob("*.pdf"):
            old_pdf.unlink()
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)

    ground_truth_rows: List[Dict[str, object]] = []
    for idx, (src_path, is_paper, topic) in enumerate(records, start=1):
        dest_name = f"doc_{idx:03d}.pdf"
        dest_path = DATA_RAW_DIR / dest_name
        shutil.copy2(src_path, dest_path)
        ground_truth_rows.append(
            {
                "filename": dest_name,
                "is_paper": is_paper,
                "topic": topic,
            }
        )

    with GROUND_TRUTH_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["filename", "is_paper", "topic"])
        writer.writeheader()
        writer.writerows(ground_truth_rows)

    print(f"\nDataset preparation complete!")
    print(f"  Total files copied to {DATA_RAW_DIR}: {len(ground_truth_rows)}")
    print(f"  Draft ground truth written to: {GROUND_TRUTH_CSV}")
    print("  Please hand-verify ground_truth.csv before final evaluation.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Online-only helper to prepare the 110-PDF dataset (100 arXiv papers + 10 non-papers)."
    )
    parser.add_argument(
        "--papers-per-topic",
        type=int,
        default=20,
        help="Number of arXiv papers to download per topic (default: 20).",
    )
    parser.add_argument(
        "--non-papers",
        type=int,
        default=10,
        help="Number of non-paper PDFs required (default: 10).",
    )
    parser.add_argument(
        "--generate-dummy-non-papers",
        action="store_true",
        help="Generate 10 realistic synthetic non-paper PDFs if real ones have not been uploaded yet.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for shuffling files into doc_001.pdf..doc_110.pdf (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_dataset(
        papers_per_topic=args.papers_per_topic,
        non_paper_count=args.non_papers,
        generate_dummy=args.generate_dummy_non_papers,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
