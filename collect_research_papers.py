'''
Scripted created with the help of GPT to scrape from arXiv open access research papers in the categories of AI, Security, and Other (Physics, Biology, Economics, Math). The script queries the arXiv API, downloads PDFs, and saves metadata in JSON and CSV formats. It includes error handling and respects arXiv's usage policies with delays between requests.
'''

#!/usr/bin/env python3
import argparse
import csv
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Set


ARXIV_API_URL = "https://export.arxiv.org/api/query"
NAMESPACES = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}


DEFAULT_QUERIES = {
    "ai": '(cat:cs.AI OR cat:cs.LG OR cat:cs.CL OR cat:stat.ML) AND (all:"artificial intelligence" OR all:"machine learning" OR all:"deep learning")',
    "security": '(cat:cs.CR OR cat:cs.NI) AND (all:security OR all:cybersecurity OR all:"network security" OR all:cryptography)',
    "other": '(cat:physics.* OR cat:q-bio.* OR cat:econ.* OR cat:math.*) AND all:"research"',
}


def build_query_url(query: str, start: int, max_results: int) -> str:
    params = {
        "search_query": query,
        "start": str(start),
        "max_results": str(max_results),
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    return f"{ARXIV_API_URL}?{urllib.parse.urlencode(params)}"


def fetch_feed(url: str, timeout: int = 30) -> ET.Element:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "paper-collector/1.0 (educational-use)",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read()
    return ET.fromstring(data)


def extract_pdf_link(entry: ET.Element) -> Optional[str]:
    for link in entry.findall("atom:link", NAMESPACES):
        title = link.attrib.get("title", "")
        href = link.attrib.get("href", "")
        if title.lower() == "pdf" and href:
            return href if href.endswith(".pdf") else f"{href}.pdf"

    arxiv_id = get_text(entry, "atom:id")
    if arxiv_id:
        paper_id = arxiv_id.rsplit("/", maxsplit=1)[-1]
        return f"https://arxiv.org/pdf/{paper_id}.pdf"
    return None


def get_text(element: ET.Element, path: str, default: str = "") -> str:
    found = element.find(path, NAMESPACES)
    if found is None or found.text is None:
        return default
    return found.text.strip()


def parse_entry(entry: ET.Element) -> Dict[str, str]:
    arxiv_abs_url = get_text(entry, "atom:id")
    arxiv_id = arxiv_abs_url.rsplit("/", maxsplit=1)[-1] if arxiv_abs_url else ""
    title = re.sub(r"\s+", " ", get_text(entry, "atom:title"))
    summary = re.sub(r"\s+", " ", get_text(entry, "atom:summary"))
    published = get_text(entry, "atom:published")
    category = ""
    primary_category = entry.find("arxiv:primary_category", NAMESPACES)
    if primary_category is not None:
        category = primary_category.attrib.get("term", "")

    authors = [
        re.sub(r"\s+", " ", (author.find("atom:name", NAMESPACES).text or "").strip())
        for author in entry.findall("atom:author", NAMESPACES)
        if author.find("atom:name", NAMESPACES) is not None
    ]

    return {
        "arxiv_id": arxiv_id,
        "arxiv_abs_url": arxiv_abs_url,
        "title": title,
        "summary": summary,
        "published": published,
        "primary_category": category,
        "authors": "; ".join(authors),
    }


def download_pdf(pdf_url: str, output_path: Path, timeout: int = 60) -> bool:
    request = urllib.request.Request(
        pdf_url,
        headers={
            "User-Agent": "paper-collector/1.0 (educational-use)",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            content_type = response.headers.get("Content-Type", "")
            if "pdf" not in content_type.lower() and output_path.exists():
                output_path.unlink(missing_ok=True)
            data = response.read()
            output_path.write_bytes(data)
        return output_path.exists() and output_path.stat().st_size > 0
    except Exception:
        return False


def safe_filename(arxiv_id: str) -> str:
    name = arxiv_id.replace("/", "_")
    name = re.sub(r"[^a-zA-Z0-9._-]+", "_", name)
    return f"{name}.pdf"


def collect_category(
    category_name: str,
    query: str,
    target_count: int,
    out_dir: Path,
    page_size: int,
    seen_ids: Set[str],
    delay_seconds: float,
) -> List[Dict[str, str]]:
    records: List[Dict[str, str]] = []
    start = 0
    max_attempts = 20
    attempts = 0

    category_dir = out_dir / category_name
    category_dir.mkdir(parents=True, exist_ok=True)

    while len(records) < target_count and attempts < max_attempts:
        attempts += 1
        url = build_query_url(query, start=start, max_results=page_size)
        print(f"[{category_name}] querying arXiv start={start} ...")

        try:
            root = fetch_feed(url)
        except Exception as exc:
            print(f"[{category_name}] failed to fetch feed: {exc}")
            break

        entries = root.findall("atom:entry", NAMESPACES)
        if not entries:
            print(f"[{category_name}] no more entries found.")
            break

        for entry in entries:
            if len(records) >= target_count:
                break

            paper = parse_entry(entry)
            arxiv_id = paper.get("arxiv_id", "")
            if not arxiv_id or arxiv_id in seen_ids:
                continue

            pdf_url = extract_pdf_link(entry)
            if not pdf_url:
                continue

            filename = safe_filename(arxiv_id)
            pdf_path = category_dir / filename

            success = download_pdf(pdf_url, pdf_path)
            if not success:
                continue

            seen_ids.add(arxiv_id)
            paper["category"] = category_name
            paper["pdf_url"] = pdf_url
            paper["pdf_path"] = str(pdf_path)
            records.append(paper)
            print(f"[{category_name}] downloaded {len(records)}/{target_count}: {arxiv_id}")

            time.sleep(max(delay_seconds / 2, 0.1))

        start += page_size
        time.sleep(delay_seconds)

    return records


def write_metadata(records: List[Dict[str, str]], out_dir: Path) -> None:
    json_path = out_dir / "metadata.json"
    csv_path = out_dir / "metadata.csv"

    json_path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    fieldnames = [
        "category",
        "arxiv_id",
        "title",
        "authors",
        "published",
        "primary_category",
        "arxiv_abs_url",
        "pdf_url",
        "pdf_path",
        "summary",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in records:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download open-access research paper PDFs from arXiv by category."
    )
    parser.add_argument(
        "--output-dir",
        default="paper_collection",
        help="Output folder where PDFs and metadata will be stored.",
    )
    parser.add_argument(
        "--per-category",
        type=int,
        default=10,
        help="Number of papers to download per category (default: 10).",
    )
    parser.add_argument(
        "--page-size",
        type=int,
        default=50,
        help="Number of results requested from arXiv per API call (default: 50).",
    )
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=3.0,
        help="Delay between API calls to be polite to arXiv (default: 3.0).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Collecting research papers from arXiv (open-access source)...")
    print(f"Output directory: {out_dir.resolve()}")
    print(f"Target per category: {args.per_category}")

    all_records: List[Dict[str, str]] = []
    seen_ids: Set[str] = set()

    for category, query in DEFAULT_QUERIES.items():
        category_records = collect_category(
            category_name=category,
            query=query,
            target_count=args.per_category,
            out_dir=out_dir,
            page_size=args.page_size,
            seen_ids=seen_ids,
            delay_seconds=args.delay_seconds,
        )
        all_records.extend(category_records)
        print(f"[{category}] completed with {len(category_records)} papers.")

    write_metadata(all_records, out_dir)

    expected = args.per_category * len(DEFAULT_QUERIES)
    print(f"\nDone. Downloaded {len(all_records)} / {expected} papers.")
    print(f"Metadata written to: {out_dir / 'metadata.json'} and {out_dir / 'metadata.csv'}")

    if len(all_records) < expected:
        print(
            "Warning: Fewer papers were downloaded than requested. "
            "Try increasing --page-size or rerun later."
        )
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
