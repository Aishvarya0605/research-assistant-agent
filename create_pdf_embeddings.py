#!/usr/bin/env python3
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from dotenv import load_dotenv

try:
    from pypdf import PdfReader
except Exception as exc:
    raise ImportError(
        "pypdf is required. Install with: pip install pypdf"
    ) from exc


PDF_ROOT = Path("paper_collection")
EMBEDDINGS_ROOT = Path("embeddings")
CHUNK_SIZE = 2000
CHUNK_OVERLAP = 200
BATCH_SIZE = 16


def find_pdf_files(pdf_root: Path) -> List[Path]:
    return sorted([p for p in pdf_root.rglob("*.pdf") if p.is_file()])


def extract_pdf_text(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text)
    return "\n".join(pages).strip()


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    if not text:
        return []

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: List[str] = []
    start = 0
    text_len = len(text)
    step = chunk_size - chunk_overlap

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += step

    return chunks


def batched(values: List[str], size: int) -> List[List[str]]:
    return [values[i : i + size] for i in range(0, len(values), size)]


def embed_chunks(
    embedding_model: GoogleGenerativeAIEmbeddings,
    chunks: List[str],
    batch_size: int,
) -> List[List[float]]:
    all_vectors: List[List[float]] = []
    for batch in batched(chunks, batch_size):
        vectors = embedding_model.embed_documents(batch, output_dimensionality=1536)
        all_vectors.extend(vectors)
    return all_vectors


def build_output_path(pdf_root: Path, embeddings_root: Path, pdf_path: Path) -> Path:
    relative_pdf = pdf_path.relative_to(pdf_root)
    return (embeddings_root / relative_pdf).with_suffix(".json")


def process_pdf(
    embedding_model: GoogleGenerativeAIEmbeddings,
    pdf_root: Path,
    embeddings_root: Path,
    pdf_path: Path,
    chunk_size: int,
    chunk_overlap: int,
    batch_size: int,
) -> Tuple[bool, Dict[str, object]]:
    rel_pdf = str(pdf_path.relative_to(pdf_root))
    output_path = build_output_path(pdf_root, embeddings_root, pdf_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        text = extract_pdf_text(pdf_path)
        chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if not chunks:
            return False, {"pdf": rel_pdf, "reason": "No extractable text"}

        vectors = embed_chunks(embedding_model, chunks, batch_size=batch_size)
        if not vectors:
            return False, {"pdf": rel_pdf, "reason": "No embeddings generated"}

        result = {
            "source_pdf": rel_pdf,
            "model": "gemini-embedding-001",
            "output_dimensionality": 1536,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "num_chunks": len(chunks),
            "chunks": chunks,
            "embeddings": vectors,
        }

        output_path.write_text(json.dumps(result), encoding="utf-8")
        return True, {
            "pdf": rel_pdf,
            "embedding_file": str(output_path),
            "num_chunks": len(chunks),
        }
    except Exception as exc:
        return False, {"pdf": rel_pdf, "reason": str(exc)}


def main() -> int:
    if load_dotenv is not None:
        load_dotenv()

    if not os.getenv("GOOGLE_API_KEY"):
        print("Missing GOOGLE_API_KEY in environment.")
        return 1

    pdf_root = PDF_ROOT
    embeddings_root = EMBEDDINGS_ROOT

    if not pdf_root.exists() or not pdf_root.is_dir():
        print(f"PDF root folder not found: {pdf_root}")
        return 1

    pdf_files = find_pdf_files(pdf_root)
    if not pdf_files:
        print(f"No PDF files found under: {pdf_root}")
        return 1

    embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

    print(f"Found {len(pdf_files)} PDF files under {pdf_root}")
    print(f"Saving embeddings to: {embeddings_root.resolve()}")

    success_count = 0
    failed: List[Dict[str, object]] = []
    records: List[Dict[str, object]] = []

    for idx, pdf_path in enumerate(pdf_files, start=1):
        ok, info = process_pdf(
            embedding_model=embedding_model,
            pdf_root=pdf_root,
            embeddings_root=embeddings_root,
            pdf_path=pdf_path,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            batch_size=BATCH_SIZE,
        )

        if ok:
            success_count += 1
            records.append(info)
            print(f"[{idx}/{len(pdf_files)}] Embedded: {info['pdf']}")
        else:
            failed.append(info)
            print(f"[{idx}/{len(pdf_files)}] Failed: {info['pdf']} -> {info['reason']}")

    summary = {
        "pdf_root": str(pdf_root),
        "embeddings_root": str(embeddings_root),
        "model": "gemini-embedding-001",
        "output_dimensionality": 1536,
        "total_pdfs": len(pdf_files),
        "successful": success_count,
        "failed": len(failed),
        "records": records,
        "failures": failed,
    }
    embeddings_root.mkdir(parents=True, exist_ok=True)
    (embeddings_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nEmbedding generation complete.")
    print(f"Successful: {success_count}, Failed: {len(failed)}")
    print(f"Summary file: {embeddings_root / 'summary.json'}")

    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
