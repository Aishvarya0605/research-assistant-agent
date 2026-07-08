# Majority of the code is from past HW assignments
#!/usr/bin/env python3
import csv
import json
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from dotenv import load_dotenv
from pymilvus import Collection, CollectionSchema, DataType, FieldSchema, connections, utility


load_dotenv()

MILVUS_HOST = "35.238.95.130"
MILVUS_PORT = "19530"
CONN_ID = "learn"
DB_NAME = "project"

EMBEDDINGS_ROOT = Path("embeddings")
METADATA_CSV = Path("paper_collection/metadata.csv")
EMBEDDING_DIM = 1536
INSERT_BATCH_SIZE = 128


def get_connection() -> None:
    connections.add_connection(
        learn={
            "host": MILVUS_HOST,
            "port": MILVUS_PORT,
            "username": "",
            "password": "",
        }
    )
    connections.connect(alias=CONN_ID,db_name=DB_NAME)


def normalize_pdf_key(pdf_path: str) -> str:
    text = pdf_path.strip().replace("\\", "/")
    if text.startswith("paper_collection/"):
        return text[len("paper_collection/") :]
    return text


def load_metadata() -> Dict[str, Dict[str, str]]:
    if not METADATA_CSV.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {METADATA_CSV}")

    metadata_by_pdf: Dict[str, Dict[str, str]] = {}
    with METADATA_CSV.open("r", encoding="utf-8", newline="") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            key = normalize_pdf_key(row.get("pdf_path", ""))
            if not key:
                continue
            metadata_by_pdf[key] = {
                "category": (row.get("category", "") or "").strip(),
                "title": (row.get("title", "") or "").strip(),
                "authors": (row.get("authors", "") or "").strip(),
                "published": (row.get("published", "") or "").strip(),
                "summary": (row.get("summary", "") or "").strip(),
                "pdf_url": (row.get("pdf_url", "") or "").strip(),
                "pdf_path": (row.get("pdf_path", "") or "").strip(),
            }
    return metadata_by_pdf


def list_embedding_files() -> List[Path]:
    if not EMBEDDINGS_ROOT.exists() or not EMBEDDINGS_ROOT.is_dir():
        raise FileNotFoundError(
            "Embeddings folder not found. Expected folder: embeddings. "
            "Please run create_pdf_embeddings.py first."
        )

    files = sorted(
        [
            p
            for p in EMBEDDINGS_ROOT.rglob("*.json")
            if p.is_file() and p.name != "summary.json"
        ]
    )
    if not files:
        raise FileNotFoundError(
            "No embedding JSON files found in embeddings/. "
            "Please run create_pdf_embeddings.py first."
        )
    return files


def iter_embedding_rows(
    embedding_files: List[Path],
    metadata_by_pdf: Dict[str, Dict[str, str]],
) -> Iterable[Tuple[Dict[str, str], List[float]]]:
    for file_path in embedding_files:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        source_pdf = normalize_pdf_key(str(payload.get("source_pdf", "")))
        if not source_pdf:
            continue

        metadata = metadata_by_pdf.get(source_pdf)
        if metadata is None:
            raise ValueError(
                f"Metadata missing for source_pdf '{source_pdf}'. "
                f"Expected corresponding row in {METADATA_CSV}."
            )

        vectors = payload.get("embeddings", [])
        if not isinstance(vectors, list) or not vectors:
            continue

        for vector in vectors:
            if not isinstance(vector, list) or len(vector) != EMBEDDING_DIM:
                raise ValueError(
                    f"Invalid embedding dimension in {file_path}: "
                    f"expected {EMBEDDING_DIM}, got {len(vector) if isinstance(vector, list) else 'non-list'}"
                )
            yield metadata, vector


def drop_collection(collection_name: str) -> None:
    if utility.has_collection(collection_name, using=CONN_ID):
        Collection(collection_name, using=CONN_ID).drop()
        print(f"Collection '{collection_name}' dropped")


def create_collection(collection_name: str) -> Collection:
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=2048),
        FieldSchema(name="authors", dtype=DataType.VARCHAR, max_length=8192),
        FieldSchema(name="published", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="summary", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="pdf_url", dtype=DataType.VARCHAR, max_length=1024),
        FieldSchema(name="pdf_path", dtype=DataType.VARCHAR, max_length=1024),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM),
    ]

    schema = CollectionSchema(fields, description="Research papers with metadata and embeddings")
    return Collection(name=collection_name, schema=schema, using=CONN_ID)


def _wait_for_index_build(collection: Collection, poll_s: float = 1.0) -> None:
    if hasattr(utility, "wait_for_index_building_complete"):
        utility.wait_for_index_building_complete(collection.name, using=CONN_ID)
        return
    while True:
        progress = utility.index_building_progress(collection.name, using=CONN_ID)
        if isinstance(progress, dict):
            total_rows = progress.get("total_rows")
            indexed_rows = progress.get("indexed_rows")
            if total_rows is not None and indexed_rows is not None and total_rows == indexed_rows:
                break
        else:
            break
        time.sleep(poll_s)


def insert_all_rows(
    collection: Collection,
    embedding_files: List[Path],
    metadata_by_pdf: Dict[str, Dict[str, str]],
) -> int:
    total_rows = 0
    batch_category: List[str] = []
    batch_title: List[str] = []
    batch_authors: List[str] = []
    batch_published: List[str] = []
    batch_summary: List[str] = []
    batch_pdf_url: List[str] = []
    batch_pdf_path: List[str] = []
    batch_embedding: List[List[float]] = []

    def flush_batch() -> int:
        if not batch_embedding:
            return 0
        result = collection.insert(
            [
                batch_category,
                batch_title,
                batch_authors,
                batch_published,
                batch_summary,
                batch_pdf_url,
                batch_pdf_path,
                batch_embedding,
            ]
        )
        inserted = result.insert_count
        batch_category.clear()
        batch_title.clear()
        batch_authors.clear()
        batch_published.clear()
        batch_summary.clear()
        batch_pdf_url.clear()
        batch_pdf_path.clear()
        batch_embedding.clear()
        return inserted

    for metadata, vector in iter_embedding_rows(embedding_files, metadata_by_pdf):
        batch_category.append(metadata["category"])
        batch_title.append(metadata["title"])
        batch_authors.append(metadata["authors"])
        batch_published.append(metadata["published"])
        batch_summary.append(metadata["summary"])
        batch_pdf_url.append(metadata["pdf_url"])
        batch_pdf_path.append(metadata["pdf_path"])
        batch_embedding.append(vector)

        if len(batch_embedding) >= INSERT_BATCH_SIZE:
            total_rows += flush_batch()

    total_rows += flush_batch()
    collection.flush()
    return total_rows


def run_index_experiment(
    index_name: str,
    collection_name: str,
    index_params: Dict,
    embedding_files: List[Path],
    metadata_by_pdf: Dict[str, Dict[str, str]],
) -> Dict[str, float]:
    print(f"\nExperimenting: {index_name}")
    drop_collection(collection_name)

    collection = create_collection(collection_name)
    inserted_rows = insert_all_rows(collection, embedding_files, metadata_by_pdf)
    print(f"Inserted {inserted_rows} rows into '{collection_name}'")

    start = time.perf_counter()
    collection.create_index(field_name="embedding", index_params=index_params)
    _wait_for_index_build(collection)
    index_time = time.perf_counter() - start
    print(f"{index_name} index built in {index_time:.3f}s")

    drop_collection(collection_name)
    return {"index_time": index_time, "rows": float(inserted_rows)}


def run_all_experiments() -> Dict[str, Dict[str, float]]:
    metadata_by_pdf = load_metadata()
    embedding_files = list_embedding_files()

    print(f"Loaded metadata rows: {len(metadata_by_pdf)}")
    print(f"Found embedding files: {len(embedding_files)}")

    experiments = [
        (
            "IVF_PQ",
            "papers_ivf_pq",
            {
                "index_type": "IVF_PQ",
                "metric_type": "L2",
                "params": {"nlist": 128, "m": 16, "nbits": 8},
            },
        ),
        (
            "DiskANN",
            "papers_diskann",
            {
                "index_type": "DISKANN",
                "metric_type": "L2",
                "params": {},
            },
        ),
        (
            "HNSW",
            "papers_hnsw",
            {
                "index_type": "HNSW",
                "metric_type": "L2",
                "params": {"M": 16, "efConstruction": 200},
            },
        ),
    ]

    results: Dict[str, Dict[str, float]] = {}
    for index_name, collection_name, index_params in experiments:
        results[index_name] = run_index_experiment(
            index_name=index_name,
            collection_name=collection_name,
            index_params=index_params,
            embedding_files=embedding_files,
            metadata_by_pdf=metadata_by_pdf,
        )

    print("\nIndexing time results")
    print(f"{'Index Type':<12} {'Rows':<10} {'Index Build Time (s)':<22}")
    for name in ["IVF_PQ", "DiskANN", "HNSW"]:
        r = results[name]
        print(f"{name:<12} {int(r['rows']):<10} {r['index_time']:<22.3f}")

    return results


def main() -> int:
    try:
        get_connection()
        run_all_experiments()
        return 0
    except Exception as exc:
        print(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
