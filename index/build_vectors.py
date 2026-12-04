"""Embed chunks with bge-m3 and load them into a local Qdrant collection.

Two stages, so the slow part can be resumed or run on another machine:
  1. embed   chunks.jsonl -> data/index/vectors/shard_*.npy (float16, L2-normalised)
             + chunk_ids.json. Already-written shards are skipped on restart.
  2. load    shards -> Qdrant (local mode, data/index/qdrant), collection "chunks",
             cosine distance, payload = filter fields (no text; text lives in bm25.db).

What is embedded is `embed_text` (title | doc_type | date, heading path, text).
Status is NOT part of it, so status changes only need `set_payload`.

Usage:
  python -m index.build_vectors                  # embed (resumable) + load
  python -m index.build_vectors --stage embed --device mps --batch-size 16
  python -m index.build_vectors --stage load
  python -m index.build_vectors --stage load --url http://localhost:6333   # Qdrant server
  python -m index.build_vectors --limit 2000     # quick test on a subset
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from ingest.common import PROJECT_ROOT

CHUNKS = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
VEC_DIR = PROJECT_ROOT / "data" / "index" / "vectors"
QDRANT_PATH = PROJECT_ROOT / "data" / "index" / "qdrant"
COLLECTION = "chunks"
MODEL_NAME = "BAAI/bge-m3"
DIM = 1024
MAX_SEQ_LEN = 1024   # chunks are <= ~490 words (~700 tokens); bge-m3 supports 8192
SHARD_SIZE = 2048

PAYLOAD_FIELDS = ["chunk_id", "doc_id", "source", "chunk_kind", "doc_type", "status", "relevance",
                  "publication_date", "effective_date", "cfr_parts", "cfr_sections", "cfr_citation",
                  "title", "url"]
INDEXED_FIELDS = ["doc_id", "source", "chunk_kind", "doc_type", "status", "relevance", "cfr_parts"]


def load_chunks(limit: int | None) -> list[dict]:
    out = []
    with CHUNKS.open(encoding="utf-8") as f:
        for line in f:
            out.append(json.loads(line))
            if limit and len(out) >= limit:
                break
    return out


def pick_device(name: str | None) -> str:
    import torch
    if name:
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def model_cached(name: str = MODEL_NAME) -> bool:
    """Check the HF cache on disk without importing huggingface_hub (see load_model)."""
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface"), "hub")
    snaps = Path(hub) / f"models--{name.replace('/', '--')}" / "snapshots"
    return any(snaps.glob("*/config.json"))


def load_model(device: str):
    # HF_HUB_OFFLINE is read when huggingface_hub/transformers are first imported,
    # so it has to be set before importing sentence_transformers. It then holds for the
    # whole process, so only switch it on when the reranker that rag/retrieve.py loads
    # later is cached too - otherwise a fresh machine (bge-m3 cached, reranker not)
    # cannot download the reranker. Same default as rag.retrieve.DEFAULT_RERANKER.
    reranker = os.environ.get("RERANKER", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    prev = os.environ.get("HF_HUB_OFFLINE")
    if prev is None and model_cached() and (not reranker or model_cached(reranker)):
        os.environ["HF_HUB_OFFLINE"] = "1"  # use the cached copy without contacting the Hub
    from sentence_transformers import SentenceTransformer
    try:
        model = SentenceTransformer(MODEL_NAME, device=device, local_files_only=True)
    except Exception:  # not cached yet: download
        if prev is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev
        model = SentenceTransformer(MODEL_NAME, device=device)
    model.max_seq_length = MAX_SEQ_LEN
    if device in ("cuda", "mps"):
        model.half()
    return model


def embed(chunks: list[dict], device: str, batch_size: int) -> None:
    VEC_DIR.mkdir(parents=True, exist_ok=True)
    ids = [c["chunk_id"] for c in chunks]
    ids_path = VEC_DIR / "chunk_ids.json"
    if ids_path.exists() and json.loads(ids_path.read_text()) != ids:
        raise SystemExit(f"{ids_path} does not match chunks.jsonl (re-chunked?). Delete {VEC_DIR} and re-run.")
    ids_path.write_text(json.dumps(ids))

    n_shards = (len(chunks) + SHARD_SIZE - 1) // SHARD_SIZE
    todo = [i for i in range(n_shards) if not (VEC_DIR / f"shard_{i:04d}.npy").exists()]
    if not todo:
        print("all shards already embedded")
        return
    print(f"embedding {len(chunks)} chunks in {n_shards} shards ({len(todo)} to do) on {device}")
    model = load_model(device)
    t0, done = time.time(), 0
    for i in todo:
        part = chunks[i * SHARD_SIZE:(i + 1) * SHARD_SIZE]
        texts = [c["embed_text"] for c in part]
        # sort by length within the shard so batches have similar padding, then restore order
        order = np.argsort([len(t) for t in texts])
        vecs = model.encode([texts[j] for j in order], batch_size=batch_size, normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=False)
        out = np.empty_like(vecs)
        out[order] = vecs
        np.save(VEC_DIR / f"shard_{i:04d}.npy", out.astype(np.float16))
        done += len(part)
        rate = done / (time.time() - t0)
        left = sum(len(chunks[j * SHARD_SIZE:(j + 1) * SHARD_SIZE]) for j in todo if j > i)
        print(f"  shard {i + 1}/{n_shards}: {rate:.0f} chunks/s, ~{left / rate / 60:.0f} min left", flush=True)


def make_client(url: str | None = None, path: str | Path | None = None):
    """Qdrant server if a URL is given (or QDRANT_URL is set), else local file mode.

    Local mode does filtering in Python and gets slow above ~20k points
    (~500 ms/filtered query here); a server (Docker locally, or on the L4 VM)
    uses HNSW + payload indexes.
    """
    from qdrant_client import QdrantClient
    url = url or os.environ.get("QDRANT_URL")
    if url:
        return QdrantClient(url=url, timeout=120)
    return QdrantClient(path=str(path or QDRANT_PATH))


def load_qdrant(chunks: list[dict], url: str | None = None) -> None:
    from qdrant_client import models

    ids = json.loads((VEC_DIR / "chunk_ids.json").read_text())
    if ids != [c["chunk_id"] for c in chunks]:
        raise SystemExit("chunk_ids.json does not match chunks.jsonl; re-run the embed stage")
    n_shards = (len(chunks) + SHARD_SIZE - 1) // SHARD_SIZE
    missing = [i for i in range(n_shards) if not (VEC_DIR / f"shard_{i:04d}.npy").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} shards not embedded yet (first: {missing[0]})")

    client = make_client(url)
    where = url or os.environ.get("QDRANT_URL") or str(QDRANT_PATH)
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(COLLECTION, vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE))
    for f in INDEXED_FIELDS:  # no-op in local mode, used when pointed at a Qdrant server
        try:
            client.create_payload_index(COLLECTION, f, models.PayloadSchemaType.KEYWORD)
        except Exception:
            pass

    t0 = time.time()
    for i in range(n_shards):
        vecs = np.load(VEC_DIR / f"shard_{i:04d}.npy").astype(np.float32)
        part = chunks[i * SHARD_SIZE:(i + 1) * SHARD_SIZE]
        points = [
            models.PointStruct(id=i * SHARD_SIZE + j, vector=vecs[j].tolist(),
                               payload={k: c.get(k) for k in PAYLOAD_FIELDS})
            for j, c in enumerate(part)
        ]
        for s in range(0, len(points), 512):
            client.upsert(COLLECTION, points[s:s + 512], wait=True)
    n = client.count(COLLECTION).count
    client.close()
    print(f"loaded {n} points into {where} [{COLLECTION}] in {time.time() - t0:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["embed", "load", "all"], default="all")
    ap.add_argument("--device", help="cuda / mps / cpu (default: best available)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, help="only the first N chunks (testing; uses a separate dir)")
    ap.add_argument("--url", help="Qdrant server URL, e.g. http://localhost:6333 (default: $QDRANT_URL, else local files)")
    args = ap.parse_args()

    global VEC_DIR, QDRANT_PATH
    if args.limit:
        VEC_DIR = VEC_DIR.with_name(f"vectors_test{args.limit}")
        QDRANT_PATH = QDRANT_PATH.with_name(f"qdrant_test{args.limit}")
    chunks = load_chunks(args.limit)
    if args.stage in ("embed", "all"):
        embed(chunks, pick_device(args.device), args.batch_size)
    if args.stage in ("load", "all"):
        load_qdrant(chunks, args.url)


if __name__ == "__main__":
    main()
