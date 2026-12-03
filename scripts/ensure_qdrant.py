"""Make sure the Qdrant server holds the vectors; load them if not.

Waits for the server (QDRANT_URL), compares the point count with chunks.jsonl,
and runs the load stage of index.build_vectors only when they differ, so a
container restart does not reload 65k points.

    QDRANT_URL=http://localhost:6333 python -m scripts.ensure_qdrant
"""

from __future__ import annotations

import os
import sys
import time

from index import build_vectors as bv


def main() -> None:
    url = os.environ.get("QDRANT_URL")
    if not url:
        print("QDRANT_URL not set: the retriever will use local Qdrant files (slow above ~20k points)")
        return
    from qdrant_client import QdrantClient
    client = QdrantClient(url=url, timeout=30)
    for i in range(60):
        try:
            client.get_collections()
            break
        except Exception:
            if i == 59:
                sys.exit(f"Qdrant at {url} is not reachable")
            time.sleep(2)

    with bv.CHUNKS.open(encoding="utf-8") as f:
        n_chunks = sum(1 for _ in f)
    have = client.count(bv.COLLECTION).count if client.collection_exists(bv.COLLECTION) else 0
    client.close()
    if have == n_chunks:
        print(f"Qdrant already holds {have} points")
        return
    print(f"Qdrant holds {have} points, chunks.jsonl has {n_chunks}: loading vectors ...")
    bv.load_qdrant(bv.load_chunks(None), url)


if __name__ == "__main__":
    main()
