"""Package a consistent data snapshot for collaborators.

Everything needed to run retrieval without re-ingesting or re-embedding:
  data/structure.db                      status index
  data/index/bm25.db                     BM25 index + chunk text
  data/index/vectors/                    bge-m3 embeddings (shards + chunk_ids.json)
  data/processed/chunks.jsonl            needed by `build_vectors --stage load`
  data/raw/federal_register/manifest.json, data/raw/ecfr/manifest.json   data-as-of dates
  data/SNAPSHOT.json                     dates, counts, git commit
  data/SNAPSHOT_SHA256SUMS               checksums (verify with `shasum -a 256 -c`)

These files must come from the same build: vectors are matched to chunks by
chunk_id, so re-chunking on another machine would make the vectors unusable.
The script refuses to package if they disagree.

Usage:
  python -m scripts.make_data_bundle            # -> dist/data_snapshot_<date>.zip
  python -m scripts.make_data_bundle --suffix r2   # same data date, rebuilt -> ..._<date>-r2.zip
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DIST = ROOT / "dist"

FILES = [
    "data/structure.db",
    "data/index/bm25.db",
    "data/processed/chunks.jsonl",
    "data/raw/federal_register/manifest.json",
    "data/raw/ecfr/manifest.json",
]
VECTOR_DIR = "data/index/vectors"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "ingest", "process", "index", "rag"],
                               cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except Exception:
        return None


def check_consistency() -> dict:
    """chunks.jsonl, bm25.db and the vector shards must describe the same chunks."""
    chunk_ids = [json.loads(l)["chunk_id"] for l in (DATA / "processed" / "chunks.jsonl").open(encoding="utf-8")]
    vec_ids = json.loads((ROOT / VECTOR_DIR / "chunk_ids.json").read_text())
    if vec_ids != chunk_ids:
        raise SystemExit("vectors/chunk_ids.json != chunks.jsonl: re-embed (or re-chunking happened) before packaging")
    con = sqlite3.connect(DATA / "index" / "bm25.db")
    bm25_ids = [r[0] for r in con.execute("SELECT chunk_id FROM chunks ORDER BY rowid")]
    if bm25_ids != chunk_ids:
        raise SystemExit("bm25.db is out of date with chunks.jsonl: run python -m index.build_bm25")
    import numpy as np
    shards = sorted((ROOT / VECTOR_DIR).glob("shard_*.npy"))
    n_vec = sum(np.load(s, mmap_mode="r").shape[0] for s in shards)
    if n_vec != len(chunk_ids):
        raise SystemExit(f"{n_vec} vectors for {len(chunk_ids)} chunks: some shards are missing")
    st = sqlite3.connect(DATA / "structure.db")
    docs = dict(st.execute("SELECT source, count(*) FROM documents GROUP BY source").fetchall())
    return {"chunks": len(chunk_ids), "vectors": n_vec, "vector_shards": len(shards), "documents": docs}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suffix", default="", help="added to the zip name, e.g. r2 for a rebuild of the same data date")
    args = ap.parse_args()
    counts = check_consistency()
    fr = json.loads((DATA / "raw" / "federal_register" / "manifest.json").read_text())
    ecfr = json.loads((DATA / "raw" / "ecfr" / "manifest.json").read_text())
    snapshot_date = fr["fetched_at"][:10]

    files = [ROOT / f for f in FILES] + sorted((ROOT / VECTOR_DIR).iterdir())
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"missing: {missing}")

    snapshot = {
        "snapshot_date": snapshot_date,
        "federal_register_fetched_at": fr["fetched_at"],
        "federal_register_latest_document": fr["latest_publication_date"],
        "ecfr_as_of": ecfr["as_of_date"],
        "git_commit": git_commit(),
        "embedding_model": "BAAI/bge-m3 (dense, 1024-d, L2-normalised, float16)",
        **counts,
    }
    sums = {str(f.relative_to(ROOT)): sha256(f) for f in files}
    (DATA / "SNAPSHOT.json").write_text(json.dumps(snapshot, indent=2))
    (DATA / "SNAPSHOT_SHA256SUMS").write_text("".join(f"{h}  {p}\n" for p, h in sums.items()))

    DIST.mkdir(exist_ok=True)
    out = DIST / f"data_snapshot_{snapshot_date}{'-' + args.suffix if args.suffix else ''}.zip"
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in files + [DATA / "SNAPSHOT.json", DATA / "SNAPSHOT_SHA256SUMS"]:
            # .npy float16 barely compresses; store it to save time
            ctype = zipfile.ZIP_STORED if f.suffix == ".npy" else zipfile.ZIP_DEFLATED
            z.write(f, f.relative_to(ROOT), compress_type=ctype)
    raw = sum(f.stat().st_size for f in files)
    print(json.dumps(snapshot, indent=2))
    print(f"\n{out}  {out.stat().st_size / 1e6:.0f} MB (from {raw / 1e6:.0f} MB)")
    print(f"sha256 {sha256(out)}")


if __name__ == "__main__":
    main()
