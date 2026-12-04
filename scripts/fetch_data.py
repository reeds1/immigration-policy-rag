"""Download the prebuilt data snapshot (indexes + vectors) instead of rebuilding it.

Rebuilding from scratch takes ~15 min of downloads plus hours of CPU embedding,
so maintainers publish a snapshot as a GitHub Release asset
(python -m scripts.make_data_bundle) and it is fetched here. Does nothing if
the data is already present. Checksums in data/SNAPSHOT_SHA256SUMS are verified.

    python -m scripts.fetch_data                    # default: the latest published snapshot
    DATA_URL=<url> python -m scripts.fetch_data     # another snapshot
    python -m scripts.fetch_data --force            # download even if data/ is filled

DATA_URL may be any direct https URL (GitHub Release asset) or a Google Drive
share link. The archive is .zip / .tar.gz / .tar and holds a top-level data/
directory (or the contents of data/).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

from ingest.common import PROJECT_ROOT

DATA = PROJECT_ROOT / "data"
DEFAULT_URL = "https://github.com/reeds1/immigration-policy-rag/releases/download/data-2026-12-02/data_snapshot_2026-12-02.zip"
REQUIRED = [
    "structure.db",
    "index/bm25.db",
    "index/vectors/chunk_ids.json",
    "processed/chunks.jsonl",
]


def missing() -> list[str]:
    out = [p for p in REQUIRED if not (DATA / p).exists()]
    if not any((DATA / "index" / "vectors").glob("shard_*.npy")):
        out.append("index/vectors/shard_*.npy")
    return out


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if "drive.google.com" in url or "docs.google.com" in url:
        try:
            import gdown
        except ImportError:
            raise SystemExit("Google Drive links need gdown: pip install gdown")
        if not gdown.download(url, str(dest), quiet=False, fuzzy=True):
            raise SystemExit("Google Drive download failed. Is the file shared as 'Anyone with the link'?")
        return
    import requests
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for block in r.iter_content(1 << 20):
                f.write(block)


def verify_checksums() -> None:
    sums = DATA / "SNAPSHOT_SHA256SUMS"
    if not sums.exists():
        print("no SNAPSHOT_SHA256SUMS in the archive, skipping checksum verification")
        return
    bad = []
    for line in sums.read_text().splitlines():
        digest, rel = line.split(maxsplit=1)
        p = PROJECT_ROOT / rel
        h = hashlib.sha256()
        with p.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() != digest:
            bad.append(rel)
    if bad:
        raise SystemExit(f"checksum mismatch: {', '.join(bad)}")
    print("checksums OK")


def extract(archive: Path) -> None:
    """Extract into PROJECT_ROOT (if members start with data/) or into data/; refuses paths that escape."""
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            names = z.namelist()
            target = PROJECT_ROOT if all(n.startswith("data/") for n in names if n.strip("/")) else DATA
            root = target.resolve()
            for n in names:
                if not (root / n).resolve().is_relative_to(root):
                    raise SystemExit(f"unsafe path in archive: {n}")
            z.extractall(target)
    else:
        with tarfile.open(archive) as t:
            names = [m.name.lstrip("./") for m in t.getmembers()]
            target = PROJECT_ROOT if all(n.startswith("data") for n in names if n) else DATA
            target.mkdir(parents=True, exist_ok=True)
            t.extractall(target, filter="data")   # "data" filter blocks absolute paths, .., links outside


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=os.environ.get("DATA_URL") or DEFAULT_URL)
    ap.add_argument("--force", action="store_true", help="download even if the data is present")
    args = ap.parse_args()

    todo = missing()
    if not todo and not args.force:
        print("data already present, nothing to download")
        return
    tmp = DATA / "_download" / "bundle"
    print(f"downloading data bundle -> {tmp}")
    download(args.url, tmp)
    print("extracting ...")
    extract(tmp)
    shutil.rmtree(tmp.parent, ignore_errors=True)
    verify_checksums()
    still = missing()
    if still:
        sys.exit(f"archive extracted but still missing: {', '.join(still)}")
    print("data ready")


if __name__ == "__main__":
    main()
