"""Shared helpers for the ingestion scripts: HTTP session, paths, JSONL I/O."""

from __future__ import annotations

import html
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

USER_AGENT = "immigration-policy-rag/0.1 (university course project)"


def make_session() -> requests.Session:
    """requests session with retries/backoff on transient errors and 429s."""
    s = requests.Session()
    retry = Retry(
        total=6,
        backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        respect_retry_after_header=True,
    )
    s.mount("https://", HTTPAdapter(max_retries=retry))
    # requests already sends Accept-Encoding: gzip, which eCFR requires.
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def get_json(session: requests.Session, url: str, params=None, timeout: int = 60) -> dict:
    r = session.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    tmp.replace(path)
    return n


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


_TAG_RE = re.compile(r"<[^>]+>")


def html_to_text(raw: str) -> str:
    """Strip tags from FR raw-text (<html><pre>...</pre>) or body HTML pages."""
    text = re.sub(r"(?i)<br\s*/?>|</p>|</h\d>|</li>|</tr>", "\n", raw)
    text = _TAG_RE.sub("", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def paginate_fr(session: requests.Session, url: str, params) -> Iterator[dict]:
    """Yield results across pages of a Federal Register API search.

    The API returns a full `next_page_url` (cursor-based), so after the first
    request we just follow it.
    """
    data = get_json(session, url, params=params)
    total = data.get("count", 0)
    seen = 0
    while True:
        for r in data.get("results", []) or []:
            seen += 1
            yield r
        nxt = data.get("next_page_url")
        if not nxt:
            break
        time.sleep(0.3)
        data = get_json(session, nxt)
    if seen != total:
        print(f"  warning: API reported count={total} but yielded {seen}")
