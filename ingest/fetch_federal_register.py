"""Fetch Federal Register documents for the immigration RAG corpus.

Query sets (per the proposal):
  * core:       every document that affects 8 CFR (Rules, Proposed Rules, Notices, ...)
  * supplement: keyword searches (default "H-1B") restricted to Notices and
                Presidential Documents, which often carry no CFR reference.

Outputs (under data/raw/federal_register/):
  documents.jsonl      one metadata record per document, deduplicated by
                       document_number, with `query_sources` listing which
                       queries matched it
  text/<doc>.txt       plain full text of each document
  xml/<doc>.xml        structured XML full text (documents from ~2000 on)
  manifest.json        run info (fetched_at, counts) for incremental updates

Usage:
  python -m ingest.fetch_federal_register                 # full snapshot
  python -m ingest.fetch_federal_register --since 2026-11-20   # incremental
  python -m ingest.fetch_federal_register --terms H-1B OPT "F-1"
  python -m ingest.fetch_federal_register --no-text       # metadata only
"""

from __future__ import annotations

import argparse
import time
from collections import Counter

from .common import (
    RAW_DIR,
    html_to_text,
    make_session,
    now_iso,
    paginate_fr,
    read_jsonl,
    write_json,
    write_jsonl,
)

API = "https://www.federalregister.gov/api/v1/documents.json"
OUT_DIR = RAW_DIR / "federal_register"
TEXT_DIR = OUT_DIR / "text"
XML_DIR = OUT_DIR / "xml"

FIELDS = [
    "document_number",
    "title",
    "type",
    "subtype",
    "action",
    "abstract",
    "dates",
    "publication_date",
    "effective_on",
    "signing_date",
    "comments_close_on",
    "regulation_id_numbers",
    "regulation_id_number_info",
    "docket_ids",
    "cfr_references",
    "agencies",
    "citation",
    "start_page",
    "end_page",
    "page_length",
    "correction_of",
    "corrections",
    "significant",
    "executive_order_number",
    "presidential_document_number",
    "proclamation_number",
    "html_url",
    "pdf_url",
    "raw_text_url",
    "body_html_url",
    "full_text_xml_url",
]


def base_params(since: str | None) -> dict:
    p = {"per_page": 1000, "order": "oldest", "fields[]": FIELDS}
    if since:
        p["conditions[publication_date][gte]"] = since
    return p


def query_core(since: str | None) -> dict:
    return {**base_params(since), "conditions[cfr][title]": 8}


def query_term(term: str, since: str | None) -> dict:
    return {
        **base_params(since),
        "conditions[term]": f'"{term}"',  # phrase search
        "conditions[type][]": ["NOTICE", "PRESDOCU"],
    }


def slim_agencies(agencies) -> list[dict]:
    return [
        {"name": a.get("name") or a.get("raw_name"), "slug": a.get("slug"), "parent_id": a.get("parent_id")}
        for a in (agencies or [])
    ]


def fetch_text(session, doc: dict) -> str | None:
    for key in ("raw_text_url", "body_html_url"):
        url = doc.get(key)
        if not url:
            continue
        r = session.get(url, timeout=60)
        if r.status_code == 200 and r.text.strip():
            return html_to_text(r.text)
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", help="only documents published on/after YYYY-MM-DD (incremental mode)")
    ap.add_argument("--terms", nargs="*", default=["H-1B"], help="supplement keyword queries")
    ap.add_argument("--no-text", action="store_true", help="skip downloading full text")
    ap.add_argument("--no-xml", action="store_true", help="skip downloading structured XML")
    ap.add_argument("--refetch-text", action="store_true", help="re-download text/XML even if cached")
    args = ap.parse_args()

    session = make_session()
    fetched_at = now_iso()

    # Existing records are kept so incremental runs merge rather than overwrite.
    docs: dict[str, dict] = {d["document_number"]: d for d in read_jsonl(OUT_DIR / "documents.jsonl")}
    n_before = len(docs)

    queries = [("cfr:8", query_core(args.since))] + [(f"term:{t}", query_term(t, args.since)) for t in args.terms]
    per_query = {}
    for name, params in queries:
        print(f"[{name}] querying...")
        n = 0
        for r in paginate_fr(session, API, params):
            n += 1
            num = r["document_number"]
            r["agencies"] = slim_agencies(r.get("agencies"))
            prev = docs.get(num, {})
            sources = sorted(set(prev.get("query_sources", [])) | {name})
            r["query_sources"] = sources
            r["first_ingested_at"] = prev.get("first_ingested_at", fetched_at)
            r["ingested_at"] = fetched_at
            docs[num] = r
        per_query[name] = n
        print(f"[{name}] {n} documents")

    rows = sorted(docs.values(), key=lambda d: (d.get("publication_date") or "", d["document_number"]))
    write_jsonl(OUT_DIR / "documents.jsonl", rows)

    missing_text = []
    if not args.no_text:
        TEXT_DIR.mkdir(parents=True, exist_ok=True)
        todo = [d for d in rows if args.refetch_text or not (TEXT_DIR / f"{d['document_number']}.txt").exists()]
        print(f"downloading full text for {len(todo)} documents...")
        for i, d in enumerate(todo, 1):
            try:
                text = fetch_text(session, d)
            except Exception as e:  # keep going; report at the end
                print(f"  {d['document_number']}: {e}")
                text = None
            if text:
                (TEXT_DIR / f"{d['document_number']}.txt").write_text(text, encoding="utf-8")
            else:
                missing_text.append(d["document_number"])
            if i % 100 == 0:
                print(f"  {i}/{len(todo)}")
            time.sleep(0.2)

    # Structured XML (SUM, DATES, REGTEXT, AMDPAR, SECTNO ...) — used for
    # tag-aware chunking and section-level CFR links. Available ~2000 onward.
    missing_xml = []
    if not args.no_xml:
        XML_DIR.mkdir(parents=True, exist_ok=True)
        todo = [
            d for d in rows
            if d.get("full_text_xml_url")
            and (args.refetch_text or not (XML_DIR / f"{d['document_number']}.xml").exists())
        ]
        print(f"downloading XML for {len(todo)} documents...")
        for i, d in enumerate(todo, 1):
            try:
                r = session.get(d["full_text_xml_url"], timeout=60)
                if r.ok and r.content.strip():
                    (XML_DIR / f"{d['document_number']}.xml").write_bytes(r.content)
                else:
                    missing_xml.append(d["document_number"])
            except Exception as e:
                print(f"  {d['document_number']}: {e}")
                missing_xml.append(d["document_number"])
            if i % 100 == 0:
                print(f"  {i}/{len(todo)}")
            time.sleep(0.2)

    types = Counter(d.get("type") for d in rows)
    manifest = {
        "fetched_at": fetched_at,
        "since": args.since,
        "terms": args.terms,
        "per_query_counts": per_query,
        "total_documents": len(rows),
        "new_documents": len(rows) - n_before,
        "by_type": dict(types),
        "latest_publication_date": max((d.get("publication_date") or "" for d in rows), default=None),
        "missing_text": missing_text,
        "with_xml_url": sum(bool(d.get("full_text_xml_url")) for d in rows),
        "missing_xml": missing_xml,
    }
    write_json(OUT_DIR / "manifest.json", manifest)
    print(f"done: {len(rows)} documents ({len(rows) - n_before} new); by type: {dict(types)}")
    if missing_text:
        print(f"no text for {len(missing_text)} documents: {missing_text[:10]}")


if __name__ == "__main__":
    main()
