"""Fetch the current Public Inspection documents relevant to immigration.

Public Inspection documents are filed but not yet published in the Federal
Register. They carry no CFR references, so relevance is decided by agency
(immigration agencies are kept outright) or by an immigration keyword in the
title (for broad agencies such as DHS, DOL, or State).

Each run appends to data/raw/public_inspection/documents.jsonl keyed by
document_number, and marks a record `published: true` once the same number
appears in data/raw/federal_register/documents.jsonl, so it can be dropped in
favor of the published version (dedup step from the proposal).

Usage:
  python -m ingest.fetch_public_inspection
  python -m ingest.fetch_public_inspection --all   # keep every agency (debug)
"""

from __future__ import annotations

import argparse
import re
import time

from .common import RAW_DIR, get_json, html_to_text, make_session, now_iso, read_jsonl, write_json, write_jsonl

API = "https://www.federalregister.gov/api/v1/public-inspection-documents/current.json"
OUT_DIR = RAW_DIR / "public_inspection"
TEXT_DIR = OUT_DIR / "text"
FR_DOCS = RAW_DIR / "federal_register" / "documents.jsonl"

IMMIGRATION_AGENCIES = {
    "u-s-citizenship-and-immigration-services",
    "u-s-immigration-and-customs-enforcement",
    "u-s-customs-and-border-protection",
    "executive-office-for-immigration-review",
    "immigration-and-naturalization-service",
}
KEYWORDS = re.compile(
    r"immigra|nonimmigrant|visa|H-1B|H-2[AB]|\bOPT\b|F-1|J-1|green card|naturaliz|asylum|refugee|"
    r"employment authorization|\bEAD\b|SEVP|SEVIS|alien|parole|deferred action|labor certification|"
    r"temporary protected status|\bTPS\b|citizenship",
    re.IGNORECASE,
)


def is_relevant(doc: dict) -> bool:
    slugs = {a.get("slug") for a in doc.get("agencies") or []}
    if slugs & IMMIGRATION_AGENCIES:
        return True
    title = " ".join(str(doc.get(k) or "") for k in ("title", "toc_subject", "toc_doc", "subject_1", "subject_2"))
    return bool(KEYWORDS.search(title))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="keep all documents regardless of relevance")
    args = ap.parse_args()

    session = make_session()
    fetched_at = now_iso()
    data = get_json(session, API)
    results = data.get("results", []) or []
    kept = [d for d in results if args.all or is_relevant(d)]
    print(f"public inspection: {len(results)} current documents, {len(kept)} relevant")

    store = {d["document_number"]: d for d in read_jsonl(OUT_DIR / "documents.jsonl")}
    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    for d in kept:
        num = d["document_number"]
        rec = {
            k: d.get(k)
            for k in (
                "document_number", "type", "title", "filing_type", "filed_at", "publication_date",
                "docket_numbers", "num_pages", "html_url", "pdf_url", "raw_text_url", "editorial_note",
            )
        }
        rec["agencies"] = [{"name": a.get("name") or a.get("raw_name"), "slug": a.get("slug")} for a in d.get("agencies") or []]
        rec["status_label"] = "not yet officially published"
        rec["first_seen_at"] = store.get(num, {}).get("first_seen_at", fetched_at)
        rec["ingested_at"] = fetched_at
        store[num] = rec

        path = TEXT_DIR / f"{num}.txt"
        if rec["raw_text_url"] and not path.exists():
            r = session.get(rec["raw_text_url"], timeout=60)
            if r.ok and r.text.strip():
                path.write_text(html_to_text(r.text), encoding="utf-8")
            time.sleep(0.2)

    published = {d["document_number"] for d in read_jsonl(FR_DOCS)}
    for num, rec in store.items():
        rec["published"] = num in published

    rows = sorted(store.values(), key=lambda d: (d.get("filed_at") or "", d["document_number"]))
    write_jsonl(OUT_DIR / "documents.jsonl", rows)
    write_json(
        OUT_DIR / "manifest.json",
        {
            "fetched_at": fetched_at,
            "current_count": len(results),
            "relevant_this_run": len(kept),
            "stored_total": len(rows),
            "already_published": sum(r["published"] for r in rows),
        },
    )
    for d in kept:
        print(f"  {d['document_number']}  {d.get('type')}  {d.get('title', '')[:90]}")


if __name__ == "__main__":
    main()
