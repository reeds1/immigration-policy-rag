"""List status decisions a human should review after each data refresh.

  1. manual overrides (process/status_overrides.csv)
  2. rules marked superseded because later rules replaced all their 8 CFR text
  3. rules still in effect although part of their 8 CFR text was replaced later
  4. court-order notices (injunction, vacatur) and the rules they may affect
  5. eCFR sections possibly amended by rules newer than the eCFR snapshot

    python -m scripts.audit_status            # summary + lists
    python -m scripts.audit_status --limit 0  # full lists
"""

from __future__ import annotations

import argparse
import sqlite3

from process.build_structure import DB_PATH

QUERIES = [
    ("Manual overrides",
     "SELECT doc_id, publication_date, title, status, status_reason FROM documents "
     "WHERE status_reason LIKE '%[manual status%' ORDER BY publication_date"),
    ("Superseded: all 8 CFR text replaced by later rules",
     "SELECT doc_id, publication_date, title, superseded_by, status_reason FROM documents "
     "WHERE status_reason LIKE 'All of its 8 CFR text was later replaced%' ORDER BY publication_date"),
    ("Still in effect, but part of its 8 CFR text was replaced later",
     "SELECT doc_id, publication_date, title, status, status_reason FROM documents "
     "WHERE status = 'current' AND status_reason LIKE '%were later replaced by%' ORDER BY publication_date"),
    ("Court-order notices, and rules they may affect (set the status in status_overrides.csv)",
     "SELECT doc_id, publication_date, title, status, status_reason FROM documents "
     "WHERE status_reason LIKE '%Court-order notice%' ORDER BY publication_date"),
    ("eCFR sections possibly amended by newer rules",
     "SELECT section, heading, amended_by, '', '' FROM ecfr_sections WHERE possibly_amended = 1 ORDER BY section"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(DB_PATH))
    ap.add_argument("--limit", type=int, default=15, help="rows shown per list (0 = all)")
    args = ap.parse_args()
    con = sqlite3.connect(args.db)
    for title, sql in QUERIES:
        rows = con.execute(sql).fetchall()
        print(f"\n== {title}: {len(rows)}")
        for r in rows if args.limit == 0 else rows[:args.limit]:
            a, b, c, d, e = r
            print(f"  {a:<12} {b or '':<10} {(c or '')[:70]}")
            if d or e:
                print(f"  {'':<12} {d or ''}  {(e or '')[:150]}")
        if args.limit and len(rows) > args.limit:
            print(f"  ... {len(rows) - args.limit} more (--limit 0)")
    con.close()


if __name__ == "__main__":
    main()
