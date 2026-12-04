"""Apply process/status_overrides.csv to an existing data snapshot, without rebuilding it.

process.build_structure applies the overrides when structure.db is rebuilt, which needs
the raw downloads. This script brings a downloaded snapshot up to date with the CSV in
the repo, so a hand-curated status fix ships with the code instead of a new snapshot:

  data/structure.db  documents.status / status_reason / superseded_by
  data/index/bm25.db chunks.status (used as a filter)

Qdrant payloads are synced from structure.db afterwards by scripts/ensure_qdrant.py.
Idempotent; runs on every container start (scripts/entrypoint.sh).

    python -m scripts.apply_status_overrides
"""

from __future__ import annotations

import sqlite3

from ingest.common import PROJECT_ROOT
from process.build_structure import apply_overrides, load_overrides

DATA = PROJECT_ROOT / "data"


def main() -> None:
    overrides = load_overrides()
    if not overrides:
        print("no status overrides")
        return
    con = sqlite3.connect(DATA / "structure.db")
    ids = list(overrides)
    q = ",".join("?" * len(ids))
    current = {r[0]: {"status": r[1], "status_reason": r[2], "superseded_by": r[3]} for r in con.execute(
        f"SELECT doc_id, status, status_reason, superseded_by FROM documents WHERE doc_id IN ({q})", ids)}
    wanted = {k: dict(v) for k, v in current.items()}
    apply_overrides(wanted, overrides)
    changed = [d for d in wanted if wanted[d] != current[d]]
    with con:
        for d in changed:
            w = wanted[d]
            con.execute("UPDATE documents SET status=?, status_reason=?, superseded_by=? WHERE doc_id=?",
                        (w["status"], w["status_reason"], w["superseded_by"], d))
    con.close()

    bm25 = DATA / "index" / "bm25.db"
    n_chunks = 0
    if bm25.exists():
        con = sqlite3.connect(bm25)
        with con:
            for d, w in wanted.items():
                n_chunks += con.execute("UPDATE chunks SET status=? WHERE doc_id=? AND status IS NOT ?",
                                        (w["status"], d, w["status"])).rowcount
        con.close()
    missing = sorted(set(ids) - set(current))
    print(f"status overrides: {len(changed)} document(s) updated, {n_chunks} bm25 chunk(s)"
          + (f"; not in this snapshot: {', '.join(missing)}" if missing else ""))


if __name__ == "__main__":
    main()
