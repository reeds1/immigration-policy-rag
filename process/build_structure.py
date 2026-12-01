"""Build the structured index (SQLite) that tracks policy status and time.

The vector store only holds text chunks keyed by `doc_id`; everything about
*status* (proposed / current / superseded / withdrawn / pending) and *what
replaced what* lives here and is joined on `doc_id`.

Tables
  documents       one row per FR document, eCFR section, or public-inspection doc
  doc_rin         doc_id <-> RIN (many-to-many)
  doc_cfr         doc_id -> 8 CFR part/section it touches, with how we know:
                    cfr_references  part-level, from FR API metadata
                    regtext         section-level, from <REGTEXT>/<SECTNO> in FR XML
                    amdpar          section-level, from amendatory instructions (<AMDPAR>)
                    text_mention    section-level, regex on plain text (pre-2000 docs, weak)
  ecfr_sections   eCFR section state incl. possibly_amended / amended_by
  ecfr_amendments every (section, FR rule) pair that may post-date the eCFR snapshot

Status rules (grouped by RIN, ordered by publication date)
  Proposed Rule + later final Rule with same RIN  -> superseded (superseded_by = that rule)
  Proposed Rule + later withdrawal with same RIN   -> withdrawn
  Proposed Rule otherwise                          -> proposed
  Interim/temporary Rule + later final Rule        -> superseded
  Rule with effective date after today             -> pending
  Rule otherwise, Notice, Presidential Document    -> current
  Correction                                       -> current, linked via correction_of
  Public inspection, not yet in FR                 -> pending_publication

possibly_amended: an eCFR section is flagged when a current/pending final Rule
amends it (section-level link) and that rule takes effect after the eCFR
as-of date, i.e. the change is not yet reflected in the eCFR text. Rules with
only part-level links flag every section of the part at granularity='part'.

Usage:
  python -m process.build_structure                 # writes data/structure.db
  python -m process.build_structure --today 2026-11-30
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import date
from pathlib import Path

from ingest.common import PROJECT_ROOT, RAW_DIR, read_jsonl

DB_PATH = PROJECT_ROOT / "data" / "structure.db"
FR_DIR = RAW_DIR / "federal_register"
ECFR_DIR = RAW_DIR / "ecfr"
PI_DIR = RAW_DIR / "public_inspection"

SCHEMA = """
DROP TABLE IF EXISTS documents;
DROP TABLE IF EXISTS doc_rin;
DROP TABLE IF EXISTS doc_cfr;
DROP TABLE IF EXISTS ecfr_sections;
DROP TABLE IF EXISTS ecfr_amendments;

CREATE TABLE documents (
  doc_id            TEXT PRIMARY KEY,   -- FR: "2026-23320"; eCFR: "ecfr:214.2"; PI: "pi:2026-24367"
  source            TEXT NOT NULL,      -- federal_register / ecfr / public_inspection
  doc_type          TEXT,               -- Rule / Proposed Rule / Notice / Presidential Document / Correction / ecfr_section ...
  action            TEXT,               -- FR "action" line, e.g. "Interim final rule."
  title             TEXT,
  publication_date  TEXT,
  effective_date    TEXT,
  status            TEXT NOT NULL,      -- current / superseded / withdrawn / proposed / pending / pending_publication
  status_reason     TEXT,               -- human-readable why, shown to the LLM
  superseded_by     TEXT,               -- doc_id that replaced this one
  correction_of     TEXT,               -- for Corrections: the corrected doc_id
  url               TEXT,
  has_xml           INTEGER DEFAULT 0
);
CREATE TABLE doc_rin (doc_id TEXT, rin TEXT, PRIMARY KEY (doc_id, rin));
CREATE TABLE doc_cfr (
  doc_id TEXT, part TEXT, section TEXT, link_source TEXT, instruction TEXT
);
CREATE TABLE ecfr_sections (
  section TEXT PRIMARY KEY, part TEXT, heading TEXT, as_of_date TEXT,
  reserved INTEGER, possibly_amended INTEGER DEFAULT 0, amended_by TEXT
);
CREATE TABLE ecfr_amendments (
  section TEXT, doc_id TEXT, granularity TEXT, effective_date TEXT, publication_date TEXT,
  PRIMARY KEY (section, doc_id)
);
CREATE INDEX idx_rin ON doc_rin(rin);
CREATE INDEX idx_cfr_part ON doc_cfr(part);
CREATE INDEX idx_cfr_section ON doc_cfr(section);
CREATE INDEX idx_doc_status ON documents(status);
"""

SECTION_RE = re.compile(r"\b(\d{1,4}[a-z]?\.\d{1,4}[a-z]?)\b")
SECTION_MARK_RE = re.compile(r"(?:§§?|Sec\.|Secs\.)\s*((?:\d{1,4}[a-z]?\.\d{1,4}[a-z]?(?:\s*(?:,|and|through|-)\s*)?)+)")
FINAL_ACTION_RE = re.compile(r"final rule|interim rule|interim final|temporary rule|direct final", re.I)
INTERIM_RE = re.compile(r"interim|temporary", re.I)
WITHDRAW_RE = re.compile(r"withdraw", re.I)


# --------------------------------------------------------------------------- helpers

CORRECTION_NUM_RE = re.compile(r"^C\d-(.+)$")


def correction_target(d: dict) -> str | None:
    """doc_id this document corrects, if it is a correction.

    FR corrections numbered "C1-2026-17324" are typed by the API as the
    original document's type (e.g. "Proposed Rule"), so detect them by number.
    """
    if d.get("correction_of"):
        # e.g. "https://www.federalregister.gov/api/v1/documents/2016-15673"
        return d["correction_of"].rstrip("/").rsplit("/", 1)[-1]
    m = CORRECTION_NUM_RE.match(d["document_number"])
    return m.group(1) if m else None


def is_final_rule(d: dict) -> bool:
    return (d["type"] == "Rule" and not correction_target(d)
            and not re.search(r"correction", d.get("action") or "", re.I))


def is_withdrawal(d: dict) -> bool:
    return bool(WITHDRAW_RE.search(d.get("action") or ""))


def links_from_xml(path: Path, valid_parts: set[str]) -> list[tuple[str, str | None, str, str | None]]:
    """Section-level 8 CFR links from <REGTEXT TITLE="8">: (part, section, source, instruction)."""
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return []
    out = []
    for rt in root.iter("REGTEXT"):
        if rt.get("TITLE") != "8":
            continue
        part = rt.get("PART")
        found = False
        for amd in rt.iter("AMDPAR"):
            text = " ".join("".join(amd.itertext()).split())
            for m in SECTION_MARK_RE.finditer(text):
                for sec in SECTION_RE.findall(m.group(1)):
                    if sec.split(".")[0] in valid_parts:
                        out.append((sec.split(".")[0], sec, "amdpar", text[:300]))
                        found = True
        for sn in rt.iter("SECTNO"):
            for sec in SECTION_RE.findall("".join(sn.itertext())):
                if sec.split(".")[0] in valid_parts:
                    out.append((sec.split(".")[0], sec, "regtext", None))
                    found = True
        if part and not found:  # e.g. "Revise part 214" or authority-only changes
            out.append((part, None, "regtext", None))
    return out


def links_from_text(path: Path, valid_parts: set[str]) -> list[tuple[str, str, str, None]]:
    """Weak fallback for docs without XML: § mentions in the plain text."""
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8", errors="ignore")
    secs = set()
    for m in SECTION_MARK_RE.finditer(text):
        for sec in SECTION_RE.findall(m.group(1)):
            if sec.split(".")[0] in valid_parts:
                secs.add(sec)
    return [(s.split(".")[0], s, "text_mention", None) for s in sorted(secs)]


# --------------------------------------------------------------------------- status

def assign_statuses(fr_docs: dict[str, dict], rins: dict[str, list[str]], today: str) -> dict[str, dict]:
    """Return {doc_id: {status, status_reason, superseded_by}} for FR documents."""
    st: dict[str, dict] = {}
    for num, d in fr_docs.items():
        t = d["type"]
        if correction_target(d):
            st[num] = {"status": "current", "status_reason": f"Correction of {correction_target(d)}.", "superseded_by": None}
        elif is_withdrawal(d):
            st[num] = {"status": "current", "status_reason": f"Withdrawal notice ({d.get('action')}).", "superseded_by": None}
        elif t == "Proposed Rule":
            st[num] = {"status": "proposed", "status_reason": "Proposed rule; not in force.", "superseded_by": None}
        elif t == "Rule":
            eff = d.get("effective_on")
            if eff and eff > today:
                st[num] = {"status": "pending", "status_reason": f"Final rule published, takes effect {eff}.", "superseded_by": None}
            else:
                st[num] = {"status": "current", "status_reason": "Final rule in effect as published.", "superseded_by": None}
        elif t == "Correction":
            st[num] = {"status": "current", "status_reason": "Correction notice.", "superseded_by": None}
        else:
            st[num] = {"status": "current", "status_reason": f"{t}.", "superseded_by": None}

    by_rin: dict[str, list[dict]] = defaultdict(list)
    for num, rs in rins.items():
        for r in rs:
            by_rin[r].append(fr_docs[num])

    for rin, group in by_rin.items():
        group.sort(key=lambda d: (d.get("publication_date") or "", d["document_number"]))
        for i, d in enumerate(group):
            num = d["document_number"]
            later = group[i + 1:]
            if correction_target(d):
                continue
            if d["type"] == "Proposed Rule" and not is_withdrawal(d):
                wd =next((x for x in later if is_withdrawal(x)), None)
                fin = next((x for x in later if is_final_rule(x)), None)
                if wd and (not fin or wd["publication_date"] <= fin["publication_date"]):
                    st[num] = {"status": "withdrawn",
                               "status_reason": f"Proposal withdrawn by {wd['document_number']} ({wd['publication_date']}).",
                               "superseded_by": wd["document_number"]}
                elif fin:
                    st[num] = {"status": "superseded",
                               "status_reason": f"Proposal finalized by {fin['document_number']} ({fin['publication_date']}, {fin.get('action') or 'Rule'}).",
                               "superseded_by": fin["document_number"]}
            elif d["type"] == "Rule" and INTERIM_RE.search(d.get("action") or ""):
                fin = next((x for x in later if is_final_rule(x) and not INTERIM_RE.search(x.get("action") or "")), None)
                if fin:
                    st[num] = {"status": "superseded",
                               "status_reason": f"Interim/temporary rule replaced by final rule {fin['document_number']} ({fin['publication_date']}).",
                               "superseded_by": fin["document_number"]}

    # A correction has no legal force of its own: it inherits the status of the
    # document it corrects (a correction to a proposal is still only a proposal).
    for num, d in fr_docs.items():
        target = correction_target(d)
        if target and target in st:
            t = st[target]
            st[num] = {"status": t["status"],
                       "status_reason": f"Correction of {target} ({t['status']}: {t['status_reason']})",
                       "superseded_by": t["superseded_by"]}
    return st


# --------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--today", default=date.today().isoformat(), help="reference date for 'pending' (YYYY-MM-DD)")
    ap.add_argument("--db", default=str(DB_PATH))
    args = ap.parse_args()

    ecfr_manifest = json.loads((ECFR_DIR / "manifest.json").read_text())
    as_of = ecfr_manifest["as_of_date"]
    sections = read_jsonl(ECFR_DIR / ecfr_manifest["sections_file"])
    valid_parts = {s["part"] for s in sections if s.get("part")}
    sections_by_part: dict[str, list[str]] = defaultdict(list)
    for s in sections:
        if s["node_type"] == "SECTION":
            sections_by_part[s["part"]].append(s["section"])

    fr_rows = read_jsonl(FR_DIR / "documents.jsonl")
    fr_docs = {d["document_number"]: d for d in fr_rows}
    rins = {num: d.get("regulation_id_numbers") or [] for num, d in fr_docs.items()}
    statuses = assign_statuses(fr_docs, rins, args.today)

    con = sqlite3.connect(args.db)
    con.executescript(SCHEMA)

    # ---- FR documents, RINs, CFR links
    n_links = defaultdict(int)
    for num, d in fr_docs.items():
        s = statuses[num]
        xml_path = FR_DIR / "xml" / f"{num}.xml"
        con.execute(
            "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (num, "federal_register", "Correction" if correction_target(d) else d["type"], d.get("action"),
             d.get("title"), d.get("publication_date"),
             d.get("effective_on"), s["status"], s["status_reason"], s["superseded_by"], correction_target(d),
             d.get("html_url"), int(xml_path.exists())),
        )
        con.executemany("INSERT OR IGNORE INTO doc_rin VALUES (?,?)", [(num, r) for r in rins[num]])

        links: list[tuple] = []
        for ref in d.get("cfr_references") or []:
            if ref.get("title") == 8 and ref.get("part"):
                links.append((str(ref["part"]), None, "cfr_references", None))
        if xml_path.exists():
            links += links_from_xml(xml_path, valid_parts)
        else:
            links += links_from_text(FR_DIR / "text" / f"{num}.txt", valid_parts)
        seen = set()
        for part, sec, src, instr in links:
            key = (part, sec, src)
            if key in seen:
                continue
            seen.add(key)
            n_links[src] += 1
            con.execute("INSERT INTO doc_cfr VALUES (?,?,?,?,?)", (num, part, sec, src, instr))

    # ---- Public inspection (only those not yet published in FR)
    n_pi = 0
    for p in read_jsonl(PI_DIR / "documents.jsonl"):
        if p["document_number"] in fr_docs:
            continue
        n_pi += 1
        con.execute(
            "INSERT INTO documents (doc_id, source, doc_type, title, publication_date, status, status_reason, url) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (f"pi:{p['document_number']}", "public_inspection", p.get("type"), p.get("title"), p.get("publication_date"),
             "pending_publication", f"Filed for public inspection {p.get('filed_at')}; not yet officially published.",
             p.get("html_url")),
        )

    # ---- eCFR sections + possibly_amended
    for s in sections:
        con.execute(
            "INSERT INTO documents (doc_id, source, doc_type, title, publication_date, status, status_reason, url) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (f"ecfr:{s['section']}", "ecfr", "ecfr_section", s["heading"], as_of, "current",
             f"Current eCFR text as of {as_of}.",
             f"https://www.ecfr.gov/current/title-8/section-{s['section']}"),
        )
        con.execute("INSERT OR IGNORE INTO ecfr_sections VALUES (?,?,?,?,?,0,NULL)",
                    (s["section"], s["part"], s["heading"], as_of, int(s["reserved"])))

    # A final rule not yet reflected in eCFR: effective after the snapshot date
    # (or, if no effective date, published after it).
    late_rules = con.execute(
        """SELECT doc_id, effective_date, publication_date FROM documents
           WHERE source='federal_register' AND doc_type='Rule' AND status IN ('current','pending')
             AND COALESCE(effective_date, publication_date) > ?""",
        (as_of,),
    ).fetchall()
    for doc_id, eff, pub in late_rules:
        secs = {r[0] for r in con.execute(
            "SELECT DISTINCT section FROM doc_cfr WHERE doc_id=? AND section IS NOT NULL AND link_source IN ('amdpar','regtext')",
            (doc_id,))}
        gran = "section"
        if not secs:  # only part-level info -> flag the whole part, marked as coarse
            gran = "part"
            for (part,) in con.execute("SELECT DISTINCT part FROM doc_cfr WHERE doc_id=?", (doc_id,)):
                secs.update(sections_by_part.get(part, []))
        con.executemany("INSERT OR IGNORE INTO ecfr_amendments VALUES (?,?,?,?,?)",
                        [(sec, doc_id, gran, eff, pub) for sec in secs])

    con.execute(
        """UPDATE ecfr_sections SET possibly_amended = 1,
             amended_by = (SELECT group_concat(doc_id) FROM ecfr_amendments a WHERE a.section = ecfr_sections.section)
           WHERE section IN (SELECT section FROM ecfr_amendments)"""
    )
    con.execute(
        """UPDATE documents SET status_reason = status_reason || ' Possibly amended by: ' ||
             (SELECT amended_by FROM ecfr_sections e WHERE 'ecfr:' || e.section = documents.doc_id) || '.'
           WHERE source='ecfr' AND doc_id IN (SELECT 'ecfr:' || section FROM ecfr_sections WHERE possibly_amended=1)"""
    )
    con.commit()

    # ---- summary
    print(f"db: {args.db}")
    for row in con.execute("SELECT source, status, count(*) FROM documents GROUP BY 1,2 ORDER BY 1,2"):
        print("  ", row)
    print("  doc_cfr links by source:", dict(n_links))
    print("  public inspection pending:", n_pi)
    print("  eCFR sections possibly amended:",
          con.execute("SELECT count(*) FROM ecfr_sections WHERE possibly_amended=1").fetchone()[0],
          f"(rules effective after {as_of}: {len(late_rules)})")
    con.close()


if __name__ == "__main__":
    main()
