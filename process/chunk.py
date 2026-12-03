"""Split the corpus into retrieval chunks -> data/processed/chunks.jsonl

Strategy: follow document structure, never cut mid-paragraph unless a single
paragraph is itself too long. Target ~300 words, hard max ~420.

Federal Register, XML available (~2000 on)
  header    one per document: metadata line + ACTION + SUMMARY + DATES/EFFDATE.
            (SUMMARY overflow goes to extra `summary` chunks so header stays whole.)
  preamble  SUPLINF split at HD1/HD2/HD3 headings, then packed by paragraph
            with a one-paragraph overlap.
  analysis  same as preamble but under regulatory-analysis headings
            (E.O. 12866, RFA, PRA, ...). Indexed, marked low priority.
  regtext   one chunk group per amendatory instruction (AMDPAR + the SECTION
            text it introduces), tagged with the 8 CFR sections it touches.
  dropped   FURINF, ADD, SIG, LSTSUB, FTNT, GPH, PRTPAGE, BILCOD, FRDOC.

Federal Register, plain text only (1994-1999)
  split at "SUMMARY:", "DATES:", "SUPPLEMENTARY INFORMATION:", "List of
  Subjects" / "PART nnn--" markers into header / preamble / regtext, then
  packed by paragraph.

eCFR sections
  <= 420 words: whole section is one chunk. Longer sections are packed by
  paragraph and start a new chunk at each top-level paragraph ((a), (b), ...);
  each chunk records the citation of its first paragraph, e.g. 8 CFR 214.2(f)(5)(i).

Public Inspection documents not yet published: header + text windows.

Every chunk carries the payload used for filtering, copied from structure.db
(status, doc_type, dates, RINs, CFR parts). `embed_text` (what gets embedded)
deliberately excludes status, so a status change only needs a payload update,
never re-embedding.

Usage:
  python -m process.chunk
  python -m process.chunk --limit 50      # quick test on first 50 FR docs
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from ingest.common import PROJECT_ROOT, RAW_DIR, read_jsonl, write_jsonl

FR_DIR = RAW_DIR / "federal_register"
ECFR_DIR = RAW_DIR / "ecfr"
PI_DIR = RAW_DIR / "public_inspection"
DB_PATH = PROJECT_ROOT / "data" / "structure.db"
OUT_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"

TARGET_WORDS = 300
MAX_WORDS = 420
MIN_WORDS = 25  # pack(): a tail smaller than this is merged into the previous chunk
SMALL_MERGE_WORDS = 40  # Builder: pieces smaller than this merge into the next same-kind piece

SKIP_TAGS = {"FURINF", "ADD", "SIG", "LSTSUB", "FTNT", "GPH", "PRTPAGE", "BILCOD", "FRDOC",
             "STARS", "AGY", "DEPDOC", "EDITOR", "CONTENTS"}
PARA_TAGS = {"P", "FP", "EXTRACT", "NOTE", "EXAMPLE", "SECHD", "PSPACE"}
TABLE_TAGS = {"GPOTABLE", "TABLE"}

ANALYSIS_RE = re.compile(
    r"Regulatory (Flexibility|Planning|Impact|Analys|Requirements)|Executive Orders? 1[234]\d{3}|"
    r"Paperwork Reduction|Unfunded Mandates|Congressional Review|Small Business Regulatory|"
    r"National Environmental Policy|Federalism|Civil Justice|Tribal|Family Assessment|Energy Supply|"
    r"Statutory and Regulatory|Regulatory Review|Cost[- ]Benefit|Economic Analysis|Baseline|Signing Authority",
    re.I,
)
TOC_RE = re.compile(r"\s*(Table of Contents|Outline of (the )?(Rule|Preamble))\b", re.I)
# Documents kept in the index but marked low relevance (down-weighted at query time).
LOW_RELEVANCE_TITLE_RE = re.compile(
    r"Information Collection|Submission for OMB Review|Comment Request|Solicitation for Grant|"
    r"Regulatory Agenda|Sunshine Act|Airport Designation|Seaplane|No title available|"
    r"^Employment and Training Administration$",
    re.I,
)
SECTION_RE = re.compile(r"\b(\d{1,4}[a-z]?\.\d{1,4}[a-z]?)\b")
SECTION_MARK_RE = re.compile(r"(?:§§?|Sec\.|Secs\.|[Ss]ection)\s*((?:\d{1,4}[a-z]?\.\d{1,4}[a-z]?(?:\s*(?:,|and|through|-)\s*)?)+)")


# ============================================================ text helpers

def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def el_text(el: ET.Element) -> str:
    """Text of an element, excluding footnotes / page markers inside it."""
    parts = []

    def rec(e):
        if e.tag in ("FTNT", "PRTPAGE", "GPH"):
            if e.tail:
                parts.append(e.tail)
            return
        if e.text:
            parts.append(e.text)
        for c in e:
            rec(c)
        if e is not el and e.tail:
            parts.append(e.tail)

    rec(el)
    return norm("".join(parts))


def table_text(el: ET.Element) -> list[str]:
    rows = []
    for row in el.iter():
        if row.tag in ("ROW", "TR"):
            cells = [el_text(c) for c in row if c.tag in ("ENT", "TD", "TH")]
            if any(cells):
                rows.append(" | ".join(cells))
        elif row.tag in ("BOXHD", "THEAD"):
            heads = [el_text(c) for c in row.iter() if c.tag in ("CHED", "TH")]
            if any(heads):
                rows.append(" | ".join(heads))
    ttitle = el.find("TTITLE")
    if ttitle is not None and el_text(ttitle):
        rows.insert(0, el_text(ttitle))
    return rows


def wc(s: str) -> int:
    return len(s.split())


def split_long(para: str, max_words: int = MAX_WORDS) -> list[str]:
    """Split one oversized paragraph at sentence boundaries."""
    if wc(para) <= max_words:
        return [para]
    sents = re.split(r"(?<=[.;:])\s+(?=[A-Z(\"§])", para)
    out, cur = [], []
    for s in sents:
        if cur and wc(" ".join(cur + [s])) > TARGET_WORDS:
            out.append(" ".join(cur))
            cur = []
        if wc(s) > max_words:  # pathological: no sentence breaks
            words = s.split()
            for i in range(0, len(words), TARGET_WORDS):
                out.append(" ".join(words[i:i + TARGET_WORDS]))
            continue
        cur.append(s)
    if cur:
        out.append(" ".join(cur))
    return out


def pack(paras: list[str], overlap: bool = True) -> list[str]:
    """Greedy pack paragraphs into ~TARGET_WORDS chunks, 1-paragraph overlap."""
    flat: list[str] = []
    for p in paras:
        flat.extend(split_long(p))
    chunks, cur = [], []
    for p in flat:
        if cur and wc("\n".join(cur + [p])) > TARGET_WORDS:
            chunks.append("\n".join(cur))
            last = cur[-1]
            cur = [last] if overlap and wc(last) < 80 and wc(last) + wc(p) <= MAX_WORDS else []
        cur.append(p)
    if cur:
        # merge a tiny tail into the previous chunk if it fits
        if chunks and wc("\n".join(cur)) < MIN_WORDS and wc(chunks[-1]) + wc("\n".join(cur)) <= MAX_WORDS:
            chunks[-1] += "\n" + "\n".join(cur)
        else:
            chunks.append("\n".join(cur))
    return chunks


def sections_in(text: str, title8_parts: set[str]) -> list[str]:
    out = []
    for m in SECTION_MARK_RE.finditer(text):
        for sec in SECTION_RE.findall(m.group(1)):
            if sec.split(".")[0] in title8_parts and sec not in out:
                out.append(sec)
    return out


# ============================================================ chunk record

class Builder:
    """Accumulates chunks for one document, numbering them deterministically."""

    def __init__(self, doc_id: str, base: dict):
        self.doc_id = doc_id
        self.base = base
        self.counts: Counter = Counter()
        self.raw: list[dict] = []
        self.chunks: list[dict] = []

    def add(self, kind: str, text: str, heading_path: list[str] | None = None,
            cfr_sections: list[str] | None = None, **extra) -> None:
        text = text.strip()
        if not text or not re.search(r"[A-Za-z0-9]", text):  # empty or separator lines (-----, ____)
            return
        self.raw.append({"kind": kind, "text": text,
                         "hp": [h for h in (heading_path or []) if h],
                         "cfr": list(cfr_sections or []), "extra": extra})

    def finalize(self) -> list[dict]:
        """Merge tiny pieces into their next same-kind neighbour, then number."""
        merged: list[dict] = []
        carry = None
        for r in self.raw:
            if carry is not None:
                if carry["kind"] == r["kind"] and wc(carry["text"]) + wc(r["text"]) <= MAX_WORDS:
                    r = {**r, "text": carry["text"] + "\n" + r["text"],
                         "cfr": list(dict.fromkeys(carry["cfr"] + r["cfr"]))}
                else:
                    merged.append(carry)
                carry = None
            if wc(r["text"]) < SMALL_MERGE_WORDS and r["kind"] not in ("header", "ecfr"):
                carry = r
                continue
            merged.append(r)
        if carry is not None:
            if merged and merged[-1]["kind"] == carry["kind"] and wc(merged[-1]["text"]) + wc(carry["text"]) <= MAX_WORDS:
                merged[-1]["text"] += "\n" + carry["text"]
                merged[-1]["cfr"] = list(dict.fromkeys(merged[-1]["cfr"] + carry["cfr"]))
            else:
                merged.append(carry)

        b = self.base
        ctx = f"{b['title']} | {b['doc_type']} | {b.get('publication_date') or ''}"
        for r in merged:
            kind = r["kind"]
            i = self.counts[kind]
            self.counts[kind] += 1
            hp = r["hp"]
            self.chunks.append({
                "chunk_id": f"{self.doc_id}#{kind}#{i}",
                "doc_id": self.doc_id,
                "chunk_kind": kind,
                "heading_path": hp,
                "cfr_sections": r["cfr"],
                "text": r["text"],
                "embed_text": ctx + ("\n" + " › ".join(hp) if hp else "") + "\n\n" + r["text"],
                "n_words": wc(r["text"]),
                **b,
                **r["extra"],
            })
        return self.chunks


# ============================================================ Federal Register (XML)

def heading_level(hd: ET.Element) -> int | None:
    src = hd.get("SOURCE") or ""
    m = re.match(r"HD(\d)", src)
    return int(m.group(1)) if m else None


def fr_header_meta(d: dict) -> str:
    bits = [f"Federal Register {d.get('citation') or ''}".strip(), d.get("type") or "", d.get("action") or ""]
    if d.get("publication_date"):
        bits.append(f"Published {d['publication_date']}")
    if d.get("effective_on"):
        bits.append(f"Effective {d['effective_on']}")
    if d.get("comments_close_on"):
        bits.append(f"Comments close {d['comments_close_on']}")
    if d.get("regulation_id_numbers"):
        bits.append("RIN " + ", ".join(d["regulation_id_numbers"]))
    ag = ", ".join(a["name"] for a in d.get("agencies") or [] if a.get("name"))
    if ag:
        bits.append(ag)
    return " · ".join(b for b in bits if b)


def chunk_fr_xml(d: dict, path: Path, bld: Builder, parts8: set[str]) -> None:
    root = ET.parse(path).getroot()
    meta = fr_header_meta(d)

    # ---------- header: SUBJECT/ACTION/CFR + SUM + DATES
    pre = root.find("PREAMB")
    summary, dates, cfr_line, extra_body = [], [], "", []
    if pre is not None:
        section = None
        for c in pre:
            if c.tag == "CFR":
                cfr_line = el_text(c)
            elif c.tag in ("SUM", "DATES", "EFFDATE", "ACT"):
                ps = [el_text(p) for p in c if p.tag in PARA_TAGS and el_text(p)]
                (summary if c.tag in ("SUM", "ACT") else dates).extend(ps)
            elif c.tag == "HD":
                section = el_text(c)
            elif c.tag in PARA_TAGS and c.tag != "PSPACE":
                extra_body.append(el_text(c))  # notices/presdocs without SUPLINF put body here
            elif c.tag in TABLE_TAGS:
                extra_body.extend(table_text(c))
            elif c.tag == "REGTEXT":
                chunk_regtext_block(c, bld, parts8, [])
    header_lines = [meta]
    if cfr_line:
        header_lines.append(cfr_line)
    dates_txt = "DATES: " + " ".join(dates) if dates else ""
    head = "\n".join(header_lines)
    sum_txt = " ".join(summary)
    if wc(head) + wc(sum_txt) + wc(dates_txt) <= MAX_WORDS:
        bld.add("header", "\n".join(x for x in [head, "SUMMARY: " + sum_txt if sum_txt else "", dates_txt] if x))
    else:
        # keep metadata + DATES together; summary overflows into its own chunks
        bld.add("header", "\n".join(x for x in [head, dates_txt] if x))
        for t in pack(summary):
            bld.add("summary", t, ["SUMMARY"])
    if extra_body:
        for t in pack(extra_body):
            bld.add("preamble", t, [])

    # ---------- body: SUPLINF, plus presidential-document bodies
    bodies = [c for c in root if c.tag in ("SUPLINF", "EXECORD", "PROCLA", "PRMEMO", "PRNOTICE", "DETERM", "PRORDER")]
    for body in bodies:
        walk_body(body, bld, parts8)


def walk_body(body: ET.Element, bld: Builder, parts8: set[str]) -> None:
    stack: list[str] = []   # heading path, index = level-1
    buf: list[str] = []
    in_amend = False        # amendatory text placed directly under SUPLINF
    amend: dict = {"instr": [], "paras": [], "secs": []}

    def flush():
        nonlocal buf
        if buf and not any(TOC_RE.match(h) for h in stack):  # drop "Table of Contents" sections
            kind = "analysis" if any(ANALYSIS_RE.search(h) for h in stack) else "preamble"
            for t in pack(buf):
                bld.add(kind, t, list(stack))
        buf = []

    def flush_amend():
        if amend["instr"] or amend["paras"]:
            emit_regtext(bld, amend["instr"], amend["paras"], amend["secs"], parts8, list(stack))
        amend.update(instr=[], paras=[], secs=[])

    for c in body:
        tag = c.tag
        if tag in SKIP_TAGS:
            continue
        if tag == "HD":
            if (c.get("SOURCE") or "") == "HED":  # "SUPPLEMENTARY INFORMATION:" etc.
                continue
            lvl = heading_level(c)
            if lvl is None:
                buf.append(el_text(c))
                continue
            flush(); flush_amend(); in_amend = False
            stack = stack[: lvl - 1] + [el_text(c)]
        elif tag == "REGTEXT":
            flush(); flush_amend()
            chunk_regtext_block(c, bld, parts8, list(stack))
        elif tag in ("AMDPAR", "SECTION", "PART", "AUTH", "SUBPART", "APPENDIX"):
            flush()
            in_amend = True
            if tag == "AMDPAR":
                if amend["paras"]:
                    flush_amend()
                amend["instr"].append(el_text(c))
            else:
                amend["paras"].extend(section_paras(c))
                amend["secs"].extend(SECTION_RE.findall(" ".join(el_text(s) for s in c.iter("SECTNO"))))
        elif tag in TABLE_TAGS:
            (amend["paras"] if in_amend else buf).extend(table_text(c))
        elif tag in PARA_TAGS:
            t = el_text(c)
            if t:
                (amend["paras"] if in_amend else buf).append(t)
        else:
            t = el_text(c)
            if t:
                (amend["paras"] if in_amend else buf).append(t)
    flush(); flush_amend()


def section_paras(el: ET.Element) -> list[str]:
    """Paragraphs of a SECTION / PART / AUTH element in reading order."""
    out = []
    for c in el:
        if c.tag in SKIP_TAGS:
            continue
        if c.tag in TABLE_TAGS:
            out.extend(table_text(c))
        elif c.tag in ("SECTNO", "SUBJECT"):
            continue  # folded into the section heading below
        elif c.tag in ("SECTION", "SUBPART", "PART"):
            out.extend(section_paras(c))
        else:
            t = el_text(c)
            if t:
                out.append(t)
    sectno = el.find("SECTNO")
    if sectno is not None:
        subj = el.find("SUBJECT")
        out.insert(0, norm(el_text(sectno) + " " + (el_text(subj) if subj is not None else "")))
    elif el.tag == "PART" and el.find("HD") is not None:
        pass  # PART heading already included as a paragraph via HD child
    return out


def chunk_regtext_block(rt: ET.Element, bld: Builder, parts8: set[str], stack: list[str]) -> None:
    """Group a REGTEXT element into (AMDPAR instructions + section text) units."""
    title = rt.get("TITLE")
    instr, paras, secs = [], [], []
    for c in rt:
        if c.tag in SKIP_TAGS:
            continue
        if c.tag == "AMDPAR":
            if paras:
                emit_regtext(bld, instr, paras, secs, parts8, stack, title)
                instr, paras, secs = [], [], []
            instr.append(el_text(c))
        elif c.tag in ("SECTION", "SUBPART", "PART", "APPENDIX"):
            paras.extend(section_paras(c))
            secs.extend(SECTION_RE.findall(" ".join(el_text(s) for s in c.iter("SECTNO"))))
        elif c.tag in TABLE_TAGS:
            paras.extend(table_text(c))
        else:
            t = el_text(c)
            if t:
                paras.append(t)
    emit_regtext(bld, instr, paras, secs, parts8, stack, title)


def emit_regtext(bld: Builder, instr: list[str], paras: list[str], secs: list[str],
                 parts8: set[str], stack: list[str], title: str | None = "8") -> None:
    if not instr and not paras:
        return
    instr_txt = " ".join(instr)
    found = list(dict.fromkeys(sections_in(instr_txt, parts8) + [s for s in secs if s.split(".")[0] in parts8]))
    other_title = title not in (None, "8")
    # Amendatory text follows "List of Subjects", so the preamble heading stack
    # (often the last regulatory-analysis heading) does not describe it.
    hp = [f"Amendments to {title} CFR" if other_title else "Amendments to 8 CFR"]
    extra = dict(cfr_title=int(title) if title and title.isdigit() else None,
                 relevance="low" if other_title else bld.base["relevance"])
    cfr = [] if other_title else found
    # The instruction is repeated at the top of every piece so each chunk says
    # what is being changed. Long instruction lists get their own chunk and
    # only a short lead ("5. Section 214.2 is amended by:") is repeated.
    prefix = instr_txt
    if wc(instr_txt) > 80:
        for t in pack([instr_txt], overlap=False):
            bld.add("regtext", t, hp, cfr, **extra)
        lead = re.split(r"(?<=:)\s", instr_txt, maxsplit=1)[0]
        prefix = lead if wc(lead) <= 40 else " ".join(instr_txt.split()[:30]) + " …"
        if not paras:
            return
    pieces = pack(paras, overlap=False) if paras else [""]
    for p in pieces:
        text = (prefix + "\n" + p).strip() if prefix else p
        bld.add("regtext", text, hp, cfr, **extra)


# ============================================================ Federal Register (plain text)

PAGE_RE = re.compile(r"^\s*\[\[Page \d+\]\]\s*$", re.M)
TEXT_MARKERS = re.compile(
    r"^(SUMMARY|DATES?|EFFECTIVE DATES?|COMMENT DATE|ADDRESSES|FOR FURTHER INFORMATION CONTACT|"
    r"SUPPLEMENTARY INFORMATION|AGENCY|ACTION):",
    re.M | re.I,
)
TEXT_HEADING_RE = re.compile(r"^(?:[IVX]+\.|[A-Z]\.|\d+\.)\s+[A-Z][^.]{2,90}$")


def text_paras(block: str) -> list[str]:
    """GPO text: paragraphs start with 4-space indent or follow a blank line."""
    block = PAGE_RE.sub("", block)
    raw = re.split(r"\n\s*\n|\n(?=    \S)", block)
    return [norm(p) for p in raw if norm(p)]


def chunk_fr_text(d: dict, path: Path, bld: Builder, parts8: set[str]) -> None:
    text = path.read_text(encoding="utf-8", errors="ignore")
    text = PAGE_RE.sub("", text)
    marks = [(m.group(1).upper(), m.start(), m.end()) for m in TEXT_MARKERS.finditer(text)]
    fields: dict[str, str] = {}
    for i, (name, _s, e) in enumerate(marks):
        name = name.upper()
        end = marks[i + 1][1] if i + 1 < len(marks) else len(text)
        if name not in fields:
            fields[name] = text[e:end]
    supp = fields.get("SUPPLEMENTARY INFORMATION", "")
    if not supp and marks:
        supp = text[marks[-1][2]:]
    elif not marks:
        supp = text

    # split SUPPLEMENTARY INFORMATION into discussion vs amendatory text
    m = re.search(r"^\s*List of Subjects", supp, re.M) or re.search(r"^PART \d+[a-z]?--", supp, re.M)
    discussion, regtext = (supp[: m.start()], supp[m.start():]) if m else (supp, "")

    summary = norm(fields.get("SUMMARY", ""))
    dates = norm(fields.get("DATES") or fields.get("EFFECTIVE DATE") or fields.get("EFFECTIVE DATES") or fields.get("DATE") or "")
    if wc(dates) > 150:  # marker detection failed and DATES swallowed the body
        dates = " ".join(dates.split()[:150]) + " …"
    head = fr_header_meta(d)
    if wc(head) + wc(summary) + wc(dates) <= MAX_WORDS:
        bld.add("header", "\n".join(x for x in [head, "SUMMARY: " + summary if summary else "", "DATES: " + dates if dates else ""] if x))
    else:
        bld.add("header", "\n".join(x for x in [head, "DATES: " + dates if dates else ""] if x))
        for t in pack([summary]):
            bld.add("summary", t, ["SUMMARY"])

    # discussion: start a new group at lines that look like headings
    stack: list[str] = []
    buf: list[str] = []

    def flush():
        nonlocal buf
        if buf:
            kind = "analysis" if any(ANALYSIS_RE.search(h) for h in stack) else "preamble"
            for t in pack(buf):
                bld.add(kind, t, list(stack))
        buf = []

    for p in text_paras(discussion):
        if TEXT_HEADING_RE.match(p) or (wc(p) <= 12 and not p.endswith(".") and p[:1].isupper()):
            flush()
            stack = [p]
        else:
            buf.append(p)
    flush()

    # regtext: split at "PART nnn--" and numbered amendatory instructions
    if regtext:
        units: list[list[str]] = [[]]
        for p in text_paras(regtext):
            if p.startswith("List of Subjects") or re.match(r"^PART \d+[a-z]?--", p) or re.match(r"^\d+\.\s+(Section|Sec\.|Part|The authority|In )", p):
                if units[-1]:
                    units.append([])
            units[-1].append(p)
        for u in units:
            if not u:
                continue
            instr = u[0]
            secs = sections_in(" ".join(u), parts8)
            for t in pack(u[1:] or [""], overlap=False):
                bld.add("regtext", (instr + "\n" + t).strip(), ["Amendments to 8 CFR"], secs, cfr_title=8)


# ============================================================ eCFR

ROMAN = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii", "xiii", "xiv", "xv",
         "xvi", "xvii", "xviii", "xix", "xx", "xxi", "xxii", "xxiii", "xxiv", "xxv", "xxvi", "xxvii",
         "xxviii", "xxix", "xxx", "xxxi", "xxxii", "xxxiii", "xxxiv", "xxxv", "xxxvi", "xxxvii", "xxxviii",
         "xxxix", "xl"]
LEAD_MARKS_RE = re.compile(r"^((?:\([0-9a-zA-Z]{1,7}\))+)")
DASH_MARK_RE = re.compile(r"^[^()]{0,160}?—\s*\(([0-9a-zA-Z]{1,7})\)")


def para_markers(p: str) -> list[str]:
    m = LEAD_MARKS_RE.match(p)
    if not m:
        return []
    toks = re.findall(r"\(([0-9a-zA-Z]{1,7})\)", m.group(1))
    rest = p[m.end():]
    d = DASH_MARK_RE.match(rest)  # "(a) General—(1) Nonimmigrant classes."
    if d:
        toks.append(d.group(1))
    return toks


def classify(tok: str, stack: list[str | None]) -> int:
    """Paragraph level: 1 (a), 2 (1), 3 (i), 4 (A)."""
    if tok.isdigit():
        return 2
    if tok.isupper():
        return 4
    if tok in ROMAN:
        if len(tok) > 1:  # (ii), (iv), (xii) ... are always roman
            return 3
        # single letter i / v / x: roman if it is the expected next roman numeral
        cur_roman = stack[2] if len(stack) > 2 else None
        expected = ROMAN[ROMAN.index(cur_roman) + 1] if cur_roman in ROMAN and ROMAN.index(cur_roman) + 1 < len(ROMAN) else "i"
        cur_letter = stack[0] if stack else None
        if tok == expected and len(stack) >= 2 and stack[1] is not None:
            return 3
        if cur_letter and len(cur_letter) == 1 and ord(tok) == ord(cur_letter) + 1:
            return 1
        return 3
    return 1


def ecfr_chunks(sec: dict, bld: Builder) -> None:
    lines = sec["text"].split("\n") if sec["text"] else []
    italic = {int(k): set(v) for k, v in (sec.get("italic_markers") or {}).items()}
    section = sec["section"]
    base_hp = [sec["heading"]]
    stack: list[str | None] = []
    labels: dict[int, str] = {}
    groups: list[dict] = []  # each: {cite, label, paras}
    for li, p in enumerate(lines):
        toks = para_markers(p)
        new_top = False
        for ti, t in enumerate(toks):
            nxt = toks[ti + 1] if ti + 1 < len(toks) else None
            if t in italic.get(li, ()):  # italic markers: level 5 = (1), level 6 = (i)
                lvl = 5 if t.isdigit() else 6
            elif t in ("i", "v", "x") and nxt and nxt.isdigit() and nxt not in italic.get(li, ()):
                # "(i) Heading—(1) ...": a level-2 child means (i) is a letter paragraph
                lvl = 1
            else:
                lvl = classify(t, stack)
            stack = (stack + [None] * 6)[: lvl - 1] + [t]
            if lvl == 1:
                new_top = True
                labels[1] = norm(re.split(r"—|\.\s", p[len(f"({t})"):], maxsplit=1)[0])[:90]
        cite = f"8 CFR {section}" + "".join(f"({t})" for t in stack if t)
        if new_top or not groups:
            groups.append({"cite": cite, "label": (f"({stack[0]}) " + labels.get(1, "")) if stack and stack[0] else "", "paras": []})
        groups[-1]["paras"].append((cite, p))

    # `cfr_citation` = where the chunk starts; `cfr_citations` = every paragraph
    # it contains, so "274a.12(c)(9)" finds the chunk holding (c)(9) even when
    # that chunk starts at (c)(8).
    if sec["word_count"] <= MAX_WORDS:
        cites = list(dict.fromkeys([f"8 CFR {section}"] + [c for g in groups for c, _ in g["paras"]]))
        # line_cites[i] = full citation of line i of the chunk text (display only: not part of
        # embed_text, so adding it does not invalidate the vectors)
        line_cites = [c for g in groups for c, _ in g["paras"]] if lines else []
        bld.add("ecfr", "\n".join(lines) or sec["heading"], base_hp, [section],
                cfr_citation=f"8 CFR {section}", cfr_citations=cites, line_cites=line_cites)
        return

    for g in groups:
        cur, cites, line_cites = [], [], []
        flat = []
        for cite, p in g["paras"]:
            for j, piece in enumerate(split_long(p)):
                flat.append((cite, piece, j > 0))
        mid = False  # chunk starts inside a paragraph that split_long cut
        for cite, p, cont in flat:
            if cur and wc("\n".join(cur + [p])) > TARGET_WORDS:
                bld.add("ecfr", "\n".join(cur), base_hp + [g["label"]], [section],
                        cfr_citation=cites[0], cfr_citations=cites, line_cites=line_cites, starts_mid_para=mid)
                cur, cites, line_cites = [], [], []
            if not cur:
                mid = cont
            if cite not in cites:
                cites.append(cite)
            cur.append(p)
            line_cites.append(cite)
        if cur:
            bld.add("ecfr", "\n".join(cur), base_hp + [g["label"]], [section],
                    cfr_citation=cites[0], cfr_citations=cites, line_cites=line_cites, starts_mid_para=mid)


# ============================================================ main

def load_structure(db: Path):
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    docs = {r["doc_id"]: dict(r) for r in con.execute("SELECT * FROM documents")}
    rins, parts = defaultdict(list), defaultdict(set)
    for r in con.execute("SELECT doc_id, rin FROM doc_rin"):
        rins[r["doc_id"]].append(r["rin"])
    for r in con.execute("SELECT doc_id, part FROM doc_cfr WHERE part IS NOT NULL"):
        parts[r["doc_id"]].add(r["part"])
    amended = {r["section"]: r["amended_by"] for r in con.execute("SELECT section, amended_by FROM ecfr_sections WHERE possibly_amended=1")}
    con.close()
    return docs, rins, parts, amended


def base_payload(doc_id: str, s: dict, rins, parts, title: str, relevance: str) -> dict:
    return {
        "source": s["source"],
        "doc_type": s["doc_type"],
        "title": title,
        "status": s["status"],
        "publication_date": s["publication_date"],
        "effective_date": s["effective_date"],
        "rins": rins.get(doc_id, []),
        "cfr_parts": sorted(parts.get(doc_id, [])),
        "url": s["url"],
        "relevance": relevance,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, help="only the first N FR documents (testing)")
    ap.add_argument("--out", default=str(OUT_PATH))
    args = ap.parse_args()

    structure, rins, parts, amended = load_structure(DB_PATH)
    ecfr_manifest = json.loads((ECFR_DIR / "manifest.json").read_text())
    sections = read_jsonl(ECFR_DIR / ecfr_manifest["sections_file"])
    parts8 = {s["part"] for s in sections if s.get("part")}

    all_chunks: list[dict] = []
    stats = Counter()

    # ---- Federal Register
    fr_docs = read_jsonl(FR_DIR / "documents.jsonl")
    if args.limit:
        fr_docs = fr_docs[: args.limit]
    for d in fr_docs:
        num = d["document_number"]
        s = structure[num]
        relevance = "low" if LOW_RELEVANCE_TITLE_RE.search(d.get("title") or "") else "normal"
        bld = Builder(num, base_payload(num, s, rins, parts, d.get("title") or "", relevance))
        xml_path, txt_path = FR_DIR / "xml" / f"{num}.xml", FR_DIR / "text" / f"{num}.txt"
        try:
            if xml_path.exists():
                chunk_fr_xml(d, xml_path, bld, parts8)
                stats["fr_xml_docs"] += 1
            elif txt_path.exists():
                chunk_fr_text(d, txt_path, bld, parts8)
                stats["fr_text_docs"] += 1
            else:
                bld.add("header", fr_header_meta(d) + ("\nSUMMARY: " + d["abstract"] if d.get("abstract") else ""))
                stats["fr_metadata_only"] += 1
        except ET.ParseError as e:
            print(f"  XML parse error {num}: {e}; falling back to text")
            bld = Builder(num, bld.base)
            chunk_fr_text(d, txt_path, bld, parts8)
        all_chunks.extend(bld.finalize())

    # ---- Public inspection (not yet published)
    for p in read_jsonl(PI_DIR / "documents.jsonl"):
        doc_id = f"pi:{p['document_number']}"
        if doc_id not in structure:
            continue
        s = structure[doc_id]
        bld = Builder(doc_id, base_payload(doc_id, s, rins, parts, p.get("title") or "", "normal"))
        bld.add("header", f"Public Inspection (not yet officially published) · {p.get('type')} · filed {p.get('filed_at')} · "
                          f"scheduled publication {p.get('publication_date')}\n{p.get('title')}")
        tp = PI_DIR / "text" / f"{p['document_number']}.txt"
        if tp.exists():
            for t in pack(text_paras(tp.read_text(encoding="utf-8", errors="ignore"))):
                bld.add("preamble", t)
        all_chunks.extend(bld.finalize())
        stats["pi_docs"] += 1

    # ---- eCFR
    if not args.limit:
        for sec in sections:
            if sec["reserved"] and not sec["text"].strip():  # "§ 100.2 [Reserved]" placeholders
                stats["ecfr_reserved_skipped"] += 1
                continue
            doc_id = f"ecfr:{sec['section']}"
            s = structure[doc_id]
            payload = base_payload(doc_id, s, rins, parts, sec["heading"], "low" if sec["reserved"] else "normal")
            payload["cfr_parts"] = [sec["part"]]
            payload["ecfr_as_of"] = sec["as_of_date"]
            payload["possibly_amended_by"] = amended.get(sec["section"], "").split(",") if sec["section"] in amended else []
            bld = Builder(doc_id, payload)
            ecfr_chunks(sec, bld)
            all_chunks.extend(bld.finalize())
            stats["ecfr_sections"] += 1

    n = write_jsonl(Path(args.out), all_chunks)
    kinds = Counter(c["chunk_kind"] for c in all_chunks)
    words = [c["n_words"] for c in all_chunks]
    over = sum(w > MAX_WORDS + 60 for w in words)
    print(f"wrote {n} chunks -> {args.out}")
    print("  docs:", dict(stats))
    print("  by kind:", dict(kinds))
    print("  by source:", dict(Counter(c["source"] for c in all_chunks)))
    print("  by status:", dict(Counter(c["status"] for c in all_chunks)))
    print("  low relevance:", sum(c["relevance"] == "low" for c in all_chunks))
    if words:
        ws = sorted(words)
        print(f"  words/chunk: median {ws[len(ws)//2]}, p95 {ws[int(len(ws)*.95)]}, max {ws[-1]}, >{MAX_WORDS+60}: {over}")


if __name__ == "__main__":
    main()
