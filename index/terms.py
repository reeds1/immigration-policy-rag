"""Canonical legal / immigration terms for keyword search.

FTS5's unicode61 tokenizer splits "H-1B" into "h" + "1b" and "§ 214.2(h)(19)"
into "214", "2", "h", "19", so exact identifiers - the things BM25 should be
best at - get lost. This module extracts them as single canonical tokens that
are indexed in a separate `terms` column and added to queries the same way:

  H-1B, H1B, h-1b           -> visa_h1b
  Form I-765, I765          -> visa_i765   (form numbers share the pattern)
  § 214.2(h)(19), 8 CFR 214.2(h)  -> sec_214_2, sec_214_2_h, sec_214_2_h_19
  part 214 / 8 CFR Part 214 -> part_214
  RIN 1615-AD20             -> rin_1615_ad20

The same function is used at index time and at query time, so both sides
always agree.
"""

from __future__ import annotations

import re

# Visa classes and form numbers: H-1B, H1B, F-1, J-1, L-1A, O-1, E-3, H-2A, I-765, I-129, N-400 ...
VISA_RE = re.compile(r"(?<![\w.-])([A-Za-z])-?(\d{1,3}[A-Za-z]?\d?)(?![\w-])")
# Section references with optional paragraph path. Requires a § / Sec. / section / CFR cue,
# or a bare "214.2(h)" with a paragraph, to avoid matching ordinary decimals.
SECTION_CUE_RE = re.compile(
    r"(?:§§?|\bSecs?\.|\bsections?|\bCFR)\s*(\d{1,4}[a-z]?)\.(\d{1,4}[a-z]?)((?:\s?\([0-9a-zA-Z]{1,7}\))*)",
    re.I,
)
SECTION_BARE_RE = re.compile(r"(?<![\w.])(\d{2,4}[a-z]?)\.(\d{1,4}[a-z]?)((?:\([0-9a-zA-Z]{1,7}\))+)")
PART_RE = re.compile(r"\b(?:8\s*CFR\s*)?parts?\s+(\d{1,4}[a-z]?)\b", re.I)
CFR_PART_RE = re.compile(r"\b8\s*CFR\s+(\d{1,4}[a-z]?)\b(?!\.)", re.I)
RIN_RE = re.compile(r"\b(\d{4})-([A-Z]{2}\d{2})\b")

# Only letters that are real visa / form prefixes; avoids "A-1" style list items
# being a problem is acceptable (A-1 is itself a visa class).
VISA_PREFIXES = set("ABCDEFGHIJKLMNOPQRSTUVI")
MAX_PARA_DEPTH = 3  # sec_214_2_h_19_i is too specific to help recall


def _section_tokens(part: str, sec: str, paras: str) -> list[str]:
    base = f"sec_{part.lower()}_{sec.lower()}"
    out = [base, f"part_{part.lower()}"]
    path = re.findall(r"\(([0-9a-zA-Z]{1,7})\)", paras or "")
    cur = base
    for p in path[:MAX_PARA_DEPTH]:
        cur = f"{cur}_{p.lower()}"
        out.append(cur)
    return out


def extract_terms(text: str) -> list[str]:
    """Canonical tokens found in free text (deduplicated, order kept)."""
    if not text:
        return []
    out: list[str] = []
    for m in VISA_RE.finditer(text):
        letter, rest = m.group(1), m.group(2)
        # require the hyphen form or an uppercase letter, so "a1" in prose is ignored
        if letter.upper() not in VISA_PREFIXES:
            continue
        if "-" not in m.group(0) and not letter.isupper():
            continue
        out.append(f"visa_{letter.lower()}{rest.lower()}")
    for rx in (SECTION_CUE_RE, SECTION_BARE_RE):
        for m in rx.finditer(text):
            out.extend(_section_tokens(m.group(1), m.group(2), m.group(3)))
    for rx in (PART_RE, CFR_PART_RE):
        for m in rx.finditer(text):
            out.append(f"part_{m.group(1).lower()}")
    for m in RIN_RE.finditer(text):
        out.append(f"rin_{m.group(1)}_{m.group(2).lower()}")
    return list(dict.fromkeys(out))


def payload_terms(chunk: dict) -> list[str]:
    """Canonical tokens from structured chunk metadata (not just its text).

    Besides the plain tokens, emits identity tokens prefixed "at_" meaning
    "this chunk IS (or amends) that provision", as opposed to merely citing it:
      eCFR chunk containing 214.2(f)(5)(i) -> at_sec_214_2, at_sec_214_2_f, at_sec_214_2_f_5 ...
      FR regtext amending § 214.2         -> at_sec_214_2
    """
    out: list[str] = []
    ident: list[str] = []
    for sec in chunk.get("cfr_sections") or []:
        part, _, s = sec.partition(".")
        toks = _section_tokens(part, s, "")
        out.extend(toks)
        ident.extend(t for t in toks if t.startswith("sec_"))
    for cite in chunk.get("cfr_citations") or ([chunk["cfr_citation"]] if chunk.get("cfr_citation") else []):
        m = re.search(r"(\d{1,4}[a-z]?)\.(\d{1,4}[a-z]?)((?:\([0-9a-zA-Z]{1,7}\))*)", cite)
        if m:
            toks = _section_tokens(m.group(1), m.group(2), m.group(3))
            out.extend(toks)
            ident.extend(t for t in toks if t.startswith("sec_"))
    out.extend(f"at_{t}" for t in ident)
    for p in chunk.get("cfr_parts") or []:
        out.append(f"part_{str(p).lower()}")
    for r in chunk.get("rins") or []:
        a, _, b = r.partition("-")
        out.append(f"rin_{a}_{b.lower()}")
    return list(dict.fromkeys(out))


if __name__ == "__main__":
    for s in ["Is it true H-1B petitions now carry a new fee?", "H1B cap and Form I-765",
              "8 CFR 214.2(f)(5)(vi) grace period", "§ 274a.12(c)(9)", "RIN 1615-AD20", "8 CFR Part 214",
              "The rate is 3.5 percent", "a1 b2 in prose"]:
        print(f"{s!r:55} -> {extract_terms(s)}")
