"""Fetch the current text of eCFR Title 8 and split it into sections.

Outputs (under data/raw/ecfr/):
  title-8_<date>.xml        full XML as served by the eCFR versioner API
  sections_<date>.jsonl     one record per section (DIV8): citation, heading,
                            part/subpart, text, source/amendment citations
  manifest.json             as-of date, latest amendment date, counts

The as-of date matters downstream: an 8 CFR final rule published after it
means the affected section may already be amended ("possibly amended" flag).

Usage:
  python -m ingest.fetch_ecfr              # latest available date
  python -m ingest.fetch_ecfr --date 2026-10-14
"""

from __future__ import annotations

import argparse
import re
import xml.etree.ElementTree as ET

from .common import RAW_DIR, get_json, make_session, now_iso, write_json, write_jsonl

TITLES_API = "https://www.ecfr.gov/api/versioner/v1/titles.json"
FULL_API = "https://www.ecfr.gov/api/versioner/v1/full/{date}/title-8.xml"
OUT_DIR = RAW_DIR / "ecfr"

# Block-level elements that become their own line in section text.
BLOCKS = {"P", "FP", "HD1", "HD2", "HD3", "NOTE", "EXTRACT", "GPOTABLE", "TABLE", "TR", "FTNT", "EDNOTE", "EFFDNOT", "APPRO"}
DIV_TYPES = {"DIV1": "title", "DIV2": "subtitle", "DIV3": "chapter", "DIV4": "subchapter", "DIV5": "part", "DIV6": "subpart", "DIV7": "subjgrp"}


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


ITALIC_MARK_RE = re.compile(r"^\(?([0-9]{1,3}|[ivxl]{1,6})\)?$")


def italic_markers(p: ET.Element, window: int = 220) -> list[str]:
    """Paragraph-marker tokens written in italics near the start of a paragraph.

    eCFR uses italic markers for paragraph levels 5 and 6, e.g.
    (h)(8)(iii)(A)(3); without this they look like level-2 "(3)". Seen forms:
    "(<I>3</I>)", "<I>(3)</I>", and combined "(D)(<I>1</I>)".
    """
    if p.tag != "P":
        return []
    out, offset, prev = [], len(p.text or ""), p.text or ""
    for c in p:
        if offset > window:
            break
        txt = (c.text or "").strip()
        m = ITALIC_MARK_RE.match(txt)
        if c.tag == "I" and m:
            wrapped = txt.startswith("(") or (prev.rstrip().endswith("(") and (c.tail or "").startswith(")"))
            if wrapped:
                out.append(m.group(1))
        offset += len("".join(c.itertext())) + len(c.tail or "")
        prev = c.tail or ""
    return out


def block_text(el: ET.Element) -> tuple[list[str], dict[str, list[str]]]:
    """Flatten a section into lines, one per paragraph / table row.

    Returns (lines, {line index: italic marker tokens}).
    """
    lines: list[str] = []
    italic: dict[str, list[str]] = {}
    for child in el:
        tag = child.tag
        if tag in ("HEAD", "CITA", "SECAUTH"):
            continue
        if tag == "TABLE" or tag == "GPOTABLE":
            for row in child.iter("TR"):
                cells = [clean("".join(c.itertext())) for c in row if c.tag in ("TD", "TH")]
                if any(cells):
                    lines.append(" | ".join(cells))
            continue
        txt = clean("".join(child.itertext()))
        if txt:
            toks = italic_markers(child)
            if toks:
                italic[str(len(lines))] = toks
            lines.append(txt)
    return lines, italic


def walk(el: ET.Element, ctx: dict, out: list[dict]) -> None:
    for child in el:
        tag = child.tag
        if tag in DIV_TYPES:
            head = child.find("HEAD")
            level = DIV_TYPES[tag]
            new_ctx = {**ctx, level: child.get("N"), f"{level}_heading": clean("".join(head.itertext())) if head is not None else None}
            walk(child, new_ctx, out)
        elif tag == "DIV8" or tag == "DIV9":  # section / appendix
            head = child.find("HEAD")
            heading = clean("".join(head.itertext())) if head is not None else ""
            cita = [clean("".join(c.itertext())) for c in child.findall("CITA")]
            text_lines, italic_lines = block_text(child)
            out.append(
                {
                    "section": child.get("N"),
                    "node_type": child.get("TYPE"),
                    "citation": f"8 CFR {child.get('N')}" if tag == "DIV8" else f"8 CFR Part {ctx.get('part')} {child.get('N')}",
                    "heading": heading,
                    "part": ctx.get("part"),
                    "part_heading": ctx.get("part_heading"),
                    "subpart": ctx.get("subpart"),
                    "subpart_heading": ctx.get("subpart_heading"),
                    "chapter": ctx.get("chapter"),
                    "source_citations": cita,
                    "reserved": "[Reserved]" in heading,
                    "text": "\n".join(text_lines),
                    "italic_markers": italic_lines,  # {line index: [tokens]}
                    "word_count": sum(len(l.split()) for l in text_lines),
                }
            )
        elif tag == "ECFR":  # top-level wrapper around DIV1
            walk(child, ctx, out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", help="as-of date YYYY-MM-DD (default: latest available)")
    args = ap.parse_args()

    session = make_session()
    titles = get_json(session, TITLES_API)
    t8 = next(t for t in titles["titles"] if t["number"] == 8)
    date = args.date or t8["up_to_date_as_of"]
    print(f"eCFR Title 8: up_to_date_as_of={t8['up_to_date_as_of']} latest_amended_on={t8['latest_amended_on']}; fetching {date}")

    xml_path = OUT_DIR / f"title-8_{date}.xml"
    if not xml_path.exists():
        r = session.get(FULL_API.format(date=date), timeout=300)
        r.raise_for_status()
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        xml_path.write_bytes(r.content)
    print(f"xml: {xml_path} ({xml_path.stat().st_size / 1e6:.1f} MB)")

    root = ET.parse(xml_path).getroot()
    sections: list[dict] = []
    # The root may itself be a DIV (e.g. DIV1 for the title); walk a wrapper so it is handled uniformly.
    wrapper = ET.Element("wrap")
    wrapper.append(root)
    walk(wrapper, {}, sections)
    for s in sections:
        s["as_of_date"] = date
        s["latest_amended_on"] = t8["latest_amended_on"]

    n = write_jsonl(OUT_DIR / f"sections_{date}.jsonl", sections)
    words = sum(s["word_count"] for s in sections)
    write_json(
        OUT_DIR / "manifest.json",
        {
            "fetched_at": now_iso(),
            "as_of_date": date,
            "up_to_date_as_of": t8["up_to_date_as_of"],
            "latest_amended_on": t8["latest_amended_on"],
            "sections": n,
            "non_reserved_sections": sum(not s["reserved"] for s in sections),
            "parts": len({s["part"] for s in sections}),
            "total_words": words,
            "xml_file": xml_path.name,
            "sections_file": f"sections_{date}.jsonl",
        },
    )
    print(f"done: {n} sections, {words:,} words")


if __name__ == "__main__":
    main()
