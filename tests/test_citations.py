"""Citation handling: eCFR line citations, ranges in labels, and [8 CFR ...] -> [n] repair."""

from rag.answer import _match_source, _trim_block
from rag.retrieve import Block, annotate_lines, cite_range

D1, D2, D3 = (f"8 CFR 214.2(h)(8)(iii)(D)({i})" for i in (1, 2, 3))


def test_cite_range_same_depth_shortens_end():
    assert cite_range([D1, D2, D3]) == "8 CFR 214.2(h)(8)(iii)(D)(1) to (3)"


def test_cite_range_single_and_empty():
    assert cite_range([D1]) == D1
    assert cite_range([]) is None


def test_cite_range_different_depth_keeps_full_end():
    assert cite_range(["8 CFR 214.2(h)(8)", D1]) == "8 CFR 214.2(h)(8) to 214.2(h)(8)(iii)(D)(1)"


def test_cite_range_across_sections():
    assert cite_range(["8 CFR 214.1(a)", "8 CFR 214.2(b)"]) == "8 CFR 214.1(a) to 8 CFR 214.2(b)"


def test_annotate_lines_prefixes_new_paragraphs_only():
    text, cites = annotate_lines("first\nmore of first\nsecond", [D1, D1, D2])
    assert text.split("\n") == ["§214.2(h)(8)(iii)(D)(1): first", "more of first", "§214.2(h)(8)(iii)(D)(2): second"]
    assert cites == [D1, D2]


def test_annotate_lines_continued_and_mismatch():
    text, _ = annotate_lines("tail", [D2], starts_mid=True)
    assert text == "§214.2(h)(8)(iii)(D)(2) (continued): tail"
    assert annotate_lines("a\nb", [D1])[0] == "a\nb"   # lines != citations -> plain text


KEYS = [(1, "cfr", "214.1"), (2, "cfr", "214.11(a)"), (3, "cfr", "214.2(h)(8)(iii)(D)(2)"),
        (3, "cfr", "214.2(h)(8)(iii)(D)(3)"), (4, "cfr", "214.2(h)"), (5, "fr", "2024-01427")]


def test_match_requires_same_section():
    assert _match_source("8 CFR 214.11(a)(1)", KEYS) == 2      # not 214.1
    assert _match_source("8 CFR 214.1", KEYS) == 1
    assert _match_source("8 CFR 214.2(f)", KEYS) is None


def test_match_prefers_exact_then_deepest_ancestor():
    assert _match_source("§ 214.2(h)(8)(iii)(D)(3)", KEYS) == 3
    assert _match_source("8 CFR 214.2(h)(9)", KEYS) == 4


def test_match_fr_document_number():
    assert _match_source("FR doc 2024-01427", KEYS) == 5


def test_trim_shrinks_label_range():
    text, cites = annotate_lines("\n".join(["aaa " * 50, "bbb " * 50, "ccc " * 50]), [D1, D2, D3])
    label = f"eCFR {cite_range(cites)} · current regulation text"
    b = Block("x", "ecfr:214.2", label, "t", "h", text, None, "current", cites=cites)
    assert _trim_block(b, 300).label == "eCFR 8 CFR 214.2(h)(8)(iii)(D)(1) to (2) · current regulation text"
