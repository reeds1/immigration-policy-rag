"""Citations link to the passage, not only the document (rag/answer.py passage_url)."""

from types import SimpleNamespace as Block

from rag.answer import passage_url, text_fragment

ECFR = "https://www.ecfr.gov/current/title-8/section-214.2"
FR = "https://www.federalregister.gov/documents/2016/03/11/2016-04828/x"


def test_ecfr_links_to_first_paragraph_anchor():
    b = Block(url=ECFR, cites=["8 CFR 214.2", "8 CFR 214.2(f)(9)(i)", "8 CFR 214.2(f)(9)(ii)"], text="")
    assert passage_url(b) == ECFR + "#p-214.2%28f%29%289%29%28i%29"


def test_ecfr_section_without_paragraph_keeps_plain_url():
    assert passage_url(Block(url=ECFR, cites=["8 CFR 214.2"], text="")) == ECFR


def test_federal_register_uses_text_fragment_of_plain_words():
    text = "DHS (the Department) received comments. Numerous commenters submitted views regarding the proposition"
    assert passage_url(Block(url=FR, cites=[], text=text)) == (
        FR + "#:~:text=Numerous%20commenters%20submitted%20views%20regarding%20the%20proposition")


def test_header_metadata_line_is_skipped():
    text = "Rule · Published 2016-03-11 · Effective 2016-05-10\nThe final rule allows such students to extend the period"
    assert text_fragment(text).startswith("The%20final%20rule")


def test_no_url_no_link():
    assert passage_url(Block(url=None, cites=[], text="anything")) is None
