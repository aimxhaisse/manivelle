"""Markdown renderer and incremental streaming.

Checks the rendered output of every supported block and inline form, the
code highlighter, and the core streaming guarantee: feeding text a
character at a time emits the same lines as feeding it whole.
"""

from __future__ import annotations

from manivelle.ansi import ANSI_RE, _width
from manivelle.markdown import Markdown, highlight_code, render_inline

DOC = """\
# Heading one

Some **bold** and `code` and *italic* text.

- first item
- second with `code`
  - nested item

1. one
2. two

> a quote
> spans lines

```python
def hello(name: str) -> str:
    return f"hi {name}"
```

| Name | Value |
|------|-------|
| a    | 1     |
| b    | 22    |

Done.
"""


def render(text: str) -> list[str]:
    md = Markdown()
    out = md.feed(text)
    return [*out, *md.flush()]


def feed_char_by_char(text: str) -> list[str]:
    md = Markdown()
    out: list[str] = []
    for ch in text:
        out.extend(md.feed(ch))
    return [*out, *md.flush()]


def test_streaming_matches_whole_feed() -> None:
    # The core guarantee: feeding char by char emits the same lines as
    # feeding the whole document at once (plus flush).
    assert feed_char_by_char(DOC) == render(DOC)


def test_heading_bold_inline_code() -> None:
    lines = render("# Title\n\nsee **this** and `that`\n")
    assert any("Title" in line and line.startswith("\033[") for line in lines)
    assert any("**this**" not in line and "`that`" not in line for line in lines)


def test_fenced_code_highlighted() -> None:
    md = Markdown()
    lines = [*md.feed("```python\nx = 1\n```\n"), *md.flush()]
    plain = [ANSI_RE.sub("", line) for line in lines]
    assert "x = 1" in plain
    assert any("\033[" in line for line in lines)  # syntax highlighting applied


def test_fenced_state_does_not_leak_after_flush() -> None:
    # An unclosed fence must not poison the next message (the old bug).
    md = Markdown()
    md.feed("```\nunclosed\n")
    md.flush()
    assert md.feed("just prose\n") == ["just prose"]


def test_lists_quotes_hr() -> None:
    lines = render("- item one\n- [x] done task\n\n> quoted\n\n---\n")
    joined = "\n".join(lines)
    assert "•" in joined
    assert "☑" in joined
    assert "▎" in joined
    assert "─" * 40 in joined


def test_table_alignment() -> None:
    lines = render("| a | bcd |\n|---|---|\n| xyz | 1 |\n")
    assert any("\033[1m" in line for line in lines)  # header row is bold
    rows = [_width(ANSI_RE.sub("", line)) for line in lines if "│" in line]
    assert len(set(rows)) == 1  # every row shares one display width


def test_links_render_label_and_url() -> None:
    out = render_inline("see [docs](https://example.com)")
    assert "docs" in out and "https://example.com" in out


def test_inline_code_wins_over_emphasis() -> None:
    out = render_inline("`a*b*c`")
    assert "`" not in out  # backticks consumed, asterisks untouched
    assert "a*b*c" in out


def test_highlight_code_keywords() -> None:
    out = highlight_code("def f(): return 42")
    assert "def" in out and "\033[" in out  # styled, text intact


def test_stream_returns_partial_line() -> None:
    md = Markdown()
    done, live = md.stream("hello wo")
    assert done == [] and live == "hello wo"
    done, live = md.stream("rld\nnext")
    assert done == ["hello world"] and live == "next"
    # The partial is raw until its newline; flush renders it styled.
    assert [*done, *md.flush()] == ["hello world", "next"]


def test_stream_keeps_block_state_intact() -> None:
    """Char-by-char streaming must not promote raw fragments: a heading's
    `#` is not styled until the whole line arrives (block state sees lines)."""
    md = Markdown()
    done, live = md.stream("# Ti")
    assert done == [] and live == "# Ti"  # not yet a heading
    done, live = md.stream("tle\n")
    assert done == ["\033[1m\033[1;38;5;141mTitle\033[0m"]  # styled heading
    assert live == ""
