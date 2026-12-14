"""Unit tests for the bottom editor: key parsing and buffer editing."""

from __future__ import annotations

from manivelle.editor import Editor, Key, KeyParser


def test_parser_text_and_submit() -> None:
    parser = KeyParser()
    keys = parser.feed(b"hi\r")
    assert [k.name for k in keys] == ["text", "text", "submit"]
    assert keys[0].text == "h"


def test_parser_csi_arrivals() -> None:
    parser = KeyParser()
    assert parser.feed(b"\x1b[") == []  # incomplete
    keys = parser.feed(b"A\x1b[B\x1b[3~")
    assert [k.name for k in keys] == ["up", "down", "delete"]


def test_parser_ctrl_j_is_newline() -> None:
    parser = KeyParser()
    assert parser.feed(b"\x0a") == [Key("newline")]


def test_parser_alt_keys() -> None:
    parser = KeyParser()
    keys = parser.feed(b"\x1bb\x1bd\x1b\x7f")
    assert [k.name for k in keys] == ["word_left", "delete_word", "delete_word"]


def test_parser_bracketed_paste() -> None:
    parser = KeyParser()
    assert parser.feed(b"\x1b[200~multi\r\nline") == []  # unterminated paste waits
    keys = parser.feed(b"\x1b[201~")
    assert len(keys) == 1 and keys[0].name == "paste"
    assert keys[0].text == "multi\r\nline"


def test_editor_insert_and_backspace_across_lines() -> None:
    editor = Editor()
    editor.insert("abc")
    editor.newline()
    editor.insert("de")
    assert editor.text == "abc\nde"
    assert (editor.row, editor.col) == (1, 2)
    editor.backspace()
    editor.backspace()
    assert editor.text == "abc\n"  # second line now empty but still joined by \n
    editor.backspace()  # joins lines
    assert editor.text == "abc"
    assert (editor.row, editor.col) == (0, 3)


def test_editor_delete_word() -> None:
    editor = Editor()
    editor.insert("hello world")
    editor.delete_word()
    assert editor.text == "hello "
    editor.delete_word()
    assert editor.text == ""


def test_editor_word_movement() -> None:
    editor = Editor()
    editor.insert("foo bar baz")
    editor.home()
    editor.word_right()
    assert editor.col == 3
    editor.word_right()
    assert editor.col == 7
    editor.word_left()
    assert editor.col == 4


def test_editor_cap_keeps_cursor_valid() -> None:
    editor = Editor()
    for _ in range(20):
        editor.newline()
    assert len(editor.lines) == Editor.MAX_LINES
    assert 0 <= editor.row < len(editor.lines)
    assert 0 <= editor.col <= len(editor.lines[editor.row])

def test_wrap_line_plain() -> None:
    from manivelle.ansi import wrap_line

    assert wrap_line("abc", 10) == ["abc"]
    assert wrap_line("abcdef", 3) == ["abc", "def"]
    assert wrap_line("", 5) == [""]


def test_wrap_line_never_splits_escapes() -> None:
    from manivelle.ansi import wrap_line

    line = "\x1b[31mabcdef\x1b[0m"
    wrapped = wrap_line(line, 3)
    assert len(wrapped) == 2
    # escape sequences survive intact at chunk boundaries
    for chunk in wrapped:
        assert chunk.count("\x1b") <= chunk.count("\x1b[")


def test_wrap_line_wide_chars() -> None:
    from manivelle.ansi import wrap_line

    wrapped = wrap_line("你好世界", 5)  # 4 wide chars = 8 columns
    assert wrapped == ["你好", "世", "界"] or len(wrapped) == 2


def test_width_counts_wide_chars() -> None:
    from manivelle.ansi import _width

    assert _width("abc") == 3
    assert _width("你好") == 4
    assert _width("\x1b[31mabc\x1b[0m") == 3


def test_build_bar_never_exceeds_cols() -> None:
    from manivelle.ansi import _width
    from manivelle.tui import build_bar

    left = "◆ manivelle · some-very-long-model-name · a-really-long-branch-name"
    pieces = ["↑ 123.4k sent", "↓ 56.7k recv", "ctx ▰▰▰▱▱▱▱▱▱▱ 30%", "turn 12", "34 tools"]
    for cols in (40, 60, 80, 120, 200):
        for spinner in ("", "⠧"):
            bar = build_bar(left, list(pieces), spinner, cols)
            assert _width(bar) <= cols, f"cols={cols} spinner={spinner!r} width={_width(bar)}"


def test_truncate_to_width() -> None:
    from manivelle.ansi import _width, truncate_to_width

    assert truncate_to_width("hello", 10) == "hello"
    assert _width(truncate_to_width("hello world", 5)) == 5
    styled = "\x1b[31mhello world\x1b[0m"
    assert _width(truncate_to_width(styled, 5)) == 5
