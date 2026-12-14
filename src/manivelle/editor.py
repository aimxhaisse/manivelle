"""The bottom prompt editor: raw terminal bytes -> key events -> text buffer.

KeyParser is an incremental byte parser (pi-editor key subset); Editor is a
multi-line buffer with basic editing. No terminal dependencies here.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class Key:
    name: str
    text: str = ""


# Lookup tables replace the if/elif chains of the original parser.
_CONTROL_KEYS = {
    0x0D: Key("submit"),
    0x03: Key("cancel"),
    0x04: Key("quit"),
    0x01: Key("home"),
    0x05: Key("end"),
    0x17: Key("delete_word"),
    0x7F: Key("backspace"),
    0x08: Key("backspace"),
    0x0A: Key("newline"),
    0x0B: Key("kill_line"),  # emacs ctrl+k
    0x19: Key("yank"),  # emacs ctrl+y
}
_SS3_KEYS = {b"A": "up", b"B": "down", b"C": "right", b"D": "left"}
_CSI_KEYS = {  # letter-final CSI sequences
    (b"A", b""): "up",
    (b"B", b""): "down",
    (b"C", b""): "right",
    (b"D", b""): "left",
    (b"H", b""): "home",
    (b"F", b""): "end",
}
_CSI_TILDE_KEYS = {b"1": "home", b"2": "insert", b"3": "delete", b"4": "end"}
_ALT_KEYS = {0x62: "word_left", 0x66: "word_right", 0x64: "delete_word", 0x7F: "delete_word"}

# ctrl+arrows: the CSI parameter is "<row>;<mod><letter>", e.g. 1;5A for ctrl+up.
# Modifiers >=5 are a ctrl press (1=no mod, 2=shift, 3=alt, 5=ctrl).
_MOD_CTRLED = 5


def _modifier(params: bytes) -> str:
    """Classify the modifier field of a CSI parameter, e.g. b"1;5" -> "ctrl"."""
    if b";" not in params:
        return ""
    try:
        modifier = int(params.split(b";")[1])
    except ValueError:
        return ""
    return "ctrl" if modifier >= _MOD_CTRLED else ""


_PASTE_START = b"\x1b[200~"
_PASTE_END = b"\x1b[201~"


class KeyParser:
    """Incrementally parses terminal bytes into key events."""

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, data: bytes) -> list[Key]:
        self._buf.extend(data)
        keys: list[Key] = []
        while self._buf:
            batch, consumed = self._parse_one()
            keys.extend(batch)
            if consumed == 0 and not batch:
                break  # need more bytes
            del self._buf[:consumed]
        return keys

    def _parse_one(self) -> tuple[list[Key], int]:
        buf = self._buf
        if buf[0] == 0x1B:
            return self._parse_escape()
        if key := _CONTROL_KEYS.get(buf[0]):
            return [key], 1
        return self._parse_text()

    # -- escape sequences ----------------------------------------------------

    def _parse_escape(self) -> tuple[list[Key], int]:
        buf = self._buf
        if len(buf) == 1:
            return [], 0  # lone ESC: wait, could be alt+key
        if buf[1] == 0x5B and len(buf) > 2 and buf[2] == 0x4D:
            # X10 mouse report: ESC [ M <cb> <cx> <cy> — 3 raw bytes after M.
            if len(buf) < 6:
                return [], 0
            return [self._parse_mouse(bytes(buf[3:6]))], 6
        if buf[1] in (0x0D, 0x0A):
            return [Key("newline")], 2  # alt+enter
        if buf[1] == 0x5B:
            return self._parse_csi()
        if buf[1] == 0x4F:  # SS3 (application cursor mode)
            if len(buf) < 3:
                return [], 0
            return [Key(_SS3_KEYS.get(bytes([buf[2]]), "ignore"))], 3
        return [Key(_ALT_KEYS.get(buf[1], "ignore"))], 2

    @staticmethod
    def _parse_mouse(data: bytes) -> Key:
        """Decode the 3 payload bytes of an ESC[M X10 mouse report.

        cb = button | modifier bits (shift=4, alt=8, ctrl=16); cx/cy are
        1-based col/row. Wheel up/down are buttons 64/65. Clicks and drags
        are ignored: the TUI has no mouse interaction beyond scrolling.
        """
        cb = data[0]
        if cb & 0b0010_0000:  # bit 5 is never set on wheel events
            return Key("ignore")
        button = (cb & 0b0100_0000) | (cb & 0b0000_0001)  # strip modifiers
        if button == 64:
            return Key("scroll_up")
        if button == 65:
            return Key("scroll_down")
        return Key("ignore")

    def _parse_csi(self) -> tuple[list[Key], int]:
        buf = self._buf
        i = 2
        while i < len(buf) and 0x20 <= buf[i] <= 0x3F:
            i += 1
        if i == len(buf):
            return [], 0  # incomplete
        final, params = buf[i], bytes(buf[2:i])
        if not 0x40 <= final <= 0x7E:
            return [], i + 1  # malformed: skip
        if params == b"200" and final == 0x7E:
            return self._parse_paste(i)
        if final == 0x4D:
            # SGR mouse report (mode 1006): ESC[<btn;col;rowM or ESC[<btn;col;rowm
            # (lowercase m = release). Wheel: btn 64 up / 65 down.
            if params.startswith(b"<"):
                parts = params[1:].split(b";")
                if len(parts) == 3:
                    try:
                        btn = int(parts[0])
                    except ValueError:
                        return [Key("ignore")], i + 1
                    if btn == 64:
                        return [Key("scroll_up")], i + 1
                    if btn == 65:
                        return [Key("scroll_down")], i + 1
            return [Key("ignore")], i + 1
        if final == 0x7E:
            return [Key(_CSI_TILDE_KEYS.get(params, "ignore"))], i + 1
        letter = bytes([final])
        if (name := _CSI_KEYS.get((letter, b""))) is not None:
            modifier = _modifier(params)
            return [Key(f"ctrl_{name}" if modifier == "ctrl" else name)], i + 1
        return [Key("ignore")], i + 1

    def _parse_paste(self, i: int) -> tuple[list[Key], int]:
        end = bytes(self._buf).find(_PASTE_END, i + 1)
        if end == -1:
            return [], 0  # unterminated paste: wait for more bytes
        text = self._buf[i + 1 : end].decode("utf-8", errors="replace")
        return [Key("paste", text)], end + len(_PASTE_END)

    # -- plain text ------------------------------------------------------------

    def _parse_text(self) -> tuple[list[Key], int]:
        try:
            char = bytes(self._buf[:1]).decode("utf-8")
        except UnicodeDecodeError as exc:
            if exc.reason == "unexpected end of data":
                return [], 0
            return [], 1  # invalid byte: skip
        return ([Key("text", char)], 1) if ord(char) >= 0x20 else ([], 1)


class Editor:
    """Multi-line prompt buffer with basic editing."""

    MAX_LINES = 8

    def __init__(self) -> None:
        self.lines: list[str] = [""]
        self.row = 0
        self.col = 0
        self._yank: list[str] = []  # emacs kill ring, most recent first
        # Lines past MAX_LINES, oldest-first: kept whole, shown collapsed.
        self._overflow: list[str] = []

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    @property
    def visible_rows(self) -> list[str]:
        """Lines to render, with overflow collapsed to a single marker row."""
        marker = [f"[{len(self._overflow)} more lines above… ↑]"] if self._overflow else []
        return [*marker, *self.lines]

    @property
    def has_overflow(self) -> bool:
        return bool(self._overflow)

    def _pull_overflow(self) -> None:
        """Move the most recent overflow line back into view at row 0."""
        # No _cap() here: lines was already within the cap, and re-stashing
        # would immediately push the pulled line back out of view.
        self.lines.insert(0, self._overflow.pop())

    def _push_overflow(self) -> None:
        """Move the top visible line back into overflow (from row 0)."""
        self._overflow.append(self.lines.pop(0))
        self.row = 0
        self.col = 0

    def reset(self) -> None:
        self.lines = [""]
        self.row = self.col = 0
        self._overflow = []

    def _cap(self) -> None:
        """Bound the buffer to MAX_LINES by stashing older lines in _overflow.

        _overflow is oldest-first, so repeated stashes and pulls never lose
        or reorder lines. Nothing is dropped here: the full buffer survives
        for display, editing, and submit.
        """
        excess = len(self.lines) - self.MAX_LINES
        if excess > 0:
            self._overflow = [*self._overflow, *self.lines[:excess]]  # oldest-first
            del self.lines[:excess]
            self.row = max(0, self.row - excess)

    def insert(self, text: str) -> None:
        # Overflow is NOT merged here: inserting at the cursor must not
        # resurrect hidden lines into the middle of the buffer.
        for i, part in enumerate(text.split("\n")):
            if i > 0:
                self.newline()
            line = self.lines[self.row]
            self.lines[self.row] = line[: self.col] + part + line[self.col :]
            self.col += len(part)
        self._cap()

    def newline(self) -> None:
        line = self.lines[self.row]
        self.lines.insert(self.row + 1, line[self.col :])
        self.lines[self.row] = line[: self.col]
        self.row += 1
        self.col = 0
        self._cap()

    def backspace(self) -> None:
        line = self.lines[self.row]
        if self.col > 0:
            self.lines[self.row] = line[: self.col - 1] + line[self.col :]
            self.col -= 1
        elif self.row > 0:
            self.col = len(self.lines[self.row - 1])
            self.lines[self.row - 1] += self.lines[self.row]
            del self.lines[self.row]
            self.row -= 1

    def delete(self) -> None:
        line = self.lines[self.row]
        if self.col < len(line):
            self.lines[self.row] = line[: self.col] + line[self.col + 1 :]
        elif self.row < len(self.lines) - 1:
            self.lines[self.row] = line + self.lines[self.row + 1]
            del self.lines[self.row + 1]

    def delete_word(self) -> None:
        line = self.lines[self.row]
        cut = self._word_start(line, self.col)
        if cut < self.col:
            self.lines[self.row] = line[:cut] + line[self.col :]
            self.col = cut
        else:
            self.backspace()

    @staticmethod
    def _is_word(char: str) -> bool:
        return char.isalnum() or char == "_"

    def _word_start(self, line: str, col: int) -> int:
        cut = col
        while cut > 0 and not self._is_word(line[cut - 1]):
            cut -= 1
        while cut > 0 and self._is_word(line[cut - 1]):
            cut -= 1
        return cut

    def word_left(self) -> None:
        if self.col == 0:
            if self.row > 0:
                self.row -= 1
                self.col = len(self.lines[self.row])
            return
        self.col = self._word_start(self.lines[self.row], self.col - 1)

    def word_right(self) -> None:
        line = self.lines[self.row]
        cut = self.col
        while cut < len(line) and not self._is_word(line[cut]):
            cut += 1
        while cut < len(line) and self._is_word(line[cut]):
            cut += 1
        self.col = cut

    def move(self, drow: int, dcol: int) -> None:
        if dcol:
            self.col = max(0, min(len(self.lines[self.row]), self.col + dcol))
        elif drow:
            self.row = max(0, min(len(self.lines) - 1, self.row + drow))
            self.col = min(self.col, len(self.lines[self.row]))

    def home(self) -> None:
        self.col = 0

    def end(self) -> None:
        self.col = len(self.lines[self.row])

    # -- emacs kill/yank ------------------------------------------------------

    def kill_line(self) -> None:
        """Cut from the cursor to the end of the line onto the kill ring.

        Unlike emacs we only kill within the line: a multi-line prompt keeps
        its line structure rather than collapsing lines on a partial kill.
        """
        line = self.lines[self.row]
        if self.col >= len(line):
            return
        killed = line[self.col :]
        self.lines[self.row] = line[: self.col]
        self._yank.insert(0, killed)

    def yank(self) -> None:
        """Insert the most recently killed text."""
        if self._yank:
            self.insert(self._yank[0])

    # -- ctrl+arrow word movement ---------------------------------------------

    def word_left_hard(self) -> None:
        """Move one word left, treating punctuation as part of the word."""
        col = self.col
        while col > 0 and self._is_word(self.lines[self.row][col - 1]):
            col -= 1
        self.col = col

    def word_right_hard(self) -> None:
        """Move one word right, treating punctuation as part of the word."""
        line = self.lines[self.row]
        col = self.col
        while col < len(line) and self._is_word(line[col]):
            col += 1
        self.col = col

    def move_up_line(self) -> None:
        if self.row == 0 and self._overflow:
            self._pull_overflow()  # pull one overflow line back into view
            return
        self.move(-1, 0)

    def move_down_line(self) -> None:
        if self.row == len(self.lines) - 1 and self._overflow:
            self._push_overflow()  # hand the top line back to overflow
            return
        self.move(1, 0)
