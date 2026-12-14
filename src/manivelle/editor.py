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
        if buf[1] in (0x0D, 0x0A):
            return [Key("newline")], 2  # alt+enter
        if buf[1] == 0x5B:
            return self._parse_csi()
        if buf[1] == 0x4F:  # SS3 (application cursor mode)
            if len(buf) < 3:
                return [], 0
            return [Key(_SS3_KEYS.get(bytes([buf[2]]), "ignore"))], 3
        return [Key(_ALT_KEYS.get(buf[1], "ignore"))], 2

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
        if final == 0x7E:
            return [Key(_CSI_TILDE_KEYS.get(params, "ignore"))], i + 1
        if (name := _CSI_KEYS.get((bytes([final]), b""))) is not None:
            return [Key(name)], i + 1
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

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    def reset(self) -> None:
        self.lines = [""]
        self.row = self.col = 0

    def _cap(self) -> None:
        if len(self.lines) > self.MAX_LINES:
            excess = len(self.lines) - self.MAX_LINES
            del self.lines[:excess]
            self.row = max(0, self.row - excess)

    def insert(self, text: str) -> None:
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