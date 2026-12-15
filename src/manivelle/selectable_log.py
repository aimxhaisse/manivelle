"""The transcript log: a scrollable view of finished lines you can select.

Textual's `RichLog` is a write-only rendering target: its strips carry no
offsets, so the compositor cannot tell what text sits under the pointer and a
drag inside it selects nothing. `Log` keeps the same call shape (`write`,
`clear`, `max_lines`, wheel scrolling) but stores each line as a
`rich.text.Text`, which buys us the two things the transcript needs:

  - the selection is *highlighted* (Textual's standard `screen--selection`
    style) and *extractable*, so `ctrl+c` copies what you dragged over;
  - every strip is offset-tagged, which is what lets a drag land on real
    (line, column) pairs instead of empty space.

Tail-following is `auto_scroll`, the same flag Textual's own `Log` uses: a new
line scrolls the view to the bottom, and a reader who scrolls up is left alone
until they come back down. (Scroll *anchoring* does not do this here: it only
re-claims the bottom after the reader returns, and this view hides its
scrollbar, so there is no drag that would ever re-anchor it.)

Lines wrap at the view width like the old `RichLog` did: the widget keeps the
logical lines (the source of truth for copying) plus a flat list of display
rows (what actually renders), and maps selection coordinates between the two.
Copying stitches wrapped rows of one logical line back together, so a selection
across a wrap point never picks up a spurious newline.

Styling is the caller's business: the pipeline (`tui.Repl`) hands over lines
that are already styled, and this widget only adds the selection on top.

Contents: `Log`, whose methods fall into writing (`write`, `clear`), wrapping
(`_split`, `_wrap_rows`, `_rebuild_rows`, and the resize/size bookkeeping),
selection (`get_selection`, `selection_updated`), and rendering
(`render_line`, the offset-tagged strip cache).
"""

from __future__ import annotations

from rich.cells import cell_len
from rich.text import Text

from textual.cache import LRUCache
from textual.geometry import Size
from textual.scroll_view import ScrollView
from textual.selection import Selection
from textual.strip import Strip


class Log(ScrollView, can_focus=True):
    """A scrollable transcript of finished lines, with text selection."""

    ALLOW_SELECT = True

    # The transcript paints its own surface, like `RichLog` and Textual's
    # native `Log` do: without it the text cells fall through to the terminal's
    # default background while the padding paints the theme's, and the rows
    # come out two-toned on any terminal whose background isn't the theme's.
    DEFAULT_CSS = """
    Log {
        background: $surface;
        color: $foreground;
    }
    """

    def __init__(
        self,
        *,
        max_lines: int | None = None,
        wrap: bool = True,
        auto_scroll: bool = True,
        name: str | None = None,
        id: str | None = None,
        classes: str | None = None,
        disabled: bool = False,
    ) -> None:
        """Create a `Log`.

        Args:
            max_lines: Maximum number of lines kept (`None`: unbounded).
            wrap: Wrap lines wider than the view (off: one row per line).
            auto_scroll: Follow the tail with new lines (`False`: stay put).
            name: The name of the log.
            id: The ID of the log in the DOM.
            classes: Any CSS classes.
            disabled: Whether the log is disabled.
        """
        super().__init__(name=name, id=id, classes=classes, disabled=disabled)
        self.max_lines = max_lines
        self.wrap = wrap
        self.auto_scroll = auto_scroll
        """Follow the tail: new lines scroll to the bottom (see `write`)."""
        self._parked = False
        """Has the reader scrolled up? (see `watch_scroll_y`)"""
        self.lines: list[Text] = []
        """The logical lines currently in the log, in order (copy source)."""
        self._rows: list[Text] = []
        """The display rows: `lines` wrapped at the current width."""
        self._owner: list[int] = []
        """For each display row, the index of the logical line it belongs to."""
        self._wrap_width = 0
        """The width `_rows` was wrapped at (a resize rebuilds them)."""
        self._line_cache: LRUCache[tuple[int, int, int], Strip] = LRUCache(1024)
        self._width = 0
        """The widest logical line: the virtual width when `wrap` is off."""

    def write(self, content: Text | str, scroll_end: bool | None = None) -> "Log":
        """Append one line (or a multi-line renderable) to the log.

        Args:
            content: A `rich.text.Text` (ANSI already parsed) or a string.
            scroll_end: Follow the tail with this write (`None`: follow unless
                the reader has scrolled up, as Textual's own `Log` does).
        """
        first = len(self.lines)
        for line in _as_lines(content):
            self.lines.append(line)
        if self.max_lines is not None and len(self.lines) > self.max_lines:
            del self.lines[: len(self.lines) - self.max_lines]
            self._rebuild_rows()  # every row index shifted; simplest is fresh
        else:
            self._wrap_rows(first)  # only the new lines need wrapping
        self._update_size()
        follow = self.auto_scroll if scroll_end is None else scroll_end
        if follow and self._following:
            # The tail, as Textual's Log does. Deferred until after the refresh:
            # `max_scroll_y` (what the scroll clamps to) is only known once the
            # new content has been laid out, so an immediate scroll would be
            # clamped to the *old* height and land a frame behind.
            self.scroll_end(animate=False)
        return self

    def on_mount(self) -> None:
        """Start at the tail, where a transcript is read from."""
        super().on_mount()
        self.scroll_end(animate=False)

    @property
    def _following(self) -> bool:
        """Whether new lines should move the view: never while the reader is parked above."""
        return self.auto_scroll and not self._parked

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        """Track whether the reader is at the tail (where a transcript is read from).

        Scrolling up parks the view — new lines must not yank the reader back —
        and reaching the bottom again resumes following. Deliberately simple:
        no scroll anchoring, which would only re-claim the bottom after the
        reader returns (and this view hides the scrollbar that would trigger it).
        """
        if new_value >= self.max_scroll_y:
            self._parked = False  # back at the bottom: follow again
        elif new_value < old_value:
            self._parked = True  # the reader scrolled up: leave them be

    def clear(self) -> "Log":
        """Empty the log (and drop any selection inside it)."""
        self.lines.clear()
        self._rows.clear()
        self._owner.clear()
        self._line_cache.clear()
        self._width = 0
        self.virtual_size = Size(0, 0)
        if self.is_attached:
            self.screen.clear_selection()
        self.refresh()
        return self

    def _view_width(self) -> int:
        """The width rows wrap at: the content region, once laid out."""
        if not self.is_mounted:
            return 0
        return max(self.scrollable_content_region.width, 1)

    def _split(self, line: Text, width: int) -> list[Text]:
        """One logical line as display rows: wrapped, or as-is when unwrapped."""
        if not self.wrap or not width:
            return [line]
        return list(line.wrap(self.app.console, width, justify=None)) or [Text("", end="")]

    def _wrap_rows(self, start: int) -> None:
        """Wrap logical lines `start` onward and append their rows."""
        width = self._view_width()
        for i in range(start, len(self.lines)):
            for row in self._split(self.lines[i], width):
                self._rows.append(row)
                self._owner.append(i)
        self._wrap_width = width

    def _rebuild_rows(self) -> None:
        """Re-wrap every logical line from scratch (after prune or resize)."""
        self._rows.clear()
        self._owner.clear()
        self._line_cache.clear()
        self._wrap_rows(0)

    def on_resize(self, event: object) -> None:
        """A resize re-wraps the transcript at the new width."""
        if self._view_width() != self._wrap_width:
            self._rebuild_rows()
        self._update_size()
        self.refresh()

    def _update_size(self) -> None:
        """Refresh the virtual size and repaint the rows that changed."""
        if not self.wrap:
            self._width = max(
                (cell_len(line.plain) for line in self.lines), default=0
            )
            self.virtual_size = Size(self._width, len(self._rows))
        else:
            self.virtual_size = Size(self._view_width() or self.size.width, len(self._rows))
        self.refresh()

    def get_selection(self, selection: Selection) -> tuple[str, str] | None:
        """The text under `selection` (what copying picks up).

        Selection coordinates are display rows; wrapped rows of the same
        logical line are stitched back together, so copying never invents a
        newline at a wrap point.
        """
        if not self._rows:
            return None
        start, end = selection
        first = start.y if start is not None else 0
        last = end.y if end is not None else len(self._rows) - 1
        x0 = start.x if start is not None else 0
        x1 = end.x if end is not None else len(self._rows[last])
        first, last = min(first, last), max(first, last)
        out: list[str] = []
        for row in range(first, last + 1):
            plain = self._rows[row].plain
            piece = plain[x0:] if row == first else plain[:x1] if row == last else plain
            out.append(piece)
            if row < last and self._owner[row] != self._owner[row + 1]:
                out.append("\n")  # a real line break only between logical lines
        return "".join(out), "\n"

    def selection_updated(self, selection: Selection | None) -> None:
        """The selection moved: repaint so the highlight follows it.

        Selection styling is baked into the cached strips, so the cache has
        to go — the next render re-bakes it with the new span.
        """
        self._line_cache.clear()
        self.refresh()

    def render_line(self, y: int) -> Strip:
        """Render one visible line, offset-tagged so selection finds text."""
        scroll_x, scroll_y = self.scroll_offset
        return self._render_line(scroll_y + y, scroll_x, self.scrollable_content_region.width)

    def _render_line(self, y: int, scroll_x: int, width: int) -> Strip:
        if y >= len(self._rows):
            return Strip.blank(width, self.rich_style)
        key = (y, scroll_x, width)
        if key in self._line_cache:
            return self._line_cache[key]
        row = self._rows[y]
        selection = self.text_selection
        if selection is not None and (span := selection.get_span(y)) is not None:
            row = row.copy()
            start, end = span
            if end == -1:
                end = len(row)
            row.stylize(self.screen.get_component_rich_style("screen--selection"), start, end)
        strip = Strip(row.render(self.app.console), cell_len(row.plain))
        # Base style under the line's own: every cell (text included) paints
        # the widget surface, so nothing falls through to the terminal default.
        strip = strip.apply_style(self.rich_style)
        strip = strip.crop_extend(scroll_x, scroll_x + width, self.rich_style)
        strip = strip.apply_offsets(scroll_x, y)  # absolute content coordinates
        self._line_cache[key] = strip
        return strip

    def refresh_lines(self, y_start: int, line_count: int = 1) -> None:
        """Forget the cached strips of `line_count` rows and repaint them."""
        stale = [
            key for key in self._line_cache.keys()
            if y_start <= key[0] < y_start + line_count
        ]
        for key in stale:
            self._line_cache.discard(key)
        super().refresh_lines(y_start, line_count=line_count)


def _as_lines(content: Text | str) -> list[Text]:
    """One write becomes one or more `Text` lines (a string may carry newlines)."""
    if isinstance(content, Text):
        return list(content.split("\n")) or [Text("", end="")]
    return [Text(row) for row in content.split("\n")] or [Text("", end="")]
