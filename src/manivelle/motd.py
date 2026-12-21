"""The MOTD: the animated `manivelle` logo an empty session opens with.

It is a block of the transcript like any other — mounted in the buffer, so it
scrolls, wraps, and is read like the rest of it — but it is drawn rather than
logged: nothing here belongs to the conversation, so nothing here goes into the
session document or back to the model.

The logo is the name in a compact pixel face (`BLOCKS`, four rows of figlet's
`smblock`), and the animation is a light rolling through it: a band of `TAIL`
columns lit, its leading edge at `step`, so each letter brightens as it arrives
and dims behind it. A frame is a function of its step alone (`wave`), so the
animation needs no state — `Motd` counts steps and draws, and stops counting
when the conversation starts, since a logo still waving under an answer would be
noise rather than a greeting.
"""

from __future__ import annotations

from dataclasses import dataclass

from rich.text import Text
from textual.widgets import Static

NAME = "manivelle"
INTRO = "a minimal, extensible coding agent — a crank handle for your machine"
HINTS = (
    "ask anything, or steer it at the files in this directory",
    "/help for the commands · /tools for what it can do · ctrl+d to quit",
)

HEAD, TRAIL = "#f4f7e6", "#1f7a4d"  # the near-white of a lit head, and the far end of the tail
TAIL = 12  # columns the light's band runs over
FRAME_SECONDS = 0.1  # how often the light steps


def _fade(t: float) -> str:
    """The band's colour at `t` of its length, from the head's near-white to the green."""
    start = tuple(int(HEAD[i : i + 2], 16) for i in (1, 3, 5))
    end = tuple(int(TRAIL[i : i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(start, end, strict=True))


RAMP = tuple(_fade(index / (TAIL - 1)) for index in range(TAIL))  # head → tail, one colour a column

BLOCKS = tuple(  # the name in figlet's `smblock`: four rows of compact pixel art
    row.ljust(24)
    for row in (
        "          ▗      ▜▜",
        "▛▚▀▖▝▀▖▛▀▖▄▌ ▌▞▀▖▐▐ ▞▀▖",
        "▌▐ ▌▞▀▌▌ ▌▐▐▐ ▛▀ ▐▐ ▛▀",
        "▘▝ ▘▝▀▘▘ ▘▀▘▘ ▝▀▘ ▘▘▝▀▘",
    )
)
WIDTH = max(len(row) for row in BLOCKS)  # the columns the light walks
SPAN = WIDTH + TAIL  # one crossing: across the name, and the blank after it before it comes back


@dataclass(frozen=True, slots=True)
class Frame:
    """One drawing of the logo: the rows as they are now, and the style each column
    is lit with (`None` for a column the light has not reached)."""

    step: int
    art: tuple[str, ...]
    styles: tuple[str | None, ...]

    def rich(self) -> Text:
        """This frame as a renderable: the rows, each run of equally lit columns as
        one span, so a frame is a handful of spans rather than one per cell."""
        out = Text(no_wrap=True)
        for row, line in enumerate(self.art):
            if row:
                out.append("\n")
            start = 0
            for column in range(1, len(line) + 1):
                if column == len(line) or self.styles[column] != self.styles[start]:
                    out.append(line[start:column], style=self.styles[start])
                    start = column
        return out


def wave(step: int) -> Frame:
    """The logo at one step: the band's leading edge at `column == step`, the
    `TAIL` columns behind it lit and fading back to the green, the rest of the art
    at rest.

    The band wraps, so the greeting breathes rather than blinks — and the step
    alone decides where it is, so a frame is a pure function of its number and
    nothing is carried between them.
    """
    columns = tuple(
        RAMP[behind] if (behind := (column - step) % SPAN) < TAIL else None for column in range(WIDTH)
    )
    return Frame(step=step % SPAN, art=BLOCKS, styles=columns)


class Motd(Static):
    """The greeting block: the animated logo over what this is and where to start
    from.

    An ordinary block — the same shape as the others, a stop the transcript's
    focus walks to, part of the buffer that scrolls — except that it repaints
    itself on a timer, and stops repainting when the first thing is said
    (`settle`), leaving the logo where it stood.
    """

    can_focus = True  # a block like any other: `tab` into it, `up`/`down` to walk it

    def __init__(self) -> None:
        super().__init__(classes="block motd")
        self._step = 0  # how far the light has walked

    def on_mount(self) -> None:
        self.set_interval(FRAME_SECONDS, self._next_frame)

    def _next_frame(self) -> None:
        self._step += 1
        self.refresh()

    def render(self) -> Text:
        """The block as drawn: the logo at this step, over the lines under it.

        The art is drawn as it stands (`no_wrap`, so the name is never broken
        across rows); the lines under it wrap like any other text.
        """
        out = Text()
        out.append_text(wave(self._step).rich())
        out.append(f"\n\n{INTRO}\n", style="dim")
        out.append("\n".join(HINTS), style="dim")
        return out

    def settle(self) -> None:
        """Stop the animation: the conversation has started, the logo is done.

        It stops where it stood rather than snapping back to the start: the
        greeting was read in whatever shape it had reached, and a logo that jumped
        as you started typing would be worse than one that froze.
        """
        for timer in list(self._timers):  # Textual keeps a widget's timers here
            timer.stop()
        self.refresh()
