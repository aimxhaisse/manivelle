"""The MOTD: the animated `manivelle` logo an empty session opens with.

It is a block of the transcript like any other — mounted in the buffer, so it
scrolls, wraps, and is read like the rest of it — but it is drawn rather than
logged: nothing here belongs to the conversation, so nothing here goes into the
session document or back to the model.

The logo is ASCII art (`ART`, five rows of the name in a slanted face), and the
animation is a comet on it: a lit head walking across the columns and back, its
tail fading out behind it. A frame is a function of its step alone (`wave`), so
the animation needs no state — `Motd` counts steps and draws, and stops counting
when the conversation starts, since a logo still waving under an answer would be
noise rather than a greeting.
"""

from __future__ import annotations

from dataclasses import dataclass

from rich.text import Text
from textual.widgets import Static

NAME = "manivelle"


def _fade(t: float) -> str:
    """The tail's colour at `t` of its length, from the head's white to the green."""
    start = tuple(int(HEAD[i : i + 2], 16) for i in (1, 3, 5))
    end = tuple(int(TRAIL[i : i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(start, end, strict=True))


# The name in a slanted face (figlet's `slant`): the rows the logo is drawn from,
# padded to one width so every column of the block is a column of the comet's walk.
ART = (
    '                          _            ____   ',
    '   ____ ___  ____ _____  (_)   _____  / / /__ ',
    '  / __ `__ \\/ __ `/ __ \\/ / | / / _ \\/ / / _ \\',
    ' / / / / / / /_/ / / / / /| |/ /  __/ / /  __/',
    '/_/ /_/ /_/\\__,_/_/ /_/_/ |___/\\___/_/_/\\___/ ',
)
WIDTH = max(len(row) for row in ART)  # the columns the comet walks
TAIL = 12  # columns the comet's tail runs over
HEAD, TRAIL = "#f4f7e6", "#1f7a4d"  # the head, near white, and the far end of the tail
RAMP = tuple(_fade(index / (TAIL - 1)) for index in range(TAIL))  # head → tail, one colour a column
FRAME_SECONDS = 0.1  # how often the comet steps
STRIDE = 3  # columns it walks per step: a sweep of the logo in about a second and a half
INTRO = "a minimal, extensible coding agent — a pi clone in Python"
HINTS = (
    "ask anything, or steer it at the files in this directory",
    "/help for the commands · /tools for what it can do · ctrl+d to quit",
)


@dataclass(frozen=True, slots=True)
class Frame:
    """One drawing of the logo: the art as it is now, and the style each column
    is lit with ("" for a column the comet has not reached)."""

    step: int
    art: tuple[str, ...]
    styles: tuple[str, ...]

    def rich(self) -> Text:
        """This frame as a renderable: the rows, each column in its own colour.

        Runs of equally lit columns are appended as one span, so a frame is a
        handful of spans rather than one per cell.
        """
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
    """The logo at one step: the comet at `head`, its `TAIL` columns behind it
    lit and fading, the rest of the art at rest.

    The head walks across the logo and back — one sweep is `2 * WIDTH` steps of
    `STRIDE` columns — and the step alone decides where it is, so a frame is a
    pure function of its number and nothing is carried between them.
    """
    sweep = 2 * WIDTH
    phase = (step * STRIDE) % sweep
    head = phase if phase < WIDTH else sweep - phase  # across, and back
    styles = [
        RAMP[behind] if 0 <= behind < TAIL else ""  # the comet, and nothing else
        for behind in (head - column for column in range(WIDTH))
    ]
    return Frame(step=step, art=ART, styles=tuple(styles))


class Motd(Static):
    """The greeting block: the animated logo over what this is and where to
    start from.

    An ordinary block — the same shape as the others, a stop the transcript's
    focus walks to, part of the buffer that scrolls — except that it repaints
    itself on a timer, and stops repainting when the first thing is said
    (`settle`), leaving the logo where it stood.
    """

    can_focus = True  # a block like any other: `tab` into it, `up`/`down` to walk it

    def __init__(self) -> None:
        super().__init__(classes="block motd")
        self._step = 0  # how far the comet has walked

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
        """Stop the animation: the conversation has started, the logo is done."""
        for timer in list(self._timers):  # Textual keeps a widget's timers here
            timer.stop()
