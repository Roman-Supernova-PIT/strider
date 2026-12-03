"""How ``strider classify`` looks: a line naming STRIDER and the model, a live line while it runs, and each result as
a framed report. In a UTF-8 terminal without NO_COLOR it uses colour and a few symbols; written to a file, a pipe or a
log, it is plain ASCII text, each report exactly as `strider.Classification.report` gives it."""

import logging
import os
import shutil
import sys
import threading
import time
import warnings

from .io import INDENT, LABEL, WIDTH, _render
from .model import _duration

STAR, DOUBLE, SINGLE, TICK, CROSS, ARROW = "✦", "═", "─", "✓", "✗", "→"
BOLD, DIM = "1", "2"
# 256-colour codes that read on light and dark backgrounds: the rules and the star, the levels and the notes
RULE, HIGH, MEDIUM, LOW, NOTE = "38;5;137", "38;5;71", "38;5;178", "38;5;166", "38;5;172"
LEVEL = {"high": HIGH, "medium": MEDIUM, "low": LOW}
GAP = "   "  # between items on a plain line
DEVICES = {"cpu": "CPU", "cuda": "NVIDIA GPU", "mps": "Mac GPU"}


def interactive():
    """Whether ``strider`` is talking to a person: both output streams are a terminal."""
    return all(stream.isatty() for stream in (sys.stdout, sys.stderr)) and os.environ.get("TERM") != "dumb"


class Style:
    """How to write to one stream: ``fancy``, with colour and symbols, only in a terminal that takes UTF-8, with
    NO_COLOR unset and TERM not dumb; otherwise plain ASCII text."""

    def __init__(self, stream):
        encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "").replace("_", "")
        self.fancy = (
            stream.isatty() and "NO_COLOR" not in os.environ and os.environ.get("TERM") != "dumb" and encoding == "utf8"
        )

    def __call__(self, text, *codes):
        return f"\033[{';'.join(codes)}m{text}\033[0m" if self.fancy and codes else text

    def glyph(self, symbol, plain=""):
        """``symbol`` in a fancy stream, else its plain form."""
        return symbol if self.fancy else plain

    @property
    def separator(self):
        return " · " if self.fancy else GAP


def banner(style, model, device="cpu"):
    """The line above a run: STRIDER's version, the model and where it runs."""
    from . import __version__

    name, _, version = model.rpartition("-")
    model = f"{name} {version}" if name and version[:1].isdigit() else model
    parts = [f"STRIDER {__version__}", model, DEVICES[device]]
    if not style.fancy:
        return GAP.join(parts)
    return style(STAR, RULE) + " " + style(parts[0], BOLD) + style(" · " + " · ".join(parts[1:]), DIM)


def report(result, name, style, figure=None, full=False):
    """A result's summary, or with ``full`` its report, the file of its figure if given, and its build-up if it has
    one. Plain, it is the result's own text; fancy, it is framed by double rules under a star and the name, the class
    confidence green, ochre or rust for high, medium or low, and the warnings and notes amber."""
    name = str(name)
    if not style.fancy:
        text = result.report(name) if full else "\n".join([result.summary(name), *result._build_up_lines()])
        return text if figure is None else f"{text}\n{' ' * INDENT}{'Figure':<{LABEL}}{figure}"
    paint = _painter(style)
    title = name if len(name) <= WIDTH - 8 else name[: WIDTH - 9] + "…"
    lines = [style(STAR, RULE) + " " + style(title, BOLD) + " " + style(DOUBLE * (WIDTH - 3 - len(title)), RULE)]
    lines += _render(result._summary_rows(), plain=False, paint=paint)
    if full:
        lines += ["", *result._detail_lines(plain=False, paint=paint)]
    lines += result._build_up_lines(plain=False, paint=paint)
    lines.append(style(DOUBLE * WIDTH, RULE))
    if figure is not None:
        lines.append(" " * INDENT + style(f"{'FIGURE':<{LABEL}}", DIM) + str(figure))
    return "\n".join(lines)


def _painter(style):
    """How a fancy report colours each part of a row (`strider.io._render`)."""

    def paint(text, part, tone):
        if part == "head":  # the details' heading, on a single rule
            text = text if len(text) <= WIDTH - 4 else text[: WIDTH - 5] + "…"
            fill = WIDTH - len(text) - 4
            return (
                style(SINGLE * 2, RULE)
                + " "
                + style(text, BOLD)
                + (" " + style(SINGLE * fill, RULE) if fill > 0 else "")
            )
        if part == "label":
            return style(text, DIM)
        if part == "value":
            return (
                style(text, LEVEL[tone], BOLD)
                if tone in LEVEL
                else style(text, NOTE)
                if tone in ("note", "warning")
                else style(text, DIM)
                if tone == "quiet"
                else style(text, BOLD)
            )
        if part == "context":
            return style(text, NOTE) if tone == "warning" else style(text, DIM)
        return text

    return paint


def finished(style, done, failed, seconds, output=None, held=None, memory_mb=None, device=None):
    """The line that ends a run: how many this session classified and failed, how long it took, where to, how
    many the file ``held`` in all when that is more (a resumed run), the most memory a process used and the device."""
    noun = "" if output is not None else " transient" if done == 1 else " transients"
    counts = f"{done}{noun} classified" + (f", {failed} failed," if failed else "")
    line = (style(TICK, HIGH, BOLD) + " " if style.fancy else "") + f"{counts} in {_duration(seconds)}"
    if output is not None:
        arrow = style.glyph(ARROW, "->")
        line += f" {arrow} {output}" + (f" ({held} in the file)" if held is not None and held > done + failed else "")
    facts = [] if memory_mb is None else [f"at most {memory(memory_mb)} of memory"]
    facts += [] if device is None else [DEVICES[device]]
    if facts:
        line += style("".join(style.separator + fact for fact in facts), DIM)
    return line


def memory(mb):
    """Memory in MB as text: 850 MB, or 4.6 GB from 1 GB."""
    return f"{mb:.0f} MB" if round(mb) < 1000 else f"{mb / 1000:.1f} GB"


def duration(seconds):
    """A time as text: 0.42 s, 4.2 s, 42 s or 4 min 12 s (`strider.model._duration` from 10 s)."""
    return f"{seconds:.2g} s" if seconds < 1 else f"{seconds:.1f} s" if seconds < 10 else _duration(seconds)


class LiveLine(logging.Handler):
    """A run's progress as one line on stderr that updates in place, from the ``strider`` log's records. Warnings,
    and with ``verbose`` each transient's line, print above it."""

    def __init__(self, verbose=False, name=None, workers=1, total=None):
        super().__init__(logging.DEBUG)
        self.verbose, self.name, self.workers, self.total = verbose, name, workers, total
        self.done = self.failed = 0
        self.memory = None  # the most memory a process has used, in MB
        self.style = Style(sys.stderr)
        self.started = self.last = time.monotonic()  # the start, and when the last transient finished
        self.drawing = threading.Lock()
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        log = logging.getLogger("strider")
        self.saved = log.level, log.propagate, warnings.showwarning
        log.setLevel(logging.DEBUG)
        log.propagate = False  # the line replaces the log's progress lines
        log.addHandler(self)
        warnings.showwarning = self._warning
        self.thread.start()
        return self

    def __exit__(self, *exception):
        self.stopped.set()
        self.thread.join()
        with self.drawing:
            self._clear()
        log = logging.getLogger("strider")
        log.removeHandler(self)
        log.level, log.propagate, warnings.showwarning = self.saved

    def emit(self, record):
        if getattr(record, "done", self.done) != self.done:
            self.last = time.monotonic()
        self.done = getattr(record, "done", self.done)
        self.failed = getattr(record, "failed", self.failed)
        self.memory = getattr(record, "peak_memory_mb", self.memory)
        if record.levelno >= logging.WARNING:
            self._above(record.getMessage(), LOW if record.levelno >= logging.ERROR else NOTE)
        elif record.levelno == logging.DEBUG and self.verbose:
            self._above(record.getMessage())

    def text(self):
        """How far the run has got: done (of how many, when known), failed, the time so far, the time each takes, and
        the time left, counting down from when the last transient finished."""
        now, join = time.monotonic(), self.style.separator.join
        took = now - self.started
        total = self.total if self.total is not None and self.total >= self.done else None
        if not self.done:
            if self.name:
                return join([f"Classifying {self.name}", _duration(took)])
            what = f"{total} transient{'s' if total != 1 else ''}" if total is not None else "transients"
            workers = f"{self.workers} worker{'s' if self.workers > 1 else ''}"
            return join([f"Classifying {what} on {workers}", _duration(took)])
        each = (self.last - self.started) / self.done
        count = self.done if total is None else f"{self.done}/{total}"
        parts = [f"{count} transient{'s' if (total or self.done) != 1 else ''}"]
        parts += [f"{self.failed} failed"] if self.failed else []
        parts += [_duration(took), f"{duration(each)} each"]
        if total is not None and total > self.done:
            left = each * (total - self.done) - (now - self.last)
            parts.append(f"about {_duration(left)} left" if left >= 1.0 else "finishing")
        return join(parts)

    def _warning(self, message, category, filename, lineno, file=None, line=None):
        self._above(f"warning: {message}", NOTE)

    def _above(self, text, *codes):
        with self.drawing:
            self._clear()
            sys.stderr.write(self.style(text, *codes) + "\n")
            self._draw()

    def _run(self):
        while not self.stopped.wait(0.1):
            with self.drawing:
                self._draw()

    def _draw(self):
        room = shutil.get_terminal_size().columns - 3  # never wrap, or the line cannot be redrawn in place
        sys.stderr.write("\r\033[K" + self.style(self.style.glyph(STAR, "*"), RULE) + " " + self.text()[:room])
        sys.stderr.flush()

    def _clear(self):
        sys.stderr.write("\r\033[K")
        sys.stderr.flush()
