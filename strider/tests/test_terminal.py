"""How ``strider classify`` looks: the framed report in a terminal and the plain one elsewhere, the line above a run,
the line that ends it, the live line, and a stop."""

import io
import logging
import re
import warnings

import pytest

pytest.importorskip("torch")

from strider import cli, terminal  # noqa: E402
from strider.tests.report_cases import result  # noqa: E402

PLAIN = re.compile(r"\033\[[0-9;]*m")


class Stream(io.StringIO):
    """A stream that is a terminal or not, with an encoding."""

    def __init__(self, tty=False, encoding="utf-8"):
        super().__init__()
        self.tty, self._encoding = tty, encoding

    @property
    def encoding(self):
        return self._encoding

    def isatty(self):
        return self.tty


def test_colour_and_symbols_only_in_a_utf8_terminal_without_no_color(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    assert terminal.Style(Stream(tty=True)).fancy and terminal.Style(Stream(tty=True, encoding="UTF_8")).fancy
    assert not terminal.Style(Stream()).fancy  # a file or a pipe
    assert not terminal.Style(Stream(tty=True, encoding="ascii")).fancy
    assert not terminal.Style(Stream(tty=True, encoding=None)).fancy
    monkeypatch.setenv("TERM", "dumb")
    assert not terminal.Style(Stream(tty=True)).fancy
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("NO_COLOR", "")
    assert not terminal.Style(Stream(tty=True)).fancy


def test_plain_it_is_the_result_s_own_text():
    one = result("ambiguous", warnings=["z below the IIL training range (z ≥ 0.65)"])
    plain = terminal.Style(Stream())
    assert terminal.report(one, "ambiguous", plain) == one.summary("ambiguous")
    assert terminal.report(one, "ambiguous", plain, full=True) == one.report("ambiguous")
    shown = terminal.report(one, "ambiguous", plain, "figures/ambiguous.png", full=True)
    assert shown == one.report("ambiguous") + "\n  Figure         figures/ambiguous.png" and shown.isascii()


def test_in_a_terminal_the_report_is_framed_and_coloured_by_meaning(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    one = result("clean", warnings=["shape and light-curve scores disagree"])
    one.flags = one.flags | {"poor_match": True}
    style = terminal.Style(Stream(tty=True))
    shown = terminal.report(one, "clean", style, "figures/clean.png", full=True)
    lines = PLAIN.sub("", shown).splitlines()
    assert lines[0].startswith("✦ clean ═") and len(lines[0]) == terminal.WIDTH == 80
    assert lines[-2] == "═" * terminal.WIDTH and lines[-1] == "  FIGURE         figures/clean.png"
    assert lines[1] == "  CLASS          IIL             97%, IIn 3%" and lines[3].endswith("1.173 (+0.014, −0.011)")
    assert lines[2] == "  GROUP          SN II           >99%"
    assert lines[5] == "  CONFIDENCE     Medium          IIL ahead of the runner-up, IIn (spectra only)"
    assert lines[7] == "  DATA           17 spectra      over 120 days observed, S/N 5.3 per 100 Å"
    assert "  NOTES          poor fit to the best template" in lines
    assert "── Report: IIL at z 1.17 " + "─" * 55 in lines  # complete, never cut, 80 wide
    assert "  PHASES         +0.6 to +55.8   rest-frame days from the peak, each ± 2.4" in lines
    first = lines.index("  SCORES         NETWORK         SHAPE           LIGHT CURVE")
    assert lines[first + 1] == "                 IIL             IIn             IIL"
    first = lines.index("  CLASS PROBABILITIES")
    assert lines[first + 1 : first + 5] == [
        "  IIL   █████████████████████████████    97%",
        "  IIn   █                                 3%",
        "  IIP   ▏                                <1%",
        "  others <1%",
    ]
    assert all(len(line) <= terminal.WIDTH for line in lines)
    assert f"\033[{terminal.MEDIUM};1mMedium\033[0m" in shown  # the class confidence by its meaning
    assert f"\033[{terminal.NOTE}mshape and light-curve scores disagree\033[0m" in shown
    assert f"\033[{terminal.RULE}m✦\033[0m" in shown and f"\033[{terminal.RULE}m{'█' * 29}\033[0m" in shown
    assert "\033[2m" not in shown  # nothing faint
    assert "  \033[1mCLASS PROBABILITIES\033[0m" in shown.splitlines() and "  IIn   █   " in shown
    # the same rows as the plain report, in capitals and with its symbols
    plain = one.report("clean").splitlines()
    assert len(lines) == len(plain) + 2 and lines[7].upper().replace("Å", "A") == plain[7].upper()


def test_the_lines_above_and_below_a_run(monkeypatch):
    from strider import __version__

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    plain, fancy = terminal.Style(Stream()), terminal.Style(Stream(tty=True))
    assert terminal.banner(plain, "my-model-1.0") == f"STRIDER {__version__}, my-model-1.0, CPU"
    shown = terminal.banner(fancy, "strider-15class-0.5", "cuda")  # the name the model loads by
    assert PLAIN.sub("", shown) == f"✦ STRIDER {__version__}, strider-15class, NVIDIA GPU"
    assert "·" not in shown and "\033[2m" not in shown
    assert terminal.banner(plain, "strider-15class-0.5", "mps") == f"STRIDER {__version__}, strider-15class, Mac GPU"
    assert terminal.finished(plain, 1, 0, 79) == "1 transient classified in 1 min 19 s"
    assert terminal.finished(plain, 2, 1, 5) == "2 transients classified, 1 failed, in 5 s"
    assert terminal.finished(plain, 412, 3, 7500, "results.parquet") == (
        "412 classified, 3 failed, in 2 h 05 min -> results.parquet"
    )
    assert PLAIN.sub("", terminal.finished(fancy, 412, 3, 7500, "results.parquet")) == (
        "✓ 412 classified, 3 failed, in 2 h 05 min → results.parquet"
    )


def test_the_last_line_gives_the_most_memory_a_process_used(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    plain, fancy = terminal.Style(Stream()), terminal.Style(Stream(tty=True))
    shown = terminal.finished(fancy, 1, 0, 17, memory_mb=4600.0)
    assert PLAIN.sub("", shown) == "✓ 1 transient classified in 17 s, at most 4.6 GB of memory"  # the device is above
    assert shown.endswith("17 s, at most 4.6 GB of memory") and "\033[2m" not in shown
    assert (
        terminal.finished(plain, 1, 0, 17, memory_mb=850.0)
        == "1 transient classified in 17 s, at most 850 MB of memory"
    )
    assert terminal.finished(plain, 3, 0, 2, "results.parquet", 10, 4600.0) == (
        "3 classified in 2 s -> results.parquet (10 in the file), at most 4.6 GB of memory"
    )
    assert terminal.finished(plain, 1, 0, 17) == "1 transient classified in 17 s"  # unmeasured
    assert [terminal.memory(mb) for mb in (850.0, 999.4, 999.6, 4630.0, 12400.0)] == [
        "850 MB",
        "999 MB",
        "1.0 GB",
        "4.6 GB",
        "12.4 GB",
    ]
    assert [terminal.duration(s) for s in (0.054, 0.42, 4.24, 17.4, 192.0)] == [
        "0.054 s",
        "0.42 s",
        "4.2 s",
        "17 s",
        "3 min 12 s",
    ]


def test_the_live_line_follows_the_log_and_puts_warnings_above_it(capsys):
    log = logging.getLogger("strider")
    before = log.level, log.propagate, warnings.showwarning
    with terminal.LiveLine(name="sn_ia") as live:
        assert live.text() == "Classifying sn_ia, 0 s"
        log.debug("sn_ia: classified in 3 s", extra={"done": 1, "failed": 0, "peak_memory_mb": 4600.0})
        assert live.text().startswith("1 transient, ") and live.memory == 4600.0
        log.info("1 done, 0 failed, after 3 s", extra={"done": 2, "failed": 1})
        assert live.text().startswith("2 transients, 1 failed, ")
        warnings.warn("the figure could not be saved", stacklevel=1)
    err = capsys.readouterr().err  # each transient's line only with verbose
    assert "warning: the figure could not be saved\n" in err and "sn_ia: classified" not in err
    assert (log.level, log.propagate, warnings.showwarning) == before
    assert terminal.LiveLine(workers=4).text() == "Classifying transients on 4 workers, 0 s"
    counted = terminal.LiveLine(workers=4, total=10)
    assert counted.text() == "Classifying 10 transients on 4 workers, 0 s"
    counted.started -= 32
    counted.emit(logging.makeLogRecord({"levelno": logging.INFO, "msg": "", "done": 2, "failed": 0}))
    assert counted.text() == "2/10 transients, 32 s, 16 s each, about 2 min 08 s left"
    counted.started, counted.last = counted.started - 10, counted.last - 10  # 10 s on, nothing new finished
    assert counted.text() == "2/10 transients, 42 s, 16 s each, about 1 min 58 s left"  # down, not up
    counted.started, counted.last = counted.started - 200, counted.last - 200  # past the estimate
    assert counted.text().endswith("16 s each, finishing")
    quick = terminal.LiveLine(total=100)
    quick.started -= 3
    quick.emit(logging.makeLogRecord({"levelno": logging.INFO, "msg": "", "done": 2, "failed": 0}))
    assert "1.5 s each" in quick.text()
    quick.style.fancy = True
    assert quick.text().startswith("2/100 transients, 3 s, 1.5 s each, about")


def test_a_run_counts_its_transients_from_the_ids_alone(tmp_path):
    from argparse import Namespace

    from strider.io import read_spectra
    from strider.runs import in_job

    table = cli.EXAMPLE.parent / "example.parquet"
    run = Namespace(columns=None, only=None, omit=None, resume=False)
    assert cli.planned(table, run, None, None) == 3
    assert cli.planned(table, Namespace(columns=None, only=["sn_ia"], omit=None, resume=False), None, None) == 1
    assert cli.planned(table, Namespace(columns=None, only=None, omit=["sn_ia"], resume=False), None, None) == 2
    keys = list(read_spectra(table))
    assert cli.planned(table, run, (0, 2), None) == sum(in_job(key, (0, 2)) for key in keys)
    renamed = cli.EXAMPLE.parent / "example_own_names.parquet"
    named = Namespace(columns={"object_id": "SNID"}, only=None, omit=None, resume=False)
    assert cli.planned(renamed, named, None, None) == 3
    assert cli.planned(tmp_path / "one.csv", run, None, None) == 1


def test_a_stop_says_so_and_how_to_carry_on(monkeypatch, tmp_path, capsys):
    def stopped(args):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "classify", stopped)
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["classify", "spectra.parquet", "-o", str(tmp_path / "results.parquet")])
    assert excinfo.value.code == 130
    assert capsys.readouterr().err == "strider: stopped; continue with --resume\n"


def test_the_count_reads_the_ids_a_batch_at_a_time(monkeypatch):
    from argparse import Namespace

    import pyarrow.parquet as pq

    def whole(*args, **kwargs):
        raise AssertionError("the whole id column was read at once")

    monkeypatch.setattr(pq, "read_table", whole)  # a table of pixels has many rows for each transient
    by_pixel = cli.EXAMPLE.parent / "example_by_pixel.parquet"
    assert cli.planned(by_pixel, Namespace(columns=None, only=None, omit=None, resume=False), None, None) == 3


def test_a_resumed_run_counts_this_session_and_says_what_the_file_holds():
    style = terminal.Style(Stream())
    assert terminal.finished(style, 1, 0, 2, "results.parquet", 10000) == (
        "1 classified in 2 s -> results.parquet (10000 in the file)"
    )
    assert terminal.finished(style, 3, 0, 2, "results.parquet", 3).endswith("-> results.parquet")


def test_a_stopped_merge_does_not_suggest_resume(monkeypatch, tmp_path, capsys):
    def stopped(args):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "merge", stopped)
    with pytest.raises(SystemExit):
        cli.main(["merge", "a.parquet", "b.parquet", "-o", str(tmp_path / "results.parquet")])
    assert capsys.readouterr().err == "strider: stopped\n"


def test_a_report_names_only_a_figure_this_run_saved(tmp_path):
    import os

    assert cli.saved_figure(None, "sn_ia", 0.0) is None
    assert cli.saved_figure(tmp_path, "sn_ia", 0.0) is None  # never saved
    old = tmp_path / "sn_ia.png"
    old.write_bytes(b"png")
    os.utime(old, (1e9, 1e9))
    assert cli.saved_figure(tmp_path, "sn_ia", 2e9) is None  # from an earlier run
    assert cli.saved_figure(tmp_path, "sn_ia", 1e9) == old


def test_a_build_up_follows_the_summary_plain_and_framed(monkeypatch):
    from strider.io import accumulation

    one = result("sn_ia")
    one.accumulation = accumulation({k: result("sn_ia", spectrum_mjd=one.spectrum_mjd[:k]) for k in (1, 2)})
    plain = terminal.report(one, "sn_ia", terminal.Style(Stream()))
    assert plain == "\n".join([one.summary("sn_ia"), *one._build_up_lines()]) and plain.isascii()
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    framed = PLAIN.sub("", terminal.report(one, "sn_ia", terminal.Style(Stream(tty=True)), full=True)).splitlines()
    assert "  SPECTRUM BY SPECTRUM" in framed and framed.index("  SPECTRUM BY SPECTRUM") > framed.index(
        "  CLASS PROBABILITIES"
    )
    assert all(len(line) <= terminal.WIDTH for line in framed) and framed[-1] == "═" * terminal.WIDTH
