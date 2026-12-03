"""Reading spectra and writing results: `Transient` and `Classification`, the readers of the input formats and the
writers of the results files.

A number that does not apply is written empty (None), never NaN or infinite. docs/usage.rst gives the input formats
and docs/results.rst the results files.
"""

import hashlib
import json
import math
import numbers
import os
import re
import textwrap
import warnings
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, fields, replace
from importlib.resources import files
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .posterior import central_interval
from .preprocess import _spectra, snr_per_100A

__all__ = [
    "Spectrum",
    "Transient",
    "Classification",
    "Redshift",
    "select",
    "load_example",
    "read_spectra",
    "iter_spectra",
    "input_fingerprint",
    "read_transient",
    "read_smdc",
    "write_spectra",
    "results_schema",
    "results_table",
    "write_results",
    "read_results",
    "accumulation",
    "write_accumulation",
    "write_probability_maps",
    "write_redshift_curves",
]

EXAMPLE = files("strider") / "data" / "example.parquet"
SCHEMA_VERSION = 4
# the stable codes of a result's warnings and flags, in the order a result lists them
WARNING_CODES = (
    "second_redshift",
    "shape_light_curve_disagree",
    "below_training_range",
    "few_classes_trained",
    "fit_failed",
    "time_series_failed",
    "derived_failed",
    "peak_unreliable",
    "poor_match",
    "dusty",
    "errors_mismatch",
    "low_coverage",
    "host_redshift_overruled",
)
FLAGS = WARNING_CODES[3:]  # the codes a result also holds as flags: all but the Class confidence line's
# the Class confidence line's warning that the main redshift lies below the top class's training transients
TRAINING_RANGE_WARNING = "z below the {name} training range (z ≥ {start:.2f})"
# why the class and group confidence are not assessed where few classes are trained (``few_classes_trained``)
FEW_CLASSES = "few classes trained at this redshift"
PEAK_NOTES = {
    "outside the dates tried": "peak date unreliable: it may lie outside the dates tried",
    "very bright": "peak date unreliable: very bright, S/N 150 or more per 100 Å",
}
# the flags the Notes give, most serious first
NOTE_ORDER = (
    "fit_failed",
    "time_series_failed",
    "derived_failed",
    "errors_mismatch",
    "low_coverage",
    "poor_match",
    "peak_unreliable",
    "dusty",
    "few_classes_trained",
    "host_redshift_overruled",
)
LEVELS = ("low", "medium", "high")
# the results table's list columns, and how a CSV file joins each one's items
LISTS = {
    "warnings": "; ",
    "warning_codes": "; ",
    "closest_templates": "; ",
    "spectra_dropped": "; ",
    "given_classes": "; ",
    "closest_template_weights": " ",
    "spectra_used": " ",
    "selection_drop": " ",
    "spectrum_mjd": " ",
    "phase": " ",
    "phase_err_high": " ",
    "phase_err_low": " ",
}
# a result's build-up as the first spectra arrive (`accumulation`): each row's fields, each a list column of the
# results table named accumulation_<field>
BUILD_UP = (
    "spectra",
    "last_mjd",
    "top_class",
    "top_probability",
    "p_ia",
    "redshift",
    "redshift_err_high",
    "redshift_err_low",
    "peak_mjd",
    "peak_mjd_err_high",
    "peak_mjd_err_low",
)
LISTS |= {f"accumulation_{name}": "; " if name == "top_class" else " " for name in BUILD_UP}
# what was given besides the spectra (`Classification.given`), each a results column named given_<name>
GIVEN_NUMBERS = (
    "redshift_min",
    "redshift_max",
    "host_redshift",
    "host_redshift_error",
    "peak_mjd",
    "peak_mjd_error",
)
INDENT, LABEL, VALUE, WIDTH = 2, 15, 16, 79  # the report's indent, label and value columns, and its longest line
# the report's symbols, and how the plain report spells them in ASCII
ASCII = ((" · ", ", "), ("−", "-"), ("–", "-"), ("±", "+/-"), ("≥", ">="), ("≤", "<="), ("Å", "A"), ("…", "..."))
# a transient's table columns, each with the names it may have
COLUMNS = {
    "mjd": ("mjd", "time"),
    "wavelength": ("wavelength",),
    "flux": ("flux",),
    "error": ("error", "flux_err", "fluxerr"),
    "mask": ("mask",),
    "spectrum_id": ("spectrum_id",),
    "host_redshift": ("host_redshift",),
    "host_redshift_error": ("host_redshift_error",),
    "peak_mjd": ("peak_mjd",),
    "peak_mjd_error": ("peak_mjd_error",),
}
# what a transient may give besides its spectra, the same on every row of its table
KNOWN = ("host_redshift", "host_redshift_error", "peak_mjd", "peak_mjd_error")


@dataclass
class Spectrum:
    """One prism spectrum of a transient, taken at one date.

    Parameters
    ----------
    wavelength : numpy.ndarray
        Observer-frame wavelength in Å, on any grid.
    flux, error : numpy.ndarray
        Flux per unit wavelength (f_λ), in any units, and its 1σ error in the same units.
    mjd : float
        The date, as an MJD.
    mask : numpy.ndarray, optional
        True for pixels to ignore.
    """

    wavelength: np.ndarray
    flux: np.ndarray
    error: np.ndarray
    mjd: float
    mask: np.ndarray | None = None


@dataclass
class Transient:
    """One transient: its spectra and, when known, its host galaxy's redshift and its peak date.

    Parameters
    ----------
    spectra : list of strider.Spectrum
        Its spectra, in any order.
    host_redshift, host_redshift_error : float, optional
        The host galaxy's redshift and its 1σ error. Give both or neither.
    peak_mjd, peak_mjd_error : float, optional
        A known peak date, in MJD, and its 1σ error in observer-frame days (3 if left out). For SN Ia it is the
        B-band maximum, such as a SALT3 fit's t0.
    selection : dict, optional
        How the spectra were chosen from those given (`select`).
    """

    spectra: list[Spectrum]
    host_redshift: float | None = None
    host_redshift_error: float | None = None
    peak_mjd: float | None = None
    peak_mjd_error: float | None = None
    selection: dict | None = None

    def __post_init__(self):
        if self.peak_mjd is None and self.peak_mjd_error is not None:
            raise ValueError("it gives a peak_mjd_error without a peak_mjd; give both, or the peak_mjd alone")

    @classmethod
    def from_table(cls, table) -> "Transient":
        """Make a transient from a table with one row per pixel.

        Parameters
        ----------
        table : pandas.DataFrame, astropy.table.Table or dict of array_like
            The columns ``mjd``, ``wavelength`` (Å), ``flux`` and ``error``, and optionally ``mask``, ``spectrum_id``,
            ``host_redshift``, ``host_redshift_error``, ``peak_mjd`` and ``peak_mjd_error``. ``time`` can stand for
            ``mjd``, and ``flux_err`` or ``fluxerr`` for ``error``. The rows with one ``spectrum_id``, or else one MJD,
            are one spectrum. Astropy columns with units are converted to Å and f_λ.

        Returns
        -------
        strider.Transient
        """
        if not hasattr(table, "keys"):
            raise ValueError(
                "give a table with one row per pixel (a pandas DataFrame, an astropy Table or a dict of "
                "columns), or the wavelength, flux, error and mjd of each spectrum"
            )
        names = {str(name).strip().lower(): name for name in table.keys()}
        found = {
            key: next((names[alias] for alias in aliases if alias in names), None) for key, aliases in COLUMNS.items()
        }
        missing = [key for key in ("mjd", "wavelength", "flux", "error") if found[key] is None]
        if missing:
            raise ValueError(
                f"the table has no {', '.join(missing)} column; its columns are "
                f"{', '.join(map(str, table.keys()))}. Give one row per pixel, with the columns mjd, "
                "wavelength, flux and error, and optionally mask"
            )
        wavelength, flux, error = _in_units(*(table[found[key]] for key in ("wavelength", "flux", "error")))
        _checked_wavelength(wavelength)
        mjd = _floats(table[found["mjd"]])
        mask = None if found["mask"] is None else np.asarray(table[found["mask"]], dtype=bool)
        if not len(mjd):
            raise ValueError("the table has no rows")
        if not np.isfinite(mjd).all():
            raise ValueError("a row has no finite mjd; give every row the MJD of its spectrum")
        labels = mjd if found["spectrum_id"] is None else _labels(table[found["spectrum_id"]])
        names, first = np.unique(labels, return_index=True)
        spectra = []
        for name in names[np.argsort(first)]:
            rows = labels == name
            dates = np.unique(mjd[rows])
            if len(dates) > 1:
                raise ValueError(f"spectrum {name} has {len(dates)} MJDs; give every row of a spectrum its one MJD")
            if len(np.unique(wavelength[rows])) < rows.sum():
                raise ValueError(
                    f"the rows at MJD {dates[0]} repeat a wavelength; give each spectrum its own MJD or spectrum_id"
                )
            spectra.append(
                Spectrum(
                    wavelength[rows], flux[rows], error[rows], float(dates[0]), None if mask is None else mask[rows]
                )
            )
        host = []
        for key in KNOWN:
            values = [np.nan] if found[key] is None else np.unique(_number_column(table[found[key]], key))
            if len(values) > 1:
                raise ValueError(f"the table gives {len(values)} values of {key}; give the same on every row")
            host.append(None if np.isnan(values[0]) else float(values[0]))
        return cls(spectra, *host)


def select(
    transient: Transient,
    start: float | None = None,
    end: float | None = None,
    best: int | None = None,
    drop: Sequence[int] | None = None,
) -> Transient:
    """Leave out the spectra numbered ``drop``, then keep only those taken from MJD ``start`` to ``end``, both
    included, and of those the ``best`` with the highest S/N per 100 Å; any may be left out.

    Parameters
    ----------
    transient : strider.Transient
    start, end : float, optional
        The first and last MJD kept.
    best : int, optional
        How many spectra to keep: those with the highest S/N per 100 Å over 1.0-1.6 µm, the earlier on a tie. A
        spectrum that covers too little of that range comes last.
    drop : sequence of int, optional
        The spectra to leave out, by their number in the input, counting from 1, as the report numbers them.

    Returns
    -------
    strider.Transient
        The transient with the spectra kept. Its ``selection`` gives ``start``, ``end``, ``best``, ``drop``,
        ``spectra_given``, the number of spectra before the choice, and ``positions``, each kept spectrum's position
        in the input.

    Raises
    ------
    TypeError
        If ``start`` or ``end`` is not a number, ``best`` not a whole number, or ``drop`` not whole numbers.
    ValueError
        If ``start`` or ``end`` is not finite, ``best`` or a number in ``drop`` is below 1, a spectrum to leave out is
        not in the input, none is left, or no spectrum was taken between ``start`` and ``end``.

    Chosen again, a transient keeps the earlier choice too: the dates narrow, the spectra left out add up, and the
    smaller ``best`` is kept.
    """
    for name, value in (("start", start), ("end", end)):
        if value is not None and not _number(value):
            raise TypeError(f"{name} must be an MJD, a number, not {value!r}")
        if value is not None and not math.isfinite(value):
            raise ValueError(f"{name} must be a finite MJD, not {value!r}")
    if best is not None and not _whole(best):
        raise TypeError(f"best must be a whole number of spectra, not {best!r}")
    if best is not None and best < 1:
        raise ValueError(f"best keeps at least 1 spectrum, not {best}")
    drop = list(drop) if drop is not None else []
    if not all(_whole(n) for n in drop):
        raise TypeError(f"drop takes spectrum numbers, whole numbers counting from 1, not {drop!r}")
    if any(n < 1 for n in drop):
        raise ValueError(f"drop takes spectrum numbers counting from 1, as the report numbers them, not {min(drop)}")
    drop = sorted({int(n) for n in drop}) or None
    if start is None and end is None and best is None and drop is None:
        return transient
    low, high = (-np.inf if start is None else float(start)), (np.inf if end is None else float(end))
    if low > high:
        raise ValueError(f"the start, MJD {low}, is after the end, MJD {high}")
    if not transient.spectra:
        raise ValueError("the transient has no spectra")
    positions = _input_positions(transient) or list(range(len(transient.spectra)))
    kept = list(range(len(transient.spectra)))
    if drop is not None:
        numbers = [position + 1 for position in positions]
        missing = [n for n in drop if n not in numbers]
        if missing:
            count = len(numbers)
            have = (
                f"the input has {count} spectr{'a' if count != 1 else 'um'}"
                if numbers == list(range(1, count + 1))
                else f"the spectra kept are numbered {', '.join(map(str, numbers))}"
            )
            raise ValueError(f"there is no spectrum {missing[0]} to leave out: {have}")
        kept = [n for n in kept if numbers[n] not in drop]
        if not kept:
            raise ValueError(f"leaving out spectr{'a' if len(drop) > 1 else 'um'} {_listed(drop)} leaves no spectrum")
    dates = [spectrum.mjd for spectrum in transient.spectra]
    within = [n for n in kept if low <= dates[n] <= high]
    if not within:
        window = " to ".join(f"MJD {end}" for end in (start, end) if end is not None)
        given = f"its spectra run from MJD {min(dates[n] for n in kept):.2f} to {max(dates[n] for n in kept):.2f}"
        raise ValueError(f"no spectrum was taken {'from' if start is not None else 'up to'} {window}; {given}")
    kept = within
    if best is not None:
        ranked = sorted(kept, key=lambda n: (-_snr(transient.spectra[n]), dates[n], n))
        kept = sorted(ranked[:best])
    earlier = transient.selection or {}

    def both(name, value, pick):
        found = [given for given in (earlier.get(name), value) if given is not None]
        return pick(found) if found else None

    chosen = {
        "start": both("start", start, max),
        "end": both("end", end, min),
        "best": both("best", best, min),
        "drop": both("drop", drop, lambda found: sorted(set().union(*found))),
        "spectra_given": earlier.get("spectra_given", len(transient.spectra)),
        "positions": [positions[n] for n in kept],
    }
    return replace(transient, spectra=[transient.spectra[n] for n in kept], selection=chosen)


def _number(value):
    """Whether a value is a number, not True or False."""
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


def _whole(value):
    """Whether a value is a whole number, not True or False."""
    return isinstance(value, numbers.Integral) and not isinstance(value, (bool, np.bool_))


def _listed(numbers):
    """Spectrum numbers as a list in words: 3, or 3 and 7, or 3, 5 and 7."""
    numbers = [str(n) for n in numbers]
    return numbers[0] if len(numbers) == 1 else f"{', '.join(numbers[:-1])} and {numbers[-1]}"


def _snr(spectrum):
    """A spectrum's S/N per 100 Å over 1.0-1.6 µm by its own errors, as the Data line gives the spectra's combined;
    -inf where it covers too little of that range."""
    columns = ([spectrum.wavelength], [spectrum.flux], [spectrum.error], [spectrum.mask])
    with warnings.catch_warnings():  # a spectrum with no usable pixel gives NaN, after numpy warns
        warnings.simplefilter("ignore", RuntimeWarning)
        found = snr_per_100A(*zip(*_spectra(*columns, 1)))
    return found if np.isfinite(found) else -np.inf


def _input_positions(transient: Transient) -> list[int] | None:
    """Each spectrum's position in the input, counting from 0, when they were chosen from more (`select`); else None."""
    positions = (transient.selection or {}).get("positions")
    return list(positions) if positions is not None and len(positions) == len(transient.spectra) else None


def _checked_wavelength(wavelength):
    """Wavelengths, refused with a plain reason if they look like microns or nm rather than Å."""
    finite = wavelength[np.isfinite(wavelength)]
    middle = np.median(finite) if len(finite) else np.nan
    unit = "microns" if middle < 30 else "nm" if 300 <= middle < 3000 else None
    if unit is not None:
        raise ValueError(
            f"the wavelengths look like {unit} (median {middle:.4g}); STRIDER reads Å. Give them in Å, or give "
            "their unit: --wavelength-unit micron or nm (wavelength_unit= in Python), or an astropy column's unit"
        )
    return wavelength


def _number_column(values, name):
    """A column of numbers, such as ``peak_mjd``, as float64; NaN where empty."""
    try:
        values = np.ma.asarray(values, dtype=object)
        return np.array([np.nan if value is None or value == "" else float(value) for value in values.filled(None)])
    except (TypeError, ValueError):
        raise ValueError(f"its {name} must be a number") from None


def _floats(values):
    """Float64 values, NaN where a masked column has no value."""
    return np.ma.filled(np.ma.asarray(values, dtype=np.float64), np.nan)


def _labels(values):
    """Spectrum ids as text, refused if any is missing."""
    values = np.ma.filled(np.ma.asarray(values, dtype=object), None)
    if any(value is None or (isinstance(value, float) and np.isnan(value)) for value in values):
        raise ValueError("a row has no spectrum_id; give every row the id of its spectrum, or leave the column out")
    return np.array([str(value) for value in values])


def _in_units(wavelength, flux, error):
    """Wavelength in Å, and flux and error as f_λ in erg s⁻¹ cm⁻² Å⁻¹ where astropy units are given."""
    if getattr(wavelength, "unit", None) is not None:
        from astropy import units

        wavelength = units.Quantity(_floats(wavelength), wavelength.unit).to_value(units.AA, units.spectral())
    wavelength = _floats(wavelength)
    if getattr(flux, "unit", None) is None:
        return wavelength, _floats(flux), _floats(error)
    from astropy import units

    flam, density = units.erg / units.s / units.cm**2 / units.AA, units.spectral_density(wavelength * units.AA)
    return wavelength, *(
        units.Quantity(_floats(values), getattr(values, "unit", None) or flux.unit).to_value(flam, density)
        for values in (flux, error)
    )


class _Row(NamedTuple):
    """A report row; ``tone`` (a confidence level, ``warning``, ``note`` or empty) sets its colour in a terminal."""

    label: str
    value: str = ""
    context: str = ""
    tone: str = ""
    width: int = VALUE  # the value column's width, so rows of one kind line up


def _ascii(text):
    for symbol, plain in ASCII:
        text = text.replace(symbol, plain)
    return text


def _render(rows, plain=True, paint=None):
    """The report lines of ``rows`` within `WIDTH`, long values wrapping onto indented lines. ``plain`` gives ASCII;
    otherwise labels are capitals and ``paint(text, part, tone)`` may colour each part."""
    paint = paint or (lambda text, part, tone: text)
    start, lines = INDENT + LABEL, []
    for label, value, context, tone, width in rows:
        label, value, context = (
            (_ascii(text) for text in (label, value, context)) if plain else (label.upper(), value, context)
        )
        lead = " " * INDENT + paint(f"{label:<{LABEL}}", "label", tone) if label else " " * start
        values = textwrap.wrap(value, WIDTH - start, break_on_hyphens=False) or [""]
        column = start + max(width, len(values[-1]) + 2)
        if context and WIDTH - column < min(len(context), 20):  # no room beside the value: below it
            column = start + VALUE
            values.append("")
        contexts = textwrap.wrap(context, WIDTH - column, break_on_hyphens=False) if context else []
        for n, part in enumerate(values):
            line = (lead if n == 0 else " " * start) + paint(part, "value", tone)
            if n == len(values) - 1 and contexts:
                line += " " * (column - start - len(part)) + paint(contexts[0], "context", tone)
            lines.append(line.rstrip())
        lines += [" " * column + paint(part, "context", tone) for part in contexts[1:]]
    return lines


TIERS = ((0.9, "green"), (0.7, "yellow"), (0.5, "orange"), (0.0, "red"))


def _tier(probability):
    return next(name for floor, name in TIERS if probability >= floor)


def _percent(probability):
    """A probability as a whole percentage, but <1% below 0.01 and >99% from 0.995, so none reads as 0% or 100%."""
    if probability >= 0.995:
        return ">99%"
    return f"{100 * probability:.0f}%" if probability >= 0.01 else "<1%"


def _name(label):
    """A class as the report and the figure name it: SN Ia, not Ia."""
    return "SN Ia" if label == "Ia" else label


def _uncertain(value, above, below, most=3, unit="", signed=False):
    """A value and its errors up and down as text, ``1.088`` and ``(+0.004, −0.005)``, or ``(± 2)`` when the sides
    round alike; a negative error shows as 0. The smaller side has two significant figures, at most ``most`` decimals
    but never under one figure, up to ``most`` + 1. A side that rounds to 0 at ``most`` + 1 decimals, such as rounding
    error, does not set the decimals, and a value that rounds to 0 has no sign."""
    above, below = max(above, 0.0), max(below, 0.0)
    sides = [side for side in (above, below) if round(side, most + 1) > 0]
    digits = most
    if sides:
        one = max(0, -math.floor(math.log10(min(sides))))  # the decimals of one significant figure
        digits = min(max(min(one + 1, most), one), most + 1)
    value = 0.0 if round(value, digits) == 0 else value
    shown = format(value, f"{'+' if signed else ''}.{digits}f").replace("-", "−")
    up, down = format(above, f".{digits}f"), format(below, f".{digits}f")
    return shown, f"(± {up}{unit})" if up == down else f"(+{up}, −{down}{unit})"


def _exact(number):
    """A number given, such as an MJD, as it was typed: up to 15 significant figures, without trailing zeros."""
    return f"{number:.15g}"


def _date(value, above, below, unit=" days"):
    """A date in MJD and its errors in days, to a tenth of a day like the phases."""
    return _uncertain(value, above, below, most=1, unit=unit)


def _applies(status):
    """Whether an output not measured still applies to the class: not if the class itself left it out."""
    return status.partition(": ")[2] not in ("not SN Ia", "SN Ia", "class")


def _why(status, name=None):
    """A status as the report gives it, kind and reason: ``not measured: S/N below 1`` as ``not measured`` and
    ``S/N per 100 Å below 1``."""
    kind, _, reason = status.partition(": ")
    plain = {"SN Ia": "SN Ia: its colour is c", "class": f"not for {_name(name)}"}
    return kind, plain.get(reason, reason.replace("S/N", "S/N per 100 Å"))


class Redshift(NamedTuple):
    """The redshift given one class (`Classification.redshift_given`): main peak, its errors and the posterior."""

    redshift: float
    redshift_err_high: float
    redshift_err_low: float
    redshift_posterior: np.ndarray


@dataclass(repr=False)
class Classification:
    """The result for one transient. docs/results.rst explains each field and status in full.

    ``print(result)`` gives its summary, ``result.report()`` the full report and ``result.plot()`` its figure. Numbers
    that do not apply are None, and a gap with nothing to compare is NaN. Each ``<name>_err_high`` and
    ``<name>_err_low`` is the distance from the value up and down to an end of its central 68% interval.

    Attributes
    ----------
    model, fingerprint: the model's name, and a code that identifies its files and settings
    class_probabilities: the probability of each class, by name
    equal_prior_probabilities: the class probabilities if every class were equally common
    p_ia: the probability of SN Ia (normal SN Ia, without 91bg or Iax)
    redshift: the main peak of ``redshift_posterior``
    redshift_probability: the probability that the redshift lies within 0.1 of ``redshift``
    redshift_peaks: each distinct peak as (redshift, probability within 0.1 of it), the main one first
    redshift_err_high, redshift_err_low: the redshift's errors
    redshift_grid, redshift_cell_widths: the model's redshifts, and the width of the cell each stands for
    redshift_posterior: the probability in each redshift cell, summing to 1; divide by the widths for a density
    class_redshift_posterior: (classes, redshifts) the redshift posterior given each class; NaN for a class with none
    class_redshifts: the main-peak redshift given each class; NaN for a class with none
    log_evidence: (classes, redshifts) the probability map: the weighted log scores before any prior, -inf untrained
    trained_classes: the classes with training transients at ``redshift``
    flags: each flag of `strider.io.FLAGS`, True where set
    best_match: the class and redshift that best match the data, within those allowed, before any other prior
    next_best_class: the best other class allowed, at its own best redshift; None with one class allowed
    confidence_gap: how far the best match leads the next-best class, in log units; NaN with one class allowed
    class_confidence: ``high``, ``medium`` or ``low``, read from the gap; ``not assessed`` with one class allowed or
    where few classes are trained (``few_classes_trained``)
    warnings: why the class may be less clear than its confidence says, as the summary gives them
    spectra_used: each spectrum used, by its position in the input (from 0, before any `select`), in time order
    spectrum_mjd: the MJD of each spectrum used
    days_observed: observer-frame days from the first spectrum used to the last
    snr_per_100A: the S/N per 100 Å over 1.0-1.6 µm of the spectra used, combined
    group, group_confidence, group_confidence_gap: the best match's group of classes, its confidence and its gap
    spectra_dropped: why each spectrum left out was left out, by its position in the input
    selection: how the spectra were chosen by date (`strider.io.select`), or None
    given: what was given besides the spectra: ``classes``, ``redshift_range`` (an open end None), ``host_redshift``,
    ``peak_mjd`` and ``max_spectra``
    accumulation: how the result built up as the spectra arrived, one row of `strider.io.BUILD_UP` each, or None
    redshift_range: the redshift range the result was restricted to, or None
    warning_codes: a stable code for each warning and each flag set, in the order of `strider.io.WARNING_CODES`
    fit_failure, time_series_failure: why the joint spectral fit or the time-series network could not be used
    derived_failures: why each derived output that raised an error was not measured, by its name
    derived_class, derived_redshift: where the derived outputs are read: the top class at the grid redshift nearest its
    own (``class_redshifts``)
    peak_mjd, peak_mjd_err_high, peak_mjd_err_low: the class template's peak date (for SN Ia the B-band maximum), MJD
    peak_unreliable_reason: ``outside the dates tried`` or ``very bright`` when the peak date is unreliable
    phase, phase_err_high, phase_err_low: each spectrum's phase, in rest-frame days from the peak date
    sn_ia_x1, sn_ia_c (each with its errors): the SN Ia SALT3 stretch and colour
    sn_ia_status: ``measured``, or ``not measured:`` and why
    ebv, ebv_err_high, ebv_err_low: the host galaxy's dust reddening E(B−V), in mag, its median
    ebv_upper_limit: whether E(B−V) is an upper limit, its posterior peaking at no dust
    p_dusty: the probability that E(B−V) is above 0.1
    ebv_status: ``measured``, or ``not measured:`` and why
    closest_templates: the top class's templates that best match the data, with their weights
    match_quality: ``good``, ``poor``, or ``not assessed:`` and why
    match_quality_p, match_quality_part: how rare so poor a fit is, and the part that fits worse
    noise_scale: the joint spectral fit's median scale on the errors, about 1 when they describe the noise
    """

    model: str
    fingerprint: str
    class_probabilities: dict[str, float]
    equal_prior_probabilities: dict[str, float]
    p_ia: float
    redshift: float
    redshift_probability: float
    redshift_peaks: list[tuple[float, float]]
    redshift_err_high: float
    redshift_err_low: float
    redshift_grid: np.ndarray
    redshift_cell_widths: np.ndarray
    redshift_posterior: np.ndarray
    class_redshift_posterior: np.ndarray
    class_redshifts: dict[str, float]
    log_evidence: np.ndarray
    trained_classes: list[str]
    flags: dict[str, bool]
    best_match: tuple[str, float]
    next_best_class: str | None
    confidence_gap: float
    class_confidence: str
    warnings: list[str]
    spectra_used: list[int]
    spectrum_mjd: list[float]
    days_observed: float
    snr_per_100A: float
    group: str | None = None
    group_confidence: str | None = None
    group_confidence_gap: float = np.nan
    spectra_dropped: dict[int, str] = field(default_factory=dict)
    selection: dict | None = None
    given: dict = field(default_factory=dict)
    accumulation: list[dict] | None = None
    redshift_range: tuple[float, float] | None = None
    warning_codes: list[str] = field(default_factory=list)
    fit_failure: str | None = None
    time_series_failure: str | None = None
    derived_failures: dict[str, str] = field(default_factory=dict)
    derived_class: str | None = None
    derived_redshift: float | None = None
    peak_mjd: float | None = None
    peak_mjd_err_high: float | None = None
    peak_mjd_err_low: float | None = None
    peak_unreliable_reason: str | None = None
    phase: list[float] | None = None
    phase_err_high: list[float] | None = None
    phase_err_low: list[float] | None = None
    sn_ia_x1: float | None = None
    sn_ia_x1_err_high: float | None = None
    sn_ia_x1_err_low: float | None = None
    sn_ia_c: float | None = None
    sn_ia_c_err_high: float | None = None
    sn_ia_c_err_low: float | None = None
    sn_ia_status: str = "not measured"
    ebv: float | None = None
    ebv_err_high: float | None = None
    ebv_err_low: float | None = None
    ebv_upper_limit: bool = False
    p_dusty: float | None = None
    ebv_status: str = "not measured"
    closest_templates: list[tuple[str, float]] = field(default_factory=list)
    match_quality: str = "not assessed"
    match_quality_p: float | None = None
    match_quality_part: str | None = None
    noise_scale: float | None = None

    def __str__(self) -> str:
        return self.summary()

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_source", None)  # the model and the spectra, for the figure only
        return state

    def __repr__(self) -> str:
        top, probability = self._ranked()[0]
        return f"<Classification {top} {_percent(probability)}, z {self.redshift:.2f}>"

    def summary(self, name: str | None = None) -> str:
        """Return the summary: the class, redshift, peak date, class confidence with any warnings, the data, what was
        given and any notes. The errors in brackets give the central 68% range.

        Parameters
        ----------
        name : str, optional
            A heading, such as the transient's name.

        Returns
        -------
        str
        """
        head = name or "STRIDER result"
        head = head if len(head) <= WIDTH else head[: WIDTH - 3] + "..."
        return "\n".join([head, *_render(self._summary_rows())])

    def report(self, name: str | None = None) -> str:
        """Return the full report: the summary, the derived outputs, each spectrum's phase and, if it was asked for,
        how the result built up.

        Parameters
        ----------
        name : str, optional
            A heading, such as the transient's name.

        Returns
        -------
        str
        """
        return "\n".join([self.summary(name), "", *self._detail_lines(), *self._build_up_lines()])

    def _build_up_lines(self, plain=True, paint=None):
        """The build-up table after a blank line. Too wide for `WIDTH`, its columns close up, then the peak dates are
        given to the day, and only if it is still too wide is the class cut."""
        if not self.accumulation:
            return []
        paint = paint or (lambda text, part, tone: text)
        heading = ["Spectra", "Last MJD", "Class", "Redshift", "Peak MJD (days)", "P(Ia)"]
        for decimals in (1, 0):
            rows = [heading, *(self._build_up_row(step, decimals) for step in self.accumulation)]
            found = [[_ascii(cell) if plain else cell for cell in row] for row in rows]
            widths = [max(len(row[k]) for row in found) for k in range(len(heading))]
            gap = 2 if INDENT + sum(widths) + 2 * (len(widths) - 1) <= WIDTH else 1
            over = INDENT + sum(widths) + gap * (len(widths) - 1) - WIDTH
            if over <= 0:
                break
        if over > 0:  # still too wide: the class name cut to fit
            widths[2] = max(len(heading[2]), widths[2] - over)
            for row in found[1:]:
                row[2] = row[2] if len(row[2]) <= widths[2] else row[2][: widths[2] - 3] + "..."
        head = "How it built up as the spectra arrived"
        lines = ["", head if plain else paint(head, "head", "")]
        for n, row in enumerate(found):
            line = " " * INDENT + (" " * gap).join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip()
            lines.append(paint(line.upper() if n == 0 and not plain else line, "label" if n == 0 else "row", ""))
        return lines

    @staticmethod
    def _build_up_row(step, decimals=1):
        """One row of the build-up table, its peak date to ``decimals`` decimals of a day (`_uncertain`)."""
        redshift = " ".join(_uncertain(step["redshift"], step["redshift_err_high"], step["redshift_err_low"]))
        peak = "–"
        if step["peak_mjd"] is not None and np.isfinite(step["peak_mjd"]):
            errors = step["peak_mjd_err_high"], step["peak_mjd_err_low"]
            peak = " ".join(_uncertain(step["peak_mjd"], *errors, most=decimals))
        top = f"{_name(step['top_class'])} {_percent(step['top_probability'])}"
        return [str(step["spectra"]), f"{step['last_mjd']:.2f}", top, redshift, peak, _percent(step["p_ia"])]

    def _summary_rows(self):
        """The summary's rows: Class, Redshift, Peak date, Confidence with group and warnings, Data, Given, Notes."""
        ranked = [(label, p) for n, (label, p) in enumerate(self._ranked()[:3]) if n == 0 or p >= 0.01]
        (top, p), others = ranked[0], ranked[1:]
        rows = [
            _Row(
                "Class",
                _name(top),
                " · ".join([_percent(p), *(f"{_name(label)} {_percent(q)}" for label, q in others)]),
            ),
            _Row("Redshift", " ".join(self._redshift())),
            self._peak_row(),
            _Row("Confidence", self.class_confidence.capitalize(), self._against(), self.class_confidence),
        ]
        rows += [_Row("", "", warning, "warning") for warning in self.warnings]
        group, level = self.group_confidence, self.class_confidence
        if group in LEVELS and level in LEVELS and LEVELS.index(group) > LEVELS.index(level):
            rows.append(_Row("Group", group.capitalize(), f"{self.group} as a whole", group))
        rows.append(_Row("Data", *self._spectra()))
        given = self._given()
        rows += [_Row("Given", "; ".join(given), tone="quiet")] if given else []
        return rows + [_Row("" if n else "Notes", note, "", "note") for n, note in enumerate(self._notes())]

    def _given(self):
        """What was given besides the spectra, as the summary's Given line says it."""
        found, given = [], self.given or {}
        classes = given.get("classes")
        if classes:
            found.append(f"class{'es' if len(classes) > 1 else ''} {', '.join(map(_name, classes))}")
        low, high = (
            None if end is None or not np.isfinite(end) else end
            for end in given.get("redshift_range") or self.redshift_range or (None, None)
        )
        if low is not None and high is not None:
            found.append(f"z {_exact(low)} – {_exact(high)}")
        elif low is not None or high is not None:
            found.append(f"z ≥ {_exact(low)}" if low is not None else f"z ≤ {_exact(high)}")
        if given.get("host_redshift"):
            value, error = given["host_redshift"]
            found.append("host z " + " ".join(_uncertain(value, error, error, most=3)))
        if given.get("peak_mjd"):
            value, error = given["peak_mjd"]
            found.append("peak date MJD " + " ".join(_date(value, error, error)))
        start, end, best, drop = ((self.selection or {}).get(name) for name in ("start", "end", "best", "drop"))
        if drop:
            found.append(f"without spectr{'a' if len(drop) > 1 else 'um'} {', '.join(map(str, drop))}")
        if start is not None or end is not None:
            found.append(
                f"spectra from MJD {_exact(start)} to {_exact(end)}"
                if None not in (start, end)
                else f"spectra from MJD {_exact(start)} on"
                if end is None
                else f"spectra up to MJD {_exact(end)}"
            )
        kept = (self.selection or {}).get("positions")
        if best is not None and kept is not None and len(kept) < best:
            found.append(f"all {len(kept)} spectr{'a' if len(kept) > 1 else 'um'} (fewer than {best})")
        elif best is not None:
            found.append("the best spectrum by S/N" if best == 1 else f"the {best} best spectra by S/N")
        if given.get("max_spectra"):
            found.append(f"first {given['max_spectra']} spectra")
        return found

    @property
    def spectra_given(self) -> int:
        """How many spectra were given, before any choice by date (`selection`)."""
        return (self.selection or {}).get("spectra_given", len(self.spectra_used) + len(self.spectra_dropped))

    def _redshift(self):
        return _uncertain(self.redshift, self.redshift_err_high, self.redshift_err_low, most=3)

    def _peak(self):
        """The peak date and its range in days, or not measured and why."""
        if self.peak_mjd is None:
            return "not measured", self._unmeasured_peak()
        date, spread = _date(self.peak_mjd, self.peak_mjd_err_high, self.peak_mjd_err_low)
        return f"MJD {date}", spread

    def _peak_row(self):
        peak = self._peak()
        return _Row("Peak date", *peak) if self.peak_mjd is None else _Row("Peak date", " ".join(peak))

    def _unmeasured_peak(self):
        if self.flags.get("fit_failed"):
            return "joint fit failed"
        if "peak date" in self.derived_failures:
            return self.derived_failures["peak date"]
        return "" if self.derived_class is None else f"no template for {_name(self.derived_class)}"

    def _against(self):
        """What the class confidence was read against."""
        best, following = self.best_match[0], self.next_best_class
        if following is None:
            return "only class allowed"
        if self.class_confidence == "not assessed" and self.flags.get("few_classes_trained"):
            return FEW_CLASSES
        if best != self.top_class:
            return f"best match {_name(best)}, next best {_name(following)}"
        return f"next best {_name(following)}"

    def _spectra(self):
        """The Data row: the spectra used, of how many observed when not all, the days they span and their S/N per
        100 Å."""
        count = len(self.spectra_used)
        context = []
        if count > 1:
            days = f"{self.days_observed:.0f}"
            context.append(
                f"over {days} day{'s' if days != '1' else ''}" if self.days_observed >= 1.0 else "on one night"
            )
        if np.isfinite(self.snr_per_100A):
            context.append(f"S/N {max(self.snr_per_100A, 0.0):.1f} per 100 Å")
        if self.spectra_given > count:
            return f"{count} of {self.spectra_given} observed spectra", " · ".join(context)
        return f"{count} spectr{'a' if count != 1 else 'um'}", " · ".join(context)

    def _notes(self):
        """The notes, in `NOTE_ORDER`."""
        trained = ", ".join(_name(label) for label in self.trained_classes)
        host = (self.given or {}).get("host_redshift")
        texts = {
            "fit_failed": "joint fit failed",
            "time_series_failed": "time-series network failed",
            "derived_failed": "not measured after an error: "
            + (", ".join(self.derived_failures) or "a derived output"),
            "errors_mismatch": "the stated errors do not match the scatter in the spectra",
            "low_coverage": "the spectra cover too little of the prism's range",
            "poor_match": "poor match to the best template",
            "peak_unreliable": PEAK_NOTES.get(self.peak_unreliable_reason, "peak date unreliable"),
            "dusty": f"dusty: E(B−V) {' '.join(_uncertain(self.ebv, self.ebv_err_high, self.ebv_err_low, most=2))}"
            if self.flags.get("dusty")
            else None,
            "few_classes_trained": f"only {trained} trained here; P(Ia) is against these alone"
            if trained
            else "no class trained here",
            "host_redshift_overruled": f"host redshift {host[0]:.3f} overruled by the spectra"
            if host
            else "host redshift overruled by the spectra",
        }
        return [texts[code] for code in NOTE_ORDER if self.flags.get(code)]

    def _details(self):
        """The report block's heading and rows: the derived outputs that apply to the class, or why not measured."""
        if self.derived_class is None:
            return "Report: no derived outputs" + (", the joint fit failed" if self.flags.get("fit_failed") else ""), []
        head = f"Report: {_name(self.derived_class)} at z {self.derived_redshift:.2f}"
        rows = [self._peak_row()]
        if self.sn_ia_status == "measured":
            stretch = _uncertain(self.sn_ia_x1, self.sn_ia_x1_err_high, self.sn_ia_x1_err_low, most=2)
            colour = _uncertain(self.sn_ia_c, self.sn_ia_c_err_high, self.sn_ia_c_err_low, most=3)
            rows += [_Row("Stretch", " ".join(stretch)), _Row("Colour", " ".join(colour))]
        elif _applies(self.sn_ia_status):
            rows.append(_Row("Stretch/colour", *_why(self.sn_ia_status)))
        dusty = [f"dusty: P(> 0.1) {_percent(self.p_dusty)}"] if self.flags.get("dusty") else []
        if self.ebv_status != "measured":
            if _applies(self.ebv_status):
                rows.append(_Row("Host dust", *_why(self.ebv_status, self.derived_class)))
        elif self.ebv_upper_limit:
            limit = f"E(B−V) < {self.ebv + self.ebv_err_high:.2f}"
            rows.append(_Row("Host dust", limit, "most probable: no dust"))
            rows += [_Row("", "", item) for item in dusty]
        else:
            dust = "E(B−V) " + " ".join(_uncertain(self.ebv, self.ebv_err_high, self.ebv_err_low, most=2))
            rows.append(_Row("Host dust", dust, " · ".join(dusty)))
        named = [name for name, _ in self.closest_templates if not re.fullmatch(r".+ template \d+", name)]
        if self.derived_class != "Ia" and named:  # an SN Ia's templates are its stretch and colour, given above
            rows.append(_Row("Closest known", ", ".join(named)))
        if self.match_quality in ("good", "poor") or _applies(self.match_quality):
            rows.append(_Row("Match quality", *self._match_quality()))
        return head, rows

    def _match_quality(self):
        """The match quality, with the part that fits worse and its p-value beside a poor one."""
        if self.match_quality not in ("good", "poor") or self.match_quality_p is None:
            return _why(self.match_quality, self.derived_class)
        if self.match_quality == "good":
            return "good", ""
        p = "p < 0.001" if self.match_quality_p < 0.001 else f"p {self.match_quality_p:.2g}"
        return "poor", " · ".join(filter(None, [self.match_quality_part, p]))

    def _phases(self):
        """The spectrum table's heading and rows, number in the input (from 1), date and phase in time order, and the
        range every phase shares, the peak date's in rest-frame days."""
        heading = ("Spectrum", "Observed (MJD)", "Phase (rest-frame days from the peak)")
        dates = [(str(n + 1), f"{mjd:.2f}") for n, mjd in zip(self.spectra_used, self.spectrum_mjd)]
        if self.phase is None:
            return heading[:2], dates, ""
        found = [
            _uncertain(phase, high, low, most=1, signed=True) if np.isfinite([phase, high, low]).all() else ("–", "")
            for phase, high, low in zip(self.phase, self.phase_err_high, self.phase_err_low)
        ]
        width = max(len(value) for value, _ in found)
        rows = [(*date, f"{value:>{width}}") for date, (value, _) in zip(dates, found)]
        return heading, rows, next((spread for _, spread in found if spread), "")

    def _detail_lines(self, plain=True, paint=None):
        """The report block as lines: heading, derived outputs, spectrum table and the phases' shared range."""
        paint = paint or (lambda text, part, tone: text)
        head, rows = self._details()
        lines = textwrap.wrap(_ascii(head), WIDTH, break_on_hyphens=False) if plain else [paint(head, "head", "")]
        lines += _render(rows, plain, paint) + [""]
        heading, table, spread = self._phases()
        for n, row in enumerate([heading, *table]):
            cells = [_ascii(cell) if plain else cell.upper() if n == 0 else cell for cell in row]
            line = " " * INDENT + "".join(f"{cell:<{(10, 16)[k]}}" if k < 2 else cell for k, cell in enumerate(cells))
            lines.append(paint(line.rstrip(), "label" if n == 0 else "row", ""))
        if spread:
            note = f"Each phase is uncertain by {spread} days, from the peak date."
            note = _ascii(note) if plain else note
            lines += [" " * INDENT + paint(part, "context", "") for part in textwrap.wrap(note, WIDTH - INDENT)]
        return lines

    def plot(self, path: str | os.PathLike | None = None, name: str | None = None):
        """Draw the result's figure.

        Parameters
        ----------
        path : str or path-like, optional
            A file to save the figure to, such as ``result.png``.
        name : str, optional
            A title for the figure.

        Returns
        -------
        matplotlib.figure.Figure
        """
        from .plot import figure

        drawn = figure(self, name)
        if path is not None:
            drawn.savefig(path, dpi=200, bbox_inches="tight")
        return drawn

    def _ranked(self):
        return sorted(self.class_probabilities.items(), key=lambda item: item[1], reverse=True)

    @property
    def top_class(self) -> str:
        """The most likely class."""
        return self._ranked()[0][0]

    @property
    def top_probability(self) -> float:
        """The probability of the most likely class."""
        return self._ranked()[0][1]

    @property
    def second_class(self) -> str | None:
        """The second most likely class; None if no other class has any probability."""
        name, probability = self._ranked()[1]
        return name if probability > 0.0 else None

    @property
    def second_probability(self) -> float | None:
        """The probability of the second most likely class; None if there is none."""
        probability = self._ranked()[1][1]
        return probability if probability > 0.0 else None

    @property
    def status(self) -> str:
        """``ok``, or ``time_series_only`` or ``fit_only`` when the joint spectral fit or the time-series network
        failed."""
        if self.flags.get("fit_failed"):
            return "time_series_only"
        return "fit_only" if self.flags.get("time_series_failed") else "ok"

    def redshift_given(self, name: str) -> Redshift:
        """Return the redshift if the transient is of class ``name``: main peak, its errors (the distances to the ends
        of the central 68% interval) and posterior, NaN if the class has no probability at any redshift."""
        classes = list(self.class_probabilities)
        if name not in classes:
            raise ValueError(f"unknown class {name!r}; the classes are {', '.join(classes)}")
        posterior = np.asarray(self.class_redshift_posterior[classes.index(name)], dtype=np.float64)
        if not np.isfinite(posterior).all():
            return Redshift(np.nan, np.nan, np.nan, posterior)
        redshift = self.class_redshifts[name]
        low, high = central_interval(self.redshift_grid, posterior, 0.68, self.redshift_range)
        return Redshift(redshift, high - redshift, redshift - low, posterior)

    def to_dict(self) -> dict:
        """Return the result as a dict `json.dumps` can write, without the probability map; NaN and infinities are
        None."""
        ia = self.redshift_given("Ia")
        found = {item.name: getattr(self, item.name) for item in fields(self) if item.name != "log_evidence"}
        summary = {
            "top_class": self.top_class,
            "top_probability": self.top_probability,
            "second_class": self.second_class,
            "second_probability": self.second_probability,
        }
        return _json_safe(
            summary
            | found
            | {
                "redshift_peaks": [{"redshift": z, "probability": p} for z, p in self.redshift_peaks],
                "best_match": {"class": self.best_match[0], "redshift": self.best_match[1]},
                "redshift_ia": ia.redshift,
                "redshift_ia_err_high": ia.redshift_err_high,
                "redshift_ia_err_low": ia.redshift_err_low,
                "class_redshift_posterior": dict(zip(self.class_probabilities, self.class_redshift_posterior)),
                "spectra_dropped": {str(index): reason for index, reason in self.spectra_dropped.items()},
                "closest_templates": [{"name": name, "weight": weight} for name, weight in self.closest_templates],
            }
        )


@dataclass
class _Outcome:
    """One object of a batch: its result or failure, its input's fingerprint, the MJD of its last spectrum used, and
    what classifying it took (None where not measured)."""

    result: "Classification | str"
    input_fingerprint: str | None = None
    last_mjd_used: float | None = None
    seconds: float | None = None
    cpu_seconds: float | None = None
    peak_memory_mb: float | None = None
    gpu_peak_memory_mb: float | None = None


def _json_safe(value):
    """``value`` as JSON holds it: NaN and infinities as None, numpy values and tuples as Python's."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, np.ndarray) and value.ndim == 0:
        return _json_safe(value.item())
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    return value


REQUIRED = ("object_id", "mjd", "wavelength", "flux", "error")
OPTIONAL = ("spectrum_id", "mask", *KNOWN)
WAVELENGTH_UNITS = {"angstrom": 1.0, "nm": 10.0, "micron": 1e4}
FLUX_DENSITIES = ("f_lambda", "f_nu")
SPEED_OF_LIGHT = 2.99792458e18  # Å/s
FINGERPRINT_FORMAT = b"strider-input-1"


def load_example(batch: bool = False) -> "Transient | dict[str, Transient]":
    """Return the bundled example: a simulated SN Ia at redshift 0.87 with eleven spectra. With ``batch=True``, return
    it and two more simulated transients, by name."""
    objects = read_spectra(EXAMPLE)
    return objects if batch else objects["sn_ia"]


def read_spectra(
    path: str | os.PathLike,
    columns: dict[str, str] | None = None,
    wavelength_unit: str = "angstrom",
    flux_density: str = "f_lambda",
) -> dict[str, Transient]:
    """Read a table of spectra, its rows in any order, as transients by object id. The arguments are as for
    `iter_spectra`, which reads a large table one transient at a time.

    Raises
    ------
    ValueError
        If a column is missing, a row has no object id, a spectrum has no MJD, or an object's rows disagree.
    """
    table = _SpectraTable(path, columns, wavelength_unit, flux_density)
    pieces = {}
    for key, piece in table.pieces():
        pieces.setdefault(key, []).append(piece)
    objects = {}
    for key, parts in pieces.items():
        try:
            objects[key] = table.transient(parts)
        except ValueError as error:
            raise ValueError(f"{path}: object {key}: {error}") from None
    return objects


def iter_spectra(
    path: str | os.PathLike,
    columns: dict[str, str] | None = None,
    wavelength_unit: str = "angstrom",
    flux_density: str = "f_lambda",
) -> Iterator[tuple[str, "Transient | str"]]:
    """Read a table of spectra one transient at a time, so that a table of any size can be classified.

    Parameters
    ----------
    path : str or path-like
        A parquet file with one row per spectrum (``wavelength``, ``flux`` and ``error`` as lists) or one row per
        pixel; docs/usage.rst gives its columns. Each object's rows must be together.
    columns : dict of str to str, optional
        The file's name for any of STRIDER's columns, such as ``{"object_id": "SNID", "error": "flux_error"}``.
    wavelength_unit : str
        ``angstrom``, ``nm`` or ``micron``.
    flux_density : str
        ``f_lambda`` or ``f_nu``, in any units; ``f_nu`` is converted to ``f_lambda``.

    Yields
    ------
    tuple of str and (strider.Transient or str)
        Each object id and its transient, or the reason it cannot be read.

    Raises
    ------
    ValueError
        If a column is missing, a row has no object id, or an object's rows are not together.
    """
    table = _SpectraTable(path, columns, wavelength_unit, flux_density)
    table.check_grouped()  # before any object is read, so none is classified from part of its rows
    current, parts, done = None, [], set()
    for key, piece in table.pieces():
        if key == current:
            parts.append(piece)
            continue
        if current is not None:
            yield current, table.transient_or_reason(parts)
        if key in done:
            raise ValueError(
                f"{path}: the rows of object {key} are not together; sort the table by object id, or read it with "
                "read_spectra, which holds the whole table"
            )
        done.add(key)
        current, parts = key, [piece]
    if current is not None:
        yield current, table.transient_or_reason(parts)


class _SpectraTable:
    """A table of spectra, its columns, layout and units checked once, read as pieces of one object each."""

    batch_rows = {"spectra": 256, "pixels": 65536}  # rows read at a time

    def __init__(self, path, columns, wavelength_unit, flux_density):
        import pyarrow.parquet as pq

        if wavelength_unit not in WAVELENGTH_UNITS:
            raise ValueError(f"wavelength_unit must be one of {', '.join(WAVELENGTH_UNITS)}, not {wavelength_unit!r}")
        if flux_density not in FLUX_DENSITIES:
            raise ValueError(f"flux_density must be one of {', '.join(FLUX_DENSITIES)}, not {flux_density!r}")
        self.path, self.file = path, pq.ParquetFile(path)
        self.wavelength_unit, self.flux_density = wavelength_unit, flux_density
        self.columns = self._found(columns or {})
        self.layout = self._layout()

    def _found(self, columns):
        """The file's column for each of STRIDER's names it has: from ``columns``, or else the name itself."""
        import pyarrow as pa

        names = (*REQUIRED, *OPTIONAL)
        unknown = [name for name in columns if name not in names]
        if unknown:
            raise ValueError(f"cannot map {', '.join(unknown)}: STRIDER's column names are {', '.join(names)}")
        present = set(self.file.schema_arrow.names)
        absent = [f"{name}={column}" for name, column in columns.items() if column not in present]
        if absent:
            raise ValueError(f"{self.path} has no column for {', '.join(absent)}")
        empty = {field.name for field in self.file.schema_arrow if pa.types.is_null(field.type)}
        found = {name: columns.get(name, name) for name in names}
        found = {
            name: column
            for name, column in found.items()
            if column in present and not (name in OPTIONAL and column in empty)  # an empty column is no column
        }
        shared = sorted({column for column in found.values() if list(found.values()).count(column) > 1})
        if shared:
            raise ValueError(f"{self.path}: the column(s) {', '.join(shared)} are given for two of STRIDER's names")
        missing = [name for name in REQUIRED if name not in found]
        if missing:
            raise ValueError(
                f"{self.path} is missing the column(s) {', '.join(missing)}. A table of spectra needs one row per "
                f"spectrum, with the columns {', '.join(REQUIRED)}, and optionally {', '.join(OPTIONAL)}; other names "
                "for them can be given with --columns (columns= in Python)"
            )
        return found

    def _layout(self):
        """``spectra`` if the spectra are lists, one row per spectrum, or ``pixels`` if they are numbers."""
        schema = self.file.schema_arrow
        spectra = [name for name in ("wavelength", "flux", "error", "mask") if name in self.columns]
        listed = [_is_list(schema.field(self.columns[name]).type) for name in spectra]
        if all(listed):
            return "spectra"
        if not any(listed):
            return "pixels"
        raise ValueError(
            f"{self.path}: {', '.join(spectra)} must all be lists (one row per spectrum) or all numbers (one row per "
            "pixel)"
        )

    def check_grouped(self):
        """Raise if an object's rows are not together, reading only the object id column."""
        seen, last = set(), None
        for batch in self.file.iter_batches(batch_size=1 << 20, columns=[self.columns["object_id"]]):
            for key in batch.column(0).to_pylist():
                key = None if key is None else str(key)
                if key == last or key is None or key == "":
                    continue
                if key in seen:
                    raise ValueError(
                        f"{self.path}: the rows of object {key} are not together; sort the table by object id, or "
                        "read it with read_spectra, which holds the whole table"
                    )
                seen.add(key)
                last = key

    def pieces(self):
        """Each run of rows of one object, in table order, as the object id and its columns by STRIDER's name."""
        start, rows = 0, self.batch_rows[self.layout]
        for batch in self.file.iter_batches(batch_size=rows, columns=list(self.columns.values())):
            keys = batch.column(self.columns["object_id"]).to_pylist()
            empty = [n for n, key in enumerate(keys) if key is None or str(key) == ""]
            if empty:
                raise ValueError(
                    f"{self.path}: row {start + empty[0]} has no object_id; give every row its object's id"
                )
            keys = np.array([str(key) for key in keys], dtype=object)
            values = {
                name: _ids(batch.column(column)) if name == "spectrum_id" else _values(batch.column(column))
                for name, column in self.columns.items()
                if name != "object_id"
            }
            edges = [0, *(np.flatnonzero(keys[1:] != keys[:-1]) + 1), len(keys)]
            for first, last in zip(edges[:-1], edges[1:]):
                yield keys[first], {name: column[first:last] for name, column in values.items()}
            start += len(keys)

    def transient_or_reason(self, parts):
        """The transient the pieces of one object make, or the reason they make none."""
        try:
            return self.transient(parts)
        except ValueError as error:
            return str(error)

    def transient(self, parts):
        """The transient the pieces of one object make, its units converted; ValueError if its rows disagree."""
        joined = {name: _joined([part[name] for part in parts]) for name in parts[0]}
        host = []
        for name in KNOWN:
            values = _number_column(joined.get(name, [np.nan]), name)
            if np.isinf(values).any():
                raise ValueError(f"its {name} is infinite; give a finite value, or leave it empty")
            given = np.unique(values[np.isfinite(values)])
            if len(given) > 1 or (len(given) and not np.isfinite(values).all()):
                raise ValueError(f"its {name} differs between rows; give the same {name} on every row of an object")
            host.append(float(given[0]) if len(given) else None)
        if self.layout == "pixels":
            wavelength, flux, error = self._converted(joined["wavelength"], joined["flux"], joined["error"])
            spectra = {"wavelength": wavelength, "flux": flux, "error": error}
            others = {name: joined[name] for name in ("mjd", "mask", "spectrum_id") if name in joined}
            return Transient(Transient.from_table(spectra | others).spectra, *host)
        found = []
        for row, date in enumerate(joined["mjd"]):
            if not np.isfinite(date):
                raise ValueError("a spectrum has no finite mjd; give every row its MJD")
            spectra = [joined[name][row] for name in ("wavelength", "flux", "error")]
            mask = joined["mask"][row] if "mask" in joined else None
            if any(values is None for values in spectra):
                raise ValueError(f"the spectrum at MJD {date} has no wavelength, flux or error")
            if len({len(values) for values in spectra + ([] if mask is None else [mask])}) > 1:
                raise ValueError(f"the spectrum at MJD {date} has wavelength, flux, error or mask of different lengths")
            found.append(Spectrum(*self._converted(*spectra), float(date), None if mask is None else mask.astype(bool)))
        return Transient(found, *host)

    def _converted(self, wavelength, flux, error):
        """Wavelength in Å, and flux and error per unit wavelength."""
        return _converted(wavelength, flux, error, self.wavelength_unit, self.flux_density)


def _converted(wavelength, flux, error, wavelength_unit="angstrom", flux_density="f_lambda"):
    """Wavelength in Å, and flux and error per unit wavelength, from numbers in the units given."""
    wavelength = _checked_wavelength(np.asarray(wavelength, dtype=np.float64) * WAVELENGTH_UNITS[wavelength_unit])
    flux, error = np.asarray(flux, dtype=np.float64), np.asarray(error, dtype=np.float64)
    if flux_density == "f_nu":
        factor = SPEED_OF_LIGHT / wavelength**2
        flux, error = flux * factor, error * factor
    return wavelength, flux, error


def _joined(pieces):
    """The pieces of a column, one after another: numbers as one array, list rows as one list."""
    if isinstance(pieces[0], np.ndarray):
        return np.concatenate(pieces)
    return [row for piece in pieces for row in piece]


def _is_list(type_):
    import pyarrow as pa

    return pa.types.is_list(type_) or pa.types.is_large_list(type_) or pa.types.is_fixed_size_list(type_)


def _ids(column):
    """A column of ids as text, None where null or NaN, never through floating point, so large integers stay exact."""
    missing = lambda value: value is None or (isinstance(value, float) and np.isnan(value))  # noqa: E731
    return np.array([None if missing(value) else str(value) for value in column.to_pylist()], dtype=object)


def _values(column):
    """A parquet column as numpy: a list column as each row's array (None where null), a number column as float64
    (NaN where null), and any other column as Python objects."""
    import pyarrow as pa

    if _is_list(column.type):
        return _rows(column)
    if pa.types.is_floating(column.type) or pa.types.is_integer(column.type) or pa.types.is_null(column.type):
        return _floats(column.cast(pa.float64()).to_numpy(zero_copy_only=False))
    return np.array(column.to_pylist(), dtype=object)


def input_fingerprint(transient: Transient) -> str:
    """A code that identifies a transient's input exactly: the sha256 of a fixed byte layout, ``strider-input-1``, of
    each spectrum's date, wavelengths, fluxes, errors and mask in input order, the host redshift and any peak date."""
    hashed = hashlib.sha256(FINGERPRINT_FORMAT)
    for position, spectrum in enumerate(transient.spectra):
        hashed.update(b"V" + np.array(position, "<u8").tobytes() + np.array(spectrum.mjd, "<f8").tobytes())
        for values in (spectrum.wavelength, spectrum.flux, spectrum.error):
            values = np.ascontiguousarray(values, dtype="<f8")
            hashed.update(np.array(len(values), "<u8").tobytes() + values.tobytes())
        if spectrum.mask is None:
            hashed.update(b"M0")
        else:
            mask = np.ascontiguousarray(np.asarray(spectrum.mask, dtype=bool), dtype="u1")  # as the binning reads it
            hashed.update(b"M1" + np.array(len(mask), "<u8").tobytes() + mask.tobytes())
    for value in (transient.host_redshift, transient.host_redshift_error):
        hashed.update(np.array(np.nan if value is None else value, "<f8").tobytes())
    if transient.peak_mjd is not None or transient.peak_mjd_error is not None:  # added only when given
        for value in (transient.peak_mjd, transient.peak_mjd_error):
            hashed.update(b"P" + np.array(np.nan if value is None else value, "<f8").tobytes())
    return hashed.hexdigest()


def _rows(column):
    """Each row of a parquet list column as a numpy array (None where null), without Python lists."""
    if column.null_count == len(column):
        return [None] * len(column)
    if hasattr(column.type, "list_size"):  # a fixed-size list column
        import pyarrow as pa

        column = column.cast(pa.list_(column.type.value_type))
    values = column.values.to_numpy(zero_copy_only=False)
    offsets = column.offsets.to_numpy()
    nulls = column.is_null().to_numpy(zero_copy_only=False)
    return [None if null else values[start:stop] for start, stop, null in zip(offsets[:-1], offsets[1:], nulls)]


def read_transient(
    path: str | os.PathLike,
    columns: dict[str, str] | None = None,
    wavelength_unit: str = "angstrom",
    flux_density: str = "f_lambda",
) -> Transient:
    """Read one transient from a CSV or ECSV file with one row per pixel (columns as `Transient.from_table`, other
    arguments as `iter_spectra`). Reading ECSV needs astropy. ECSV columns with units are converted;
    ``wavelength_unit`` and ``flux_density`` give the units of the others, and must agree with any column's own."""
    path = Path(path)
    if wavelength_unit not in WAVELENGTH_UNITS:
        raise ValueError(f"wavelength_unit must be one of {', '.join(WAVELENGTH_UNITS)}, not {wavelength_unit!r}")
    if flux_density not in FLUX_DENSITIES:
        raise ValueError(f"flux_density must be one of {', '.join(FLUX_DENSITIES)}, not {flux_density!r}")
    if path.suffix.lower() == ".ecsv":
        try:
            from astropy.table import Table
        except ImportError:
            raise ImportError("reading ECSV files needs astropy: pip install astropy") from None
        table = Table.read(path, format="ascii.ecsv")
        found = {name: table[name] for name in table.colnames}
    elif path.suffix.lower() == ".csv":
        import pyarrow.csv

        table = pyarrow.csv.read_csv(path)
        found = {name: table[name].to_numpy() for name in table.column_names}
    else:
        raise ValueError(
            f"{path}: read_transient reads a .csv or .ecsv file; for many transients, use a parquet table "
            "of spectra (read_spectra)"
        )
    for name, column in (columns or {}).items():
        if name == "object_id":  # a file of one transient has no ids
            continue
        if name not in COLUMNS:
            raise ValueError(f"cannot map {name}: STRIDER's column names are {', '.join(COLUMNS)}")
        if column not in found:
            raise ValueError(f"{path} has no column for {name}={column}")
        found[name] = found.pop(column)
    if (wavelength_unit, flux_density) != ("angstrom", "f_lambda"):
        names = {str(name).strip().lower(): name for name in found}
        keys = [
            next((names[alias] for alias in COLUMNS[key] if alias in names), None)
            for key in ("wavelength", "flux", "error")
        ]
        if None not in keys:
            found |= dict(zip(keys, _units_given(*(found[key] for key in keys), wavelength_unit, flux_density)))
    return Transient.from_table(found)


def _units_given(wavelength, flux, error, wavelength_unit, flux_density):
    """The wavelength in Å and the flux and error, the options' units given to each column without a unit of its own;
    an option that disagrees with a column's own unit is refused. A flux with its own unit keeps it, for
    `Transient.from_table` to convert."""
    unit = getattr(wavelength, "unit", None)
    if unit is None:
        wavelength = _floats(wavelength) * WAVELENGTH_UNITS[wavelength_unit]
    else:
        from astropy import units

        if wavelength_unit != "angstrom" and not (
            unit.is_equivalent(units.AA)
            and np.isclose(units.Quantity(1.0, unit).to_value(units.AA), WAVELENGTH_UNITS[wavelength_unit])
        ):
            raise ValueError(
                f"the wavelength column is in {unit}, not the {wavelength_unit} that --wavelength-unit gives "
                "(wavelength_unit= in Python); leave the option out to use the column's own unit"
            )
        wavelength = units.Quantity(_floats(wavelength), unit).to_value(units.AA, units.spectral())
    unit = getattr(flux, "unit", None)
    if unit is None:
        flux, error = _floats(flux), _floats(error)
        if flux_density == "f_nu":
            factor = SPEED_OF_LIGHT / wavelength**2
            flux, error = flux * factor, error * factor
    elif flux_density == "f_nu":
        from astropy import units

        if not unit.is_equivalent(units.erg / units.s / units.cm**2 / units.Hz):
            raise ValueError(
                f"the flux column is in {unit}, not a flux per unit frequency as --flux-density f_nu gives "
                "(flux_density= in Python); leave the option out to use the column's own unit"
            )
    return wavelength, flux, error


def read_smdc(
    paths: list[str | os.PathLike],
    mjd: list[float],
    host_redshift: float | None = None,
    host_redshift_error: float | None = None,
) -> Transient:
    """Read one transient from SMDC spectrum files, one per spectrum, with the MJD of each. Reading them needs h5py.

    Each file holds a spectrum's wavelength in Å, flux and 1σ error as ``combined/data/lamb``, ``flam`` and ``func``.
    """
    try:
        import h5py
    except ImportError:
        raise ImportError("reading SMDC spectrum files needs h5py: pip install h5py") from None
    paths, mjd = list(paths), np.atleast_1d(np.asarray(mjd, dtype=np.float64))
    if len(paths) != len(mjd):
        raise ValueError(f"give one MJD for each file: there are {len(paths)} files and {len(mjd)} MJDs")
    spectra = []
    for path, date in zip(paths, mjd):
        with h5py.File(path, "r") as spectrum:
            names = ("combined/data/lamb", "combined/data/flam", "combined/data/func")
            absent = [name for name in names if name not in spectrum]
            if absent:
                raise ValueError(f"{path} has no {', '.join(absent)}; an SMDC spectrum file holds {', '.join(names)}")
            wavelength, flux, error = (np.asarray(spectrum[name], dtype=np.float64) for name in names)
            spectra.append(Spectrum(_checked_wavelength(wavelength), flux, error, float(date)))
    return Transient(spectra, host_redshift, host_redshift_error)


def write_spectra(objects: dict[str, Transient], path: str | os.PathLike) -> None:
    """Write transients, by object id, to a table of spectra that `read_spectra` can read."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = [
        {
            "object_id": key,
            "mjd": float(spectrum.mjd),
            "wavelength": np.asarray(spectrum.wavelength, dtype=np.float64).tolist(),
            "flux": np.asarray(spectrum.flux, dtype=np.float64).tolist(),
            "error": np.asarray(spectrum.error, dtype=np.float64).tolist(),
            "mask": None if spectrum.mask is None else np.asarray(spectrum.mask, dtype=bool).tolist(),
            **{name: getattr(transient, name) for name in KNOWN},
        }
        for key, transient in objects.items()
        for spectrum in transient.spectra
    ]
    # from_pylist takes its columns from the first row, so every row carries every key
    pq.write_table(pa.Table.from_pylist(rows), path)


def results_schema(model, summary: bool = False):
    """Return the pyarrow schema of ``model``'s results table, its metadata holding ``redshift_grid`` and
    ``redshift_cell_widths`` as JSON. A ``summary`` table, as CSV holds it, has no redshift posterior and gives
    lists as text."""
    import pyarrow as pa

    text = pa.string() if summary else pa.list_(pa.string())
    numbers = pa.string() if summary else pa.list_(pa.float64())

    def ranged(*names):
        return [(f"{name}{end}", pa.float64()) for name in names for end in ("", "_err_high", "_err_low")]

    fields = [
        ("object_id", pa.string()),
        ("top_class", pa.string()),
        ("top_probability", pa.float64()),
        ("second_class", pa.string()),
        ("second_probability", pa.float64()),
        ("p_ia", pa.float64()),
    ]
    fields += ranged("redshift", "redshift_ia")
    fields += [
        (name, pa.float64())
        for name in (
            "redshift_probability",
            "second_peak_redshift",
            "second_peak_probability",
            "top_class_redshift",
            "second_class_redshift",
        )
    ]
    fields += ranged("peak_mjd")
    fields += [
        ("class_confidence", pa.string()),
        ("confidence_gap", pa.float64()),
        ("best_match_class", pa.string()),
        ("best_match_redshift", pa.float64()),
        ("next_best_class", pa.string()),
        ("group", pa.string()),
        ("group_confidence", pa.string()),
        ("group_confidence_gap", pa.float64()),
        ("warnings", text),
        ("snr_per_100A", pa.float64()),
        ("days_observed", pa.float64()),
    ]
    fields += [(name, pa.bool_()) for name in FLAGS]
    fields += [
        ("derived_class", pa.string()),
        ("derived_redshift", pa.float64()),
        ("peak_unreliable_reason", pa.string()),
    ]
    fields += ranged("sn_ia_x1", "sn_ia_c") + [("sn_ia_status", pa.string())]
    fields += ranged("ebv") + [("ebv_upper_limit", pa.bool_()), ("p_dusty", pa.float64()), ("ebv_status", pa.string())]
    fields += [
        ("closest_templates", text),
        ("closest_template_weights", numbers),
        ("match_quality", pa.string()),
        ("match_quality_p", pa.float64()),
        ("match_quality_part", pa.string()),
        ("noise_scale", pa.float64()),
    ]
    fields += [(f"{kind}_{name}", pa.float64()) for kind in ("probability", "equal_prior") for name in model.classes]
    fields.append(("spectra_used", pa.string() if summary else pa.list_(pa.int64())))
    fields += [(name, numbers) for name in ("spectrum_mjd", "phase", "phase_err_high", "phase_err_low")]
    fields += [
        ("spectra_dropped", text),
        ("selection_start", pa.float64()),
        ("selection_end", pa.float64()),
        ("selection_best", pa.int64()),
        ("selection_drop", pa.string() if summary else pa.list_(pa.int64())),
        ("spectra_given", pa.int64()),
        ("given_classes", text),
        *((f"given_{name}", pa.float64()) for name in GIVEN_NUMBERS),
        *(
            (
                f"accumulation_{name}",
                text
                if name == "top_class"
                else pa.string()
                if summary
                else pa.list_(pa.int64() if name == "spectra" else pa.float64()),
            )
            for name in BUILD_UP
        ),
        ("failure", pa.string()),
        ("fit_failure", pa.string()),
        ("time_series_failure", pa.string()),
    ]
    fields += [(name, pa.string()) for name in ("model", "fingerprint", "package_sha256", "strider_version")]
    if not summary:
        fields.append(("redshift_posterior", pa.list_(pa.float64())))
    fields += [
        ("status", pa.string()),
        ("warning_codes", text),
        ("input_fingerprint", pa.string()),
        ("n_spectra_used", pa.int64()),
        ("last_mjd_used", pa.float64()),
        ("settings_fingerprint", pa.string()),
        ("seconds", pa.float64()),
        ("cpu_seconds", pa.float64()),
        ("peak_memory_mb", pa.float64()),
        ("gpu_peak_memory_mb", pa.float64()),
        ("schema_version", pa.int64()),
    ]
    grid = {"redshift_grid": model.redshift_grid, "redshift_cell_widths": model.widths}
    metadata = {key: json.dumps(np.asarray(values, float).tolist()) for key, values in grid.items()}
    return pa.schema(fields, metadata=metadata | {"schema_version": str(SCHEMA_VERSION)})


def results_table(
    results: dict[str, "Classification | str"], model, summary: bool = False, settings_fingerprint: str | None = None
):
    """Return a pyarrow table of results, one row per object; ``results`` maps each object id to its
    `strider.Classification` or failure. A ``summary`` table (`results_schema`) is the one a CSV file holds."""
    import pyarrow as pa

    from . import __version__

    def listed(values, name):
        if values is None:
            return None
        found = _json_safe(values)
        return LISTS[name].join("" if value is None else str(value) for value in found) if summary else list(values)

    def ranged(found, name, column=None):
        """A value and its errors, from ``found``'s fields ``name``, ``name_err_high`` and ``name_err_low``."""
        return {f"{column or name}{end}": getattr(found, f"{name}{end}") for end in ("", "_err_high", "_err_low")}

    rows = []
    for key, given in results.items():
        outcome = given if isinstance(given, _Outcome) else _Outcome(given)
        result = outcome.result
        row = {
            "object_id": str(key),
            "model": model.name,
            "fingerprint": model.fingerprint,
            "package_sha256": model.files_sha256,
            "strider_version": __version__,
        } | _run_fields(outcome, settings_fingerprint)
        if isinstance(result, str):
            rows.append(row | {"failure": result})
            continue
        second_peak = result.redshift_peaks[1] if len(result.redshift_peaks) > 1 else (None, None)
        names, weights = zip(*result.closest_templates) if result.closest_templates else ((), ())
        rows.append(
            row
            | {
                "top_class": result.top_class,
                "top_probability": result.top_probability,
                "second_class": result.second_class,
                "second_probability": result.second_probability,
                "p_ia": result.p_ia,
                **ranged(result, "redshift"),
                **ranged(result.redshift_given("Ia"), "redshift", "redshift_ia"),
                "redshift_probability": result.redshift_probability,
                "second_peak_redshift": second_peak[0],
                "second_peak_probability": second_peak[1],
                "top_class_redshift": result.class_redshifts[result.top_class],
                "second_class_redshift": result.class_redshifts.get(result.second_class),
                **ranged(result, "peak_mjd"),
                "class_confidence": result.class_confidence,
                "confidence_gap": result.confidence_gap,
                "best_match_class": result.best_match[0],
                "best_match_redshift": result.best_match[1],
                "next_best_class": result.next_best_class,
                "group": result.group,
                "group_confidence": result.group_confidence,
                "group_confidence_gap": result.group_confidence_gap,
                "warnings": listed(result.warnings, "warnings"),
                "snr_per_100A": result.snr_per_100A,
                "days_observed": result.days_observed,
                **{name: result.flags.get(name) for name in FLAGS},
                "derived_class": result.derived_class,
                "derived_redshift": result.derived_redshift,
                "peak_unreliable_reason": result.peak_unreliable_reason,
                **ranged(result, "sn_ia_x1"),
                **ranged(result, "sn_ia_c"),
                "sn_ia_status": result.sn_ia_status,
                **ranged(result, "ebv"),
                "ebv_upper_limit": result.ebv_upper_limit,
                "p_dusty": result.p_dusty,
                "ebv_status": result.ebv_status,
                "closest_templates": listed(names, "closest_templates"),
                "closest_template_weights": listed(weights, "closest_template_weights"),
                "match_quality": result.match_quality,
                "match_quality_p": result.match_quality_p,
                "match_quality_part": result.match_quality_part,
                "noise_scale": result.noise_scale,
                "spectra_used": listed(result.spectra_used, "spectra_used"),
                "spectrum_mjd": listed(result.spectrum_mjd, "spectrum_mjd"),
                "phase": listed(result.phase, "phase"),
                "phase_err_high": listed(result.phase_err_high, "phase_err_high"),
                "phase_err_low": listed(result.phase_err_low, "phase_err_low"),
                "spectra_dropped": listed(  # numbered from 1, as the report numbers the spectra
                    [f"spectrum {index + 1}: {reason}" for index, reason in result.spectra_dropped.items()],
                    "spectra_dropped",
                ),
                **{f"selection_{name}": (result.selection or {}).get(name) for name in ("start", "end", "best")},
                "selection_drop": listed((result.selection or {}).get("drop"), "selection_drop"),
                "spectra_given": result.spectra_given,
                "given_classes": listed((result.given or {}).get("classes"), "given_classes"),
                **{f"given_{name}": value for name, value in zip(GIVEN_NUMBERS, _given_numbers(result.given))},
                **{
                    f"accumulation_{name}": None
                    if result.accumulation is None
                    else listed([step[name] for step in result.accumulation], f"accumulation_{name}")
                    for name in BUILD_UP
                },
                "fit_failure": result.fit_failure,
                "time_series_failure": result.time_series_failure,
                "redshift_posterior": result.redshift_posterior,
                "warning_codes": listed(result.warning_codes, "warning_codes"),
            }
            | {f"probability_{name}": value for name, value in result.class_probabilities.items()}
            | {f"equal_prior_{name}": value for name, value in result.equal_prior_probabilities.items()}
        )
    schema = results_schema(model, summary)
    return pa.Table.from_pylist(
        [_json_safe({name: row.get(name) for name in schema.names}) for row in rows], schema=schema
    )


def _given_numbers(given):
    """The numbers of a result's ``given``, in the order of `GIVEN_NUMBERS`, None where not given."""
    given = given or {}
    pairs = (given.get(name) or (None, None) for name in ("redshift_range", "host_redshift", "peak_mjd"))
    return [value for pair in pairs for value in pair]


def _run_fields(outcome, settings_fingerprint=None):
    """The columns of a results row that say how its object was run."""
    result = outcome.result
    failed = isinstance(result, str)
    return {
        "status": "failed" if failed else result.status,
        "input_fingerprint": outcome.input_fingerprint,
        "n_spectra_used": None if failed else len(result.spectra_used),
        "last_mjd_used": outcome.last_mjd_used,
        "settings_fingerprint": settings_fingerprint,
        "seconds": outcome.seconds,
        "cpu_seconds": outcome.cpu_seconds,
        "peak_memory_mb": outcome.peak_memory_mb,
        "gpu_peak_memory_mb": outcome.gpu_peak_memory_mb,
        "schema_version": SCHEMA_VERSION,
    }


class ResultsFile:
    """A results file, written a batch at a time in the format its ending gives. A ``.parquet`` file is a run
    (`strider.runs.Parts`); ``saved`` holds the input fingerprint of each object its parts hold."""

    FORMATS = (".parquet", ".csv", ".json")

    def __init__(self, path: str | os.PathLike, model, record: dict | None = None, resume: bool = False):
        import pyarrow.csv

        from .runs import Parts, run_record

        self.path, self.model, self.format = Path(path), model, Path(path).suffix.lower()
        if self.format not in self.FORMATS:
            raise ValueError(f"cannot write results to {path}; give a file ending in {', '.join(self.FORMATS)}")
        if resume and self.format != ".parquet":
            raise ValueError(f"cannot resume {path}: only a .parquet output can resume")
        self.record = record or run_record(model)
        self.objects, self.saved = {}, {}
        if self.format == ".parquet":
            self.parts = Parts(self.path, results_schema(model), self.record, resume)
            self.saved = self.parts.saved
        elif self.format == ".csv":
            self.writer = pyarrow.csv.CSVWriter(self.path, results_schema(model, summary=True))

    def write(self, results: dict[str, "Classification | str"]) -> None:
        if self.format == ".json":
            from . import __version__

            for key, given in results.items():
                if str(key) in self.objects:
                    raise ValueError(f"two transients have the id {str(key)!r}; give each a distinct id")
                outcome = given if isinstance(given, _Outcome) else _Outcome(given)
                result = outcome.result
                found = (
                    {"failure": result, "model": self.model.name, "fingerprint": self.model.fingerprint}
                    if isinstance(result, str)
                    else result.to_dict()
                )
                self.objects[str(key)] = (
                    found
                    | {"strider_version": __version__, "package_sha256": self.model.files_sha256}
                    | _run_fields(outcome, self.record["settings_fingerprint"])
                )
        elif self.format == ".parquet":
            self.parts.write(
                results_table(results, self.model, settings_fingerprint=self.record["settings_fingerprint"])
            )
        else:
            self.writer.write_table(
                results_table(
                    results, self.model, summary=True, settings_fingerprint=self.record["settings_fingerprint"]
                )
            )

    def close(self, complete: bool = True, seen=None) -> None:
        """Finish the file. A ``.parquet`` run is joined only if ``complete``; otherwise its parts are kept."""
        if self.format == ".json":
            self.path.write_text(json.dumps(self.objects, indent=1, allow_nan=False) + "\n")
        elif self.format == ".parquet":
            if complete:
                self.parts.finish(seen)
            else:
                self.parts.close()
        else:
            self.writer.close()


def _classified(results):
    found = {key: result for key, result in results.items() if not isinstance(result, str)}
    if not found:
        raise ValueError("no transient was classified, so there is nothing to write")
    return found


class ProbabilityMapsFile:
    """The probability maps of transients, written to HDF5 a batch at a time. Writing it needs h5py.

    It holds ``log_evidence`` (transients, classes, redshifts) float32 (`Classification.log_evidence`),
    ``redshift_posterior`` (transients, redshifts), ``object_id``, ``classes``, ``redshift_grid``,
    ``redshift_cell_widths`` and ``log_survey_prior`` (classes, redshifts), the log survey prior in each cell.
    """

    def __init__(self, path: str | os.PathLike, model):
        try:
            import h5py
        except ImportError:
            raise ImportError("writing probability maps needs h5py: pip install h5py") from None
        shape = (len(model.classes), len(model.redshift_grid))
        self.file = h5py.File(path, "w")
        self.maps = self.file.create_dataset(
            "log_evidence", (0, *shape), np.float32, maxshape=(None, *shape), chunks=(1, *shape), compression="gzip"
        )
        cells = len(model.redshift_grid)
        self.redshifts = self.file.create_dataset(
            "redshift_posterior", (0, cells), np.float64, maxshape=(None, cells), chunks=(64, cells), compression="gzip"
        )
        self.ids = self.file.create_dataset("object_id", (0,), h5py.string_dtype(), maxshape=(None,))
        self.file["classes"] = np.array(model.classes, dtype=h5py.string_dtype())
        self.file["redshift_grid"], self.file["redshift_cell_widths"] = model.redshift_grid, model.widths
        self.file["log_survey_prior"] = model.prior["survey_mass"]
        self.file.attrs["model"], self.file.attrs["fingerprint"] = model.name, model.fingerprint

    def write(self, results: dict[str, "Classification | str"]) -> None:
        found = {str(key): result for key, result in results.items() if not isinstance(result, str)}
        start = len(self.ids)
        for dataset in (self.maps, self.redshifts, self.ids):
            dataset.resize(start + len(found), axis=0)
        for row, (key, result) in enumerate(found.items(), start):
            self.maps[row], self.ids[row] = result.log_evidence.astype(np.float32), key
            self.redshifts[row] = result.redshift_posterior
        self.file.flush()

    def close(self) -> None:
        self.file.close()


class RedshiftCurvesFile:
    """The redshift posteriors of transients as a qp ensemble of histograms on the redshift cells, with ``object_id``
    and ``redshift``, written when closed. Writing it needs qp (pip install qp-prob)."""

    FORMATS = (".hdf5", ".h5", ".hd5", ".hf5", ".fits")

    def __init__(self, path: str | os.PathLike, model):
        if Path(path).suffix.lower() not in self.FORMATS:
            raise ValueError(f"cannot write redshift curves to {path}; give a file ending in {', '.join(self.FORMATS)}")
        try:
            import qp  # noqa: F401
        except ImportError:
            raise ImportError("writing redshift curves needs qp: pip install qp-prob") from None
        self.path, self.model, self.ids, self.redshifts, self.densities = path, model, [], [], []

    def write(self, results: dict[str, "Classification | str"]) -> None:
        for key, result in results.items():
            if not isinstance(result, str):
                self.ids.append(str(key))
                self.redshifts.append(result.redshift)
                self.densities.append(result.redshift_posterior / self.model.widths)

    def close(self) -> None:
        """Write the file, if any transient was classified."""
        import qp

        from .posterior import _cell_edges

        if not self.ids:
            return
        ensemble = qp.Ensemble(
            qp.hist,
            data={"bins": _cell_edges(self.model.redshift_grid), "pdfs": np.stack(self.densities).astype(np.float64)},
        )
        ensemble.set_ancil({"object_id": np.array(self.ids), "redshift": np.array(self.redshifts)})
        ensemble.write_to(str(self.path))


def write_probability_maps(results: dict[str, "Classification | str"], path: str | os.PathLike, model) -> None:
    """Write the probability maps of the transients classified to an HDF5 file (`ProbabilityMapsFile`)."""
    _write(ProbabilityMapsFile(path, model), _classified(results))


def write_redshift_curves(results: dict[str, "Classification | str"], path: str | os.PathLike, model) -> None:
    """Write the redshift posteriors of the transients classified as a qp ensemble (`RedshiftCurvesFile`)."""
    _write(RedshiftCurvesFile(path, model), _classified(results))


def _write(output, results):
    try:
        output.write(results)
    finally:
        output.close()


def write_results(results: dict[str, "Classification | str"], path: str | os.PathLike, model) -> None:
    """Write results, by object id, to a ``.parquet``, ``.csv`` or ``.json`` file, the format set by its ending."""
    _write(ResultsFile(path, model), results)


def read_results(path: str | os.PathLike):
    """Read a results file into a pandas DataFrame. Reading it needs pandas.

    Parameters
    ----------
    path : str or path-like
        A ``.parquet``, ``.csv`` or ``.json`` results file (`write_results`, ``strider classify -o``), or a build-up
        file (`write_accumulation`).

    Returns
    -------
    pandas.DataFrame
        One row per transient (per transient and number of spectra for a build-up file), lists as lists and missing
        numbers as NaN. From a CSV file, missing text is an empty string and a missing list an empty list, and a column
        empty in every row is None throughout. A parquet file's ``attrs`` hold ``redshift_grid``,
        ``redshift_cell_widths`` and ``record``.
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("reading results into a table needs pandas: pip install pandas") from None
    path = Path(path)
    ending = path.suffix.lower()
    if ending == ".json":
        found = json.loads(path.read_text())
        if isinstance(found, list):  # rows, as of a build-up file (`write_accumulation`)
            return pd.DataFrame(found, columns=None if found else ["object_id", *BUILD_UP])
        return pd.DataFrame([{"object_id": key} | value for key, value in found.items()])
    if ending == ".csv":
        import pyarrow.csv

        import pyarrow as pa

        names = ("object_id", *LISTS)  # read as text, so ids keep leading zeros and one-item lists stay lists
        texts = pyarrow.csv.ConvertOptions(column_types={name: pa.string() for name in names})
        table = pyarrow.csv.read_csv(path, convert_options=texts).to_pandas()
        for name, separator in LISTS.items():
            if name in table:
                table[name] = table[name].map(
                    lambda text, name=name, separator=separator: _split(text, name, separator)
                )
        return table
    if ending != ".parquet":
        raise ValueError(f"cannot read results from {path}; give a .parquet, .csv or .json file")
    import pyarrow.parquet as pq

    from .runs import RECORD_KEY

    found = pq.read_table(path)
    table = found.to_pandas()
    for name in LISTS:
        if name in table:
            table[name] = table[name].map(lambda values: None if values is None else np.asarray(values).tolist())
    metadata = found.schema.metadata or {}
    table.attrs = {
        key: json.loads(metadata[key.encode()])
        for key in ("redshift_grid", "redshift_cell_widths")
        if key.encode() in metadata
    }
    if RECORD_KEY in metadata:
        table.attrs["record"] = json.loads(metadata[RECORD_KEY])
    return table


def _split(text, name, separator):
    """A CSV file's list (`LISTS`) back as a list, a missing number as NaN."""
    if not isinstance(text, str) or not text:
        return []
    items = text.split(separator)
    if separator == "; ":
        return items
    if name in ("spectra_used", "selection_drop", "accumulation_spectra"):
        return [int(item) for item in items]
    return [float(item) if item else np.nan for item in items]


def accumulation(steps: dict) -> list[dict]:
    """A result's build-up from `strider.Model.classify_first`: the `BUILD_UP` fields for each number of spectra."""
    rows = []
    for count, step in sorted(steps.items()):
        rows.append(
            _json_safe(
                {
                    "spectra": int(count),
                    "last_mjd": max(step.spectrum_mjd),
                    "top_class": step.top_class,
                    "top_probability": step.top_probability,
                    "p_ia": step.p_ia,
                    "redshift": step.redshift,
                    "redshift_err_high": step.redshift_err_high,
                    "redshift_err_low": step.redshift_err_low,
                    "peak_mjd": step.peak_mjd,
                    "peak_mjd_err_high": step.peak_mjd_err_high,
                    "peak_mjd_err_low": step.peak_mjd_err_low,
                }
            )
        )
    return rows


def write_accumulation(results: str | os.PathLike, path: str | os.PathLike) -> int:
    """Write the build-ups in a results file (``--accumulate``) to a ``.parquet``, ``.csv`` or ``.json`` file of their
    own, one row per transient and number of spectra, a batch at a time. Returns the number of rows written."""
    import pyarrow as pa
    import pyarrow.csv
    import pyarrow.parquet as pq

    path = Path(path)
    if path.suffix.lower() not in ResultsFile.FORMATS:
        raise ValueError(
            f"cannot write the build-ups to {path}; give a file ending in {', '.join(ResultsFile.FORMATS)}"
        )
    kinds = {"spectra": pa.int64(), "top_class": pa.string()}
    schema = pa.schema([("object_id", pa.string())] + [(name, kinds.get(name, pa.float64())) for name in BUILD_UP])
    if path.suffix.lower() == ".json":
        rows = [row for batch in _build_ups(Path(results)) for row in batch]
        path.write_text(json.dumps(_json_safe(rows), indent=1, allow_nan=False) + "\n")
        return len(rows)
    writer = (
        pq.ParquetWriter(path, schema) if path.suffix.lower() == ".parquet" else pyarrow.csv.CSVWriter(path, schema)
    )
    written = 0
    try:
        for rows in _build_ups(Path(results)):
            writer.write_table(pa.Table.from_pylist(rows, schema))
            written += len(rows)
    finally:
        writer.close()
    return written


def _build_ups(results):
    """The build-up rows in a results file, a batch at a time."""
    import pyarrow as pa
    import pyarrow.csv
    import pyarrow.parquet as pq

    def rows(found):
        return [
            {"object_id": str(key)} | {name: found[f"accumulation_{name}"][n][k] for name in BUILD_UP}
            for n, key in enumerate(found["object_id"])
            if found["accumulation_spectra"][n]
            for k in range(len(found["accumulation_spectra"][n]))
        ]

    columns = ["object_id", *(f"accumulation_{name}" for name in BUILD_UP)]
    ending = results.suffix.lower()
    if ending == ".json":
        found = json.loads(results.read_text())
        yield [
            {"object_id": key} | {name: step[name] for name in BUILD_UP}
            for key, value in found.items()
            for step in value.get("accumulation") or []
        ]
    elif ending == ".csv":
        texts = pyarrow.csv.ConvertOptions(column_types=dict.fromkeys(columns, pa.string()), include_columns=columns)
        for batch in pyarrow.csv.open_csv(results, convert_options=texts):
            found = batch.to_pydict()
            for name in columns[1:]:
                found[name] = [_split(text, name, LISTS[name]) for text in found[name]]
            yield rows(found)
    elif ending == ".parquet":
        for batch in pq.ParquetFile(results).iter_batches(batch_size=1024, columns=columns):
            yield rows(batch.to_pydict())
    else:
        raise ValueError(f"cannot read results from {results}; give a .parquet, .csv or .json file")
