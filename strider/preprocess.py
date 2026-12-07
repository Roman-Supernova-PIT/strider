"""Prepare a transient's prism spectra: rebin them onto the 70 wavelength bins (`rows`), which the joint spectral fit
reads as they are, read them as the time-series network was trained (`network_rows`), and measure the S/N per 100 Å
(`snr_per_100A`). See docs/usage.rst.

Each pixel goes wholly to the bin holding its centre (edges included below, excluded above). Bins are summed in
float64 and rounded to float32. Spectra are put in date order, ties by their content, so the input order does not
matter.
"""

import hashlib
import warnings
from dataclasses import dataclass, field

import numpy as np


__all__ = [
    "Rows",
    "NoLevelError",
    "rows",
    "series_rows",
    "network_rows",
    "transient_level",
    "fill_seed",
    "snr_per_100A",
    "spectrum_snr",
]

ROW_EDGES = np.geomspace(7600.0, 17800.0, 71)  # Å: the edges of the 70 wavelength bins, equal in ln λ
MINIMUM_PIXELS, MINIMUM_ROWS = 2, 20  # original pixels a bin needs, and bins a spectrum needs
LEVEL_RANGE = (10000.0, 16000.0)  # Å, where a spectrum's level and the S/N per 100 Å are measured
BAND_COVER = 0.9  # share of LEVEL_RANGE's width the spectra must cover for an S/N per 100 Å
VAST_ERROR, VAST_SNR = 10.0, 5.0  # a bin with an error over 10 times the profile and |flux| under 5 errors has no value


@dataclass
class Rows:
    """One transient's spectra on the 70 wavelength bins, in date order.

    mjd: (spectra,) float64 date of each spectrum used
    flux, error, wave: (spectra, 70) float32 flux, error and inverse-variance mean wavelength, NaN where a bin is empty
    used: the input index of each spectrum used
    seed: the seed of the noise in the empty bins (`fill_seed`)
    dropped: why each spectrum left out was dropped, by input index
    snr_per_100A: the S/N per 100 Å of the spectra used, combined
    """

    mjd: np.ndarray
    flux: np.ndarray
    error: np.ndarray
    wave: np.ndarray
    used: np.ndarray
    seed: int
    dropped: dict[int, str] = field(default_factory=dict)
    snr_per_100A: float = np.nan


class NoLevelError(ValueError):
    """No spectrum has a bin from 1.0 to 1.6 µm with a positive error, so the transient's level (`transient_level`) is
    unknown: the time-series network cannot read it, though the joint fit can."""


def rows(wavelength, flux, error, mjd, mask=None):
    """Rebin one transient's spectra onto the 70 wavelength bins, as `Rows`.

    ``wavelength`` (Å), ``flux`` and ``error`` (1σ) hold one array per spectrum, each on its own grid, or one
    wavelength array for all; ``mask`` one array, or None, per spectrum, True to ignore. A bin needs 2 usable pixels
    and a spectrum 20 bins; ValueError if no spectrum is left.
    """
    if error is None:
        raise ValueError("flux errors are required; give the 1σ error of every pixel")
    mjd = np.atleast_1d(np.asarray(mjd, dtype=np.float64))
    if not len(mjd):
        raise ValueError("no spectrum given; wavelength, flux, error and mjd are empty")
    spectra = _spectra(wavelength, flux, error, mask, len(mjd))
    undated = np.flatnonzero(~np.isfinite(mjd))
    if len(undated):
        raise ValueError(f"spectrum {undated[0]} has MJD {mjd[undated[0]]}; give every spectrum a finite MJD")
    found, dropped = [], {}
    for index, (w, f, e, use) in enumerate(spectra):
        row = series_rows(w, f, e, use, ROW_EDGES, MINIMUM_PIXELS)
        if np.isfinite(row[0]).sum() < MINIMUM_ROWS:
            dropped[index] = f"fills fewer than {MINIMUM_ROWS} of the 70 wavelength bins from 7600 to 17800 Å"
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            ties = [_digest(np.rint(1000.0 * np.nan_to_num(part)).astype("<i8")) for part in (row[0] / row[1], row[2])]
        found.append((mjd[index], *ties, index, row))
    if not found:
        waves = np.concatenate([w[np.isfinite(w)] for w, *_ in spectra])
        unit = ""
        if len(waves) and (waves.max() < ROW_EDGES[0] or waves.min() > ROW_EDGES[-1]):
            unit = (
                f"; its wavelengths run from {waves.min():.4g} to {waves.max():.4g}, all outside that range: check "
                "their unit (--wavelength-unit, or wavelength_unit= in Python)"
            )
        raise ValueError(
            f"no spectrum fills {MINIMUM_ROWS} of the 70 wavelength bins from 7600 to 17800 Å"
            f"{unit or ' (are the pixels wider than the bins?)'}"
        )
    found.sort(key=lambda entry: entry[:3])
    used = [entry[3] for entry in found]
    dates = np.array([entry[0] for entry in found])
    flux_rows, error_rows, wave_rows = (np.stack([entry[4][n] for entry in found]) for n in range(3))
    return Rows(
        mjd=dates,
        flux=flux_rows.astype(np.float32),
        error=error_rows.astype(np.float32),
        wave=wave_rows.astype(np.float32),
        used=np.array(used),
        seed=fill_seed(dates, flux_rows, error_rows),
        dropped=dropped,
        snr_per_100A=snr_per_100A(*zip(*(spectra[i] for i in used))),
    )


def series_rows(wavelength, flux, error, use, edges, minimum_pixels=2):
    """One spectrum rebinned between ``edges`` (float64): each bin's inverse-variance mean flux, its error and mean
    wavelength, NaN where fewer than ``minimum_pixels`` usable pixels fall in it."""
    centres = len(edges) - 1
    f, e, w_eff = (np.full(centres, np.nan) for _ in range(3))
    ok = use & np.isfinite(wavelength) & np.isfinite(flux) & np.isfinite(error) & (error > 0)
    j = np.searchsorted(edges, wavelength, side="right") - 1
    ok &= (j >= 0) & (j < centres)
    for jj in np.unique(j[ok]):
        m = ok & (j == jj)
        if m.sum() < minimum_pixels:
            continue
        w = 1 / error[m] ** 2
        f[jj] = np.sum(w * flux[m]) / np.sum(w)
        e[jj] = 1 / np.sqrt(np.sum(w))
        w_eff[jj] = np.sum(w * wavelength[m]) / np.sum(w)
    return f, e, w_eff


def spectrum_snr(flux, error):
    """Each spectrum's S/N of its inverse-variance mean flux over the bins with a value, in float64."""
    flux, error = np.asarray(flux, dtype=np.float64), np.asarray(error, dtype=np.float64)
    ok = np.isfinite(flux) & np.isfinite(error) & (error > 0)
    w = np.where(ok, 1 / np.where(ok, error, 1.0) ** 2, 0.0)
    return (np.where(ok, flux, 0) * w).sum(1) / np.sqrt(np.maximum(w.sum(1), 1e-300))


def network_rows(rows, profile, factor=None):
    """The bins as the time-series network was trained on them, flux and error (spectra, 70) float64.

    The flux and errors are divided by ``factor``, by default the transient's level (`transient_level`), so any flux
    unit reads as the training's. Bins without a value, and those of vast error (`VAST_ERROR`, `VAST_SNR`), get noise
    at the ``profile``, seeded by the bins (`fill_seed`) or the spectrum's date, and every error is set to the profile.
    """
    profile = np.asarray(profile, dtype=np.float64)
    factor = transient_level(rows, profile) if factor is None else float(factor)
    flux, error = rows.flux.astype(np.float64) / factor, rows.error.astype(np.float64) / factor
    gap = ~(np.isfinite(flux) & np.isfinite(error) & (error > 0))
    noise = profile * np.random.default_rng(rows.seed).standard_normal(flux.shape)
    flux, error = np.where(gap, noise, flux), np.where(gap, profile, error)
    return _vast_rows_replaced(flux, error, rows.mjd, profile), np.broadcast_to(profile, flux.shape).copy()


def transient_level(rows, profile):
    """The transient's level: the median over spectra of each one's median error over the profile in `LEVEL_RANGE`.
    Raises `NoLevelError` if no bin is there."""
    band = (rows.wave >= LEVEL_RANGE[0]) & (rows.wave <= LEVEL_RANGE[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(band, rows.error.astype(np.float64) / profile, np.nan)
    ratio[~np.isfinite(ratio) | (ratio <= 0)] = np.nan
    with warnings.catch_warnings():  # a spectrum without a bin in the range has no level
        warnings.simplefilter("ignore", RuntimeWarning)
        level = np.nanmedian(np.nanmedian(ratio, 1))
    if not (np.isfinite(level) and level > 0):
        raise NoLevelError(
            "no spectrum has a wavelength bin from 1.0 to 1.6 µm with a positive error, so the transient's flux level "
            "is unknown"
        )
    return float(level)


def fill_seed(mjd, flux, error):
    """The seed of the noise in the bins without a value, from the bins (spectra, 70) in date order, in float64 as
    `rows` makes them before rounding: the 8-byte BLAKE2b digest, read little-endian, of rint(10⁶ (MJD − first MJD)),
    then rint(1000 flux / error) where a bin has a value and 0 elsewhere, each as little-endian int64, then which bins
    have a value as uint8."""
    flux, error = np.asarray(flux, dtype=np.float64), np.asarray(error, dtype=np.float64)
    measured = np.isfinite(flux) & np.isfinite(error) & (error > 0)
    dates = np.rint(1e6 * (np.asarray(mjd, dtype=np.float64) - mjd[0])).astype("<i8")
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(measured, flux / error, 0.0)
    snr = np.rint(1000.0 * ratio).astype("<i8")
    return _digest(dates.tobytes() + snr.tobytes() + measured.astype(np.uint8).tobytes())


def _vast_rows_replaced(flux, error, mjd, profile):
    """The flux with each bin of vast error and no significant flux replaced by noise at the profile, seeded by its
    spectrum's date in millionths of a day, modulo 2⁶⁴."""
    with np.errstate(invalid="ignore"):
        vast = np.isfinite(error) & (error > VAST_ERROR * profile) & ~(np.abs(np.nan_to_num(flux)) >= VAST_SNR * error)
    if not vast.any():
        return flux
    flux = flux.copy()
    for v in np.flatnonzero(vast.any(1)):
        seed = int(round(float(mjd[v]) * 1e6)) % 2**64
        noise = profile * np.random.default_rng(seed).standard_normal(len(profile))
        flux[v, vast[v]] = noise[vast[v]]
    return flux


def snr_per_100A(wavelength, flux, error, use):
    """The S/N per 100 Å over 1.0-1.6 µm of spectra combined, from their original pixels (one float64 array per
    spectrum; ``use`` False to leave a pixel out): the coadd's flux integrated over `LEVEL_RANGE`, over that
    integral's error and √60. NaN if the coadd, or the wavelength bins any of the spectra fill (`_band_cover`), cover
    less than `BAND_COVER` of the range."""
    if _band_cover(wavelength, flux, error, use) < BAND_COVER:
        return np.nan
    return _integrated(*_coadd(wavelength, flux, error, use))


def _band_cover(wavelength, flux, error, use):
    """The share of `LEVEL_RANGE`'s width, over the wavelength bins centred in it, that bins any of the spectra fill
    cover. Unlike the coadd's pixels, which reach halfway to their neighbours, it counts a run of missing pixels as a
    gap."""
    centre = np.sqrt(ROW_EDGES[1:] * ROW_EDGES[:-1])
    band = (centre >= LEVEL_RANGE[0]) & (centre <= LEVEL_RANGE[1])
    filled = np.zeros(len(centre), bool)
    for parts in zip(wavelength, flux, error, use):
        filled |= np.isfinite(series_rows(*parts, ROW_EDGES, MINIMUM_PIXELS)[0])
    width = np.diff(ROW_EDGES)
    return float(width[band & filled].sum() / width[band].sum())


def _coadd(wavelength, flux, error, use):
    """The inverse-variance coadd of spectra, in wavelength order: its pixels' wavelengths and edges, summed inverse
    variance and weighted flux, in units of the median error. It starts from the spectrum with the most pixels (edges
    halfway to the neighbours, the end ones mirrored); each other pixel joins the coadd pixel holding it or is added."""
    finite = [np.isfinite(w) for w in wavelength]
    good = [u & ok & np.isfinite(f) & np.isfinite(e) & (e > 0) for u, ok, f, e in zip(use, finite, flux, error)]
    unit = np.median(np.concatenate([e[g] for e, g in zip(error, good)]))
    centre, low, high, precision, weighted = (np.zeros(0) for _ in range(5))
    for k in np.argsort([-ok.sum() for ok in finite], kind="stable"):
        w, f, e = wavelength[k][good[k]], flux[k][good[k]], error[k][good[k]]
        at, held = np.full(len(w), -1), np.zeros(len(w), bool)
        if len(low):
            order = np.argsort(low, kind="stable")
            i = np.searchsorted(low[order], w, side="right") - 1
            at = np.where(i >= 0, order[np.maximum(i, 0)], -1)
            held = (at >= 0) & (w < high[np.maximum(at, 0)])
        new = ~held
        if new.any():
            own = np.sort(wavelength[k][finite[k]])
            middle = 0.5 * (own[1:] + own[:-1])
            edges = np.r_[2 * own[0] - middle[0], middle, 2 * own[-1] - middle[-1]] if len(own) > 1 else own[[0, 0]]
            j = np.searchsorted(own, w[new])
            at[new] = len(centre) + np.arange(new.sum())
            centre, low, high = np.r_[centre, w[new]], np.r_[low, edges[j]], np.r_[high, edges[j + 1]]
            precision, weighted = np.r_[precision, np.zeros(new.sum())], np.r_[weighted, np.zeros(new.sum())]
        weight = np.square(unit / e)
        np.add.at(precision, at, weight)
        np.add.at(weighted, at, weight * f / unit)
    order = np.argsort(centre, kind="stable")
    return centre[order], low[order], high[order], precision[order], weighted[order]


def _integrated(centre, low, high, precision, weighted):
    """The S/N per 100 Å of a coadd (`_coadd`)."""
    measured = precision > 0
    inside = measured & (centre >= LEVEL_RANGE[0]) & (centre <= LEVEL_RANGE[1])
    if not inside.any() or _covered(low[measured], high[measured]) < BAND_COVER * (LEVEL_RANGE[1] - LEVEL_RANGE[0]):
        return np.nan
    d, w = (high - low)[inside], precision[inside]
    snr = np.sum(d * weighted[inside] / w) / np.sqrt(np.sum(d**2 / w))
    return float(snr / np.sqrt((LEVEL_RANGE[1] - LEVEL_RANGE[0]) / 100.0))


def _covered(low, high):
    """The width of `LEVEL_RANGE` that pixels between ``low`` and ``high`` cover, each part once."""
    low, high = np.clip(low, *LEVEL_RANGE), np.clip(high, *LEVEL_RANGE)
    order = np.argsort(low)
    low, high = low[order], high[order]
    start = np.maximum(low, np.r_[-np.inf, np.maximum.accumulate(high)[:-1]])
    return float(np.sum(np.clip(high - start, 0.0, None)))


def _digest(data):
    """The 8-byte BLAKE2b digest of ``data``, as an integer read little-endian."""
    if not isinstance(data, bytes):
        data = data.tobytes()
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


def _spectra(wavelength, flux, error, mask, count):
    """Per-spectrum float64 wavelength, flux and error, and a boolean mask of pixels to use."""
    flux, error = _per_spectrum(flux, "flux"), _per_spectrum(error, "error")
    if len(wavelength) and np.ndim(next(iter(wavelength))) == 0:  # one array for every spectrum
        wavelength = [np.asarray(wavelength, dtype=np.float64)] * len(flux)
    else:
        wavelength = _per_spectrum(wavelength, "wavelength")
    masks = [None] * len(flux) if mask is None else list(mask)
    if not len(wavelength) == len(flux) == len(error) == len(masks) == count:
        raise ValueError(
            "wavelength, flux, error, mask and mjd must give the same number of spectra; they give "
            f"{len(wavelength)}, {len(flux)}, {len(error)}, {len(masks)} and {count}"
        )
    use = [np.ones(len(row), bool) if ignore is None else ~np.asarray(ignore, bool) for row, ignore in zip(flux, masks)]
    for index, parts in enumerate(zip(wavelength, flux, error, use)):
        if any(part.shape != parts[0].shape for part in parts):
            raise ValueError(
                f"spectrum {index}: wavelength, flux, error and mask must have the same length; their shapes "
                f"are {', '.join(str(part.shape) for part in parts)}"
            )
    return list(zip(wavelength, flux, error, use))


def _per_spectrum(values, name):
    rows = [np.asarray(row, dtype=np.float64) for row in values]
    if any(row.ndim != 1 for row in rows):
        raise ValueError(f"{name} must be a list with one 1-d array per spectrum")
    return rows
