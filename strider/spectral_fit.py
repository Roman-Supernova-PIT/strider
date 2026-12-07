"""The joint spectral fit: all of a transient's spectra compared together with each class's templates, under one
redshift and one peak date. See docs/how_it_works.rst.

Each spectrum, in units of its errors on the 70 wavelength bins, is modelled as y = a μ (1 + g1 x + g2 P2(x)) plus a
fractional template error and noise: μ is the template spectrum at the spectrum's rest-frame phase, x the wavelength
mapped onto [-1, 1], g1 and g2 colour terms with Gaussian priors of SD ``colour``, integrated out exactly, and the noise
the errors times a noise scale s on `NOISE_SCALES`. A, the shape score, gives each spectrum its own brightness a and
integrates s out; B, the light-curve score, ties a to one brightness times the class's light curve and takes each
spectrum's s where that spectrum alone, with its own brightness, is most probable, so a scale cannot excuse a
spectrum that misses the light curve. Each is a log evidence ratio against no source, log-mean-exp over the class's
templates and the trial peak dates, less its mean for copies containing only noise (`FitResult.evidence`).

A cell is one class at one grid redshift (``cells`` arguments are grid redshift indices); a slot is one template
spectrum at one phase. Beyond a template's phases, B takes its spectrum at the nearer end, except for the classes of
``no_edge``, whose templates count only at their own phases. Trial peak dates are rest-frame phases of the anchor
spectrum, the one with the highest S/N by its own errors (`JointFit.prepare`). The fit runs in 32-bit floats in torch,
on a CPU, a CUDA GPU or a Mac's GPU (``mps``). Its tables are built in 64-bit and scaled by powers of two to values
near 1, as are the errors; the fit is unchanged by a constant factor on any of them, and a power of two changes no
digits.
"""

import numbers
from typing import NamedTuple

import numpy as np
import torch

__all__ = ["FitResult", "JointFit", "Prepared", "SETTINGS", "peak_prior_of", "template_rows"]

ROW_EDGES = np.geomspace(7600.0, 17800.0, 71)  # Å: the edges of the 70 wavelength bins, equal in ln λ
ROW_POINTS = 8  # points across a bin where a template is averaged
COVERAGE = 0.4  # the share of the bins a template spectrum must cover at a redshift
BAND_COVERAGE = 0.9  # the share of a band's weight a template spectrum's bins must carry for its band mean
TRIAL_PHASES = np.arange(-30.0, 100.0 + 1e-9, 2.0)  # trial peak dates, as the anchor spectrum's rest phase
AMPLITUDE_PRIOR = 100.0  # the half-normal prior's width on a brightness, in S/N units
NOISE_SCALES = np.array([0.6, 0.8, 1.0, 1.25, 1.6, 2.0, 2.5, 3.2])  # each spectrum's noise over its errors
NOISE_SCALE_WIDTH = 0.4  # the log-normal prior's width on the noise scale, in ln s
ERROR_MASK = 3.0  # bins with errors above this times the profile at the spectrum's level are not used
ERROR_FLOOR = 3.0  # errors below the profile at the spectrum's level over this are raised to it
SPREAD_MAX = 1.0  # the largest fractional spread of a class light curve
UNKNOWN = 1.0  # a bin the template does not cover: an unknown flux of this SD, per the model's rms S/N per bin
NULL_COPIES, NULL_STEP = 2, 20  # copies containing only noise, scored at every NULL_STEP-th grid redshift
PEAK_PRIOR_WRONG = 0.05  # the chance a peak-date prior is wrong: that share of its weight is flat over the dates tried
BUILD_CHUNK = 25  # grid redshifts built at once at load
REDSHIFT_CHUNK, CELL_SPECTRA = 50, 500  # redshifts, and redshifts times spectra, scored at once: bounds working memory
SETTINGS = {
    "wavelength_min": float(ROW_EDGES[0]),
    "wavelength_max": float(ROW_EDGES[-1]),
    "rows": len(ROW_EDGES) - 1,
    "row_points": ROW_POINTS,
    "coverage": COVERAGE,
    "band_coverage": BAND_COVERAGE,
    "first_peak_phase": float(TRIAL_PHASES[0]),
    "last_peak_phase": float(TRIAL_PHASES[-1]),
    "peak_phase_step": float(TRIAL_PHASES[1] - TRIAL_PHASES[0]),
    "amplitude_prior": AMPLITUDE_PRIOR,
    "noise_scales": [float(s) for s in NOISE_SCALES],
    "noise_scale_width": NOISE_SCALE_WIDTH,
    "error_mask": ERROR_MASK,
    "error_floor": ERROR_FLOOR,
    "colour_terms": 2,
    "spread_max": SPREAD_MAX,
    "unknown_rows": UNKNOWN,
    "null_copies": NULL_COPIES,
    "null_step": NULL_STEP,
}
CONST = float(np.log(2 / (AMPLITUDE_PRIOR * np.sqrt(1 + 1 / AMPLITUDE_PRIOR**2))))


def _null_centre():
    """The mean of the brightness integral's log ratio for a spectrum of pure noise, by Gauss-Hermite quadrature."""
    x, w = np.polynomial.hermite_e.hermegauss(80)
    rho = 1 / np.sqrt(1 + 1 / AMPLITUDE_PRIOR**2)
    v = 0.5 * (rho * x) ** 2 + torch.special.log_ndtr(torch.tensor(rho * x, dtype=torch.float64)).numpy()
    return float(CONST + np.sum(w * v) / np.sqrt(2 * np.pi))


NULL_CENTRE = _null_centre()


class Prepared(NamedTuple):
    """One transient's spectra as the fit reads them (`JointFit.prepare`): arrays (spectra, 70) float64, except
    ``dt``, ``anchor`` and ``peak_prior``."""

    flux: np.ndarray
    y: np.ndarray  # the flux over the errors used, 0 where a bin is not used
    ok: np.ndarray  # 1 where a bin is used
    w: np.ndarray  # the errors used over the profile
    dt: np.ndarray  # days from the anchor spectrum (spectra,)
    anchor: int  # the index of the spectrum with the highest S/N by its errors
    peak_prior: tuple | None = None  # a peak-date prior: days from the anchor spectrum, 1σ days, chance wrong


class FitResult(NamedTuple):
    """The joint spectral fit of one transient (`JointFit.fit`). Its arrays are (2, classes, z), A then B.

    log_ratio: float64 log evidence ratio against no source; -inf untrained, 0 for a class without templates
    centring: float64 mean log ratio of copies containing only noise, which `evidence` subtracts
    peak_phase: float64 most probable trial peak date, as the anchor spectrum's rest phase; NaN where not fitted
    template: int64 most probable template, an index into `JointFit.keys`; -1 where not fitted
    exposure: the exposure I, the summed S/N² over the spectra
    anchor_mjd: the anchor spectrum's MJD; the peak is at anchor_mjd - peak_phase (1 + z)
    """

    log_ratio: np.ndarray
    centring: np.ndarray
    peak_phase: np.ndarray
    template: np.ndarray
    exposure: float
    anchor_mjd: float

    @property
    def evidence(self):
        """A and B less their noise offsets: (2, classes, z) float64, -inf untrained."""
        return np.where(np.isneginf(self.log_ratio), -np.inf, self.log_ratio - self.centring)


def template_rows(rest, rest_grid, redshifts, native=None, resolution=None):
    """Rest-frame spectra (n, len(rest_grid)) on equal steps in ln λ in the wavelength bins at every redshift: (z, n,
    70) float32, all NaN for a spectrum covering under `COVERAGE` of the bins. Each bin is the mean of `ROW_POINTS`
    points across it, NaN where the bin is not wholly covered; or, given the prism's ``native`` pixels and its
    ``resolution`` (a package's fit_templates.npz may hold them), as the prism sees it (`_prism_rows`)."""
    if native is not None and resolution is not None:
        return _prism_rows(rest, rest_grid, redshifts, native, resolution)
    edges = np.log(ROW_EDGES)
    points = edges[:-1, None] + np.diff(edges)[:, None] * (np.arange(ROW_POINTS) + 0.5) / ROW_POINTS
    out = np.empty((len(redshifts), len(rest), len(points)), np.float32)
    for at, z in enumerate(redshifts):
        x = (points - np.log1p(z)).ravel()
        i = (x - rest_grid[0]) / (rest_grid[1] - rest_grid[0])
        i0 = np.clip(np.floor(i).astype(int), 0, len(rest_grid) - 2)
        r = i - i0
        v = (1 - r) * rest[:, i0] + r * rest[:, i0 + 1]
        v = np.where((i >= 0) & (i <= len(rest_grid) - 1), v, np.nan)
        out[at] = v.reshape(len(rest), *points.shape).mean(-1)
    out[np.isfinite(out).mean(-1) < COVERAGE] = np.nan
    return out


def _prism_rows(rest, rest_grid, redshifts, native, resolution):
    """`template_rows` as the prism sees them. Each spectrum is blurred by a Gaussian in ln λ of FWHM 1 / R, R linear
    in wavelength between the points of ``resolution`` (2, points: observed Å, R), cut at 3σ; each native pixel of
    ``native`` (2, pixels: observed Å edges) is the mean of `ROW_POINTS` points across it; and each bin is the mean of
    the pixels centred in it. A bin is NaN where its blur reaches a rest flux that is not finite or a pixel's point
    falls outside ``rest_grid``, and all bins are NaN for a spectrum with no flux in any. The weights are built in
    64-bit and applied in 32-bit."""
    bin_of = np.searchsorted(ROW_EDGES, 0.5 * (native[0] + native[1]), side="right") - 1
    pixels = (bin_of[None] == np.arange(len(ROW_EDGES) - 1)[:, None]).astype(float)
    pixels /= pixels.sum(1, keepdims=True)
    e = np.log(native)
    points = e[0][:, None] + (e[1] - e[0])[:, None] * (np.arange(ROW_POINTS) + 0.5) / ROW_POINTS
    n, m = len(rest_grid), points.size
    flux = np.nan_to_num(rest).astype(np.float32)
    gap = (~np.isfinite(rest)).astype(np.float32)
    out = np.empty((len(redshifts), len(rest), len(pixels)), np.float32)
    for at, z in enumerate(redshifts):
        x = rest_grid + np.log1p(z)
        sigma = 1 / (np.sqrt(8 * np.log(2)) * np.interp(np.exp(x), *resolution))
        d = (x[None] - x[:, None]) / sigma[:, None]
        blur = np.where(np.abs(d) <= 3, np.exp(-0.5 * d * d), 0.0)
        u = ((points - np.log1p(z)).ravel() - rest_grid[0]) / (rest_grid[1] - rest_grid[0])
        i0 = np.clip(np.floor(u).astype(int), 0, n - 2)
        sample = np.zeros((m, n))
        np.add.at(sample, (np.arange(m), i0), 1 - (u - i0))
        np.add.at(sample, (np.arange(m), i0 + 1), u - i0)
        A = pixels @ sample.reshape(*points.shape, n).mean(1) @ (blur / blur.sum(1, keepdims=True))
        outside = ~((u >= 0) & (u <= n - 1)).reshape(points.shape).all(1)
        bad = (gap @ (A > 0).T.astype(np.float32) > 0) | (pixels @ outside > 0)
        out[at] = np.where(bad, np.nan, flux @ A.T.astype(np.float32))
    out[np.isfinite(out).mean(-1) < COVERAGE] = np.nan
    out[~(np.abs(np.nan_to_num(out)) > 0).any(-1)] = np.nan
    return out


class JointFit:
    """The joint spectral fit of a model package: its tables, built at load on ``device`` (about 1.1 GB for the
    released model), and the fit of one transient at a time. ``trained`` (classes, z) marks the cells with training
    transients; ``no_edge`` the classes, by index, whose templates B reads only at their own phases; the other
    arguments are the package's files (`strider.package.Package`). ``dtype`` float64 is for checks; its arrays are
    handed on in float64 either way."""

    def __init__(
        self, templates, light_curves, errors, profile, grid, trained, device="cpu", dtype=torch.float32, no_edge=()
    ):
        self.dtype = dtype
        self.device = _device(device, dtype)
        self.grid = np.asarray(grid, np.float64)
        self.trained = np.asarray(trained, bool)
        self.no_edge = tuple(int(k) for k in no_edge)
        self.profile = np.asarray(profile, np.float64)
        self.centres = np.asarray(templates["centres"], np.float64)
        self.edges = np.asarray(templates["edges"], np.float64)
        wave = np.asarray(templates["wave"], np.float64)
        self._x = 2 * (wave - wave[0]) / (wave[-1] - wave[0]) - 1
        self._p2 = 1.5 * self._x**2 - 0.5
        self._weights = _band_weights(wave, light_curves)
        self._build(templates, light_curves)
        f2 = torch.as_tensor(np.asarray(errors["f"], np.float64) ** 2, dtype=dtype)
        self._f_own = f2[torch.tensor(self.key_classes)].T.reshape(-1).to(self.device)[self._cols]
        self.colour = float(errors["colour"])

    def prepare(self, mjd, flux, error, peak_prior=None):
        """A transient's bins (spectra, 70) and dates as the fit reads them. At each spectrum's level (its median
        error over the profile), bins with errors over `ERROR_MASK` times the profile are not used and errors under
        1/`ERROR_FLOOR` of it are raised to that. The anchor is the spectrum with the highest S/N by these errors.
        ``peak_prior`` is as `peak_prior_of` takes it."""
        prior = peak_prior_of(peak_prior)
        flux, error, mjd = np.asarray(flux, float), np.asarray(error, float), np.asarray(mjd, float)
        if not np.isfinite(mjd).all():
            raise ValueError("the joint spectral fit needs a finite date for every spectrum")
        profile = self.profile
        ok = np.isfinite(flux) & np.isfinite(error) & (error > 0)
        level = np.array([np.median(e[o] / profile[o]) if o.any() else 1.0 for e, o in zip(error, ok)])
        ok &= error <= ERROR_MASK * profile[None] * level[:, None]
        if not ok.any():
            raise ValueError(
                "the joint spectral fit has no usable wavelength bins: none has a finite flux and an error above 0 "
                "and within 3 times its spectrum's typical error"
            )
        floor = profile[None] * level[:, None] / ERROR_FLOOR
        sigma = np.where(ok, np.maximum(error, floor), profile[None] * level[:, None])
        y = np.where(ok, flux, 0.0) / sigma
        anchor = int(np.argmax(_spectrum_snr(np.where(ok, flux, np.nan), np.where(ok, sigma, np.nan))))
        if prior is not None:
            prior = (prior[0] - mjd[anchor], *prior[1:])
        return Prepared(flux, y, ok.astype(float), sigma / profile[None], mjd - mjd[anchor], anchor, prior)

    def exposure(self, prepared):
        """The exposure I: the summed S/N² of the spectra's inverse-variance mean flux over their used bins, a
        negative S/N counted as 0."""
        used = prepared.ok > 0
        sigma = np.where(used, self.profile[None] * prepared.w, np.nan)
        snr = _spectrum_snr(np.where(used, prepared.flux, np.nan), sigma)
        return float(np.sum(np.clip(snr, 0, None) ** 2))

    def fit(self, mjd, flux, error, peak_prior=None):
        """The `FitResult` of one transient's bins (spectra, 70) and dates, with an optional peak-date prior."""
        prepared = self.prepare(mjd, flux, error, peak_prior)
        score, phase, template = self._scores(prepared.y, prepared, np.arange(len(self.grid)), prepared.peak_prior)
        log_ratio = np.where(self.trained[None], np.where(self._empty[None, :, None], 0.0, score), -np.inf)
        if not np.isfinite(log_ratio[:, self.trained]).all():
            raise ValueError(
                "the joint spectral fit gave a score that is not finite on a cell with training transients"
            )
        mjd = np.asarray(mjd, float)
        fitted = (self.trained & ~self._empty[:, None])[None]
        return FitResult(
            log_ratio,
            self._centring(prepared),
            np.where(fitted, TRIAL_PHASES[phase], np.nan),
            np.where(fitted, template, -1),
            self.exposure(prepared),
            float(mjd[prepared.anchor]),
        )

    def key_scans(self, prepared, cells, colour=None, factor=None):
        """A's and B's log ratios (2, len(cells), dates, templates) float64, with any peak-date prior. ``colour``
        replaces the colour freedom, and ``factor`` (len(grid), 70) multiplies every template."""
        colour2 = (self.colour if colour is None else colour) ** 2
        if factor is not None:
            factor = torch.tensor(np.array(factor, np.float64), dtype=self.dtype, device=self.device)
        cells = np.array(cells, np.int64).reshape(-1)
        if cells.size and (cells.min() < 0 or cells.max() >= len(self.grid)):
            raise ValueError("the redshift cells asked for lie outside the model's grid")
        chunks = self._chunks(prepared.y, prepared, cells, colour2, factor, prepared.peak_prior)
        return _numpy(torch.cat([torch.stack(pair) for _, pair in chunks], 1))

    def peak_prior_weights(self, prepared, cells):
        """The peak-date prior's log weights (len(cells), dates) as the fit adds them to A and B; zero without one."""
        cells = np.array(cells, np.int64).reshape(-1)
        if prepared.peak_prior is None:
            return np.zeros((len(cells), len(TRIAL_PHASES)))
        return _date_weights(prepared.peak_prior, 1 + self.grid[cells]).numpy()

    def noise_scales(self, prepared, cell, key, date):
        """Each spectrum's noise scale under A (spectra,) at template ``key``, trial date ``date`` (an index into
        `TRIAL_PHASES`) and grid redshift ``cell``: exp of the posterior mean of ln s, NaN outside the template's
        phases."""
        n_bins, n_keys = len(self.centres), len(self.keys)
        cols = self._cols.cpu().numpy()
        slot = np.arange(n_bins) * n_keys + key
        inside = np.isin(slot, cols)
        own = torch.tensor(np.searchsorted(cols, slot[inside]), device=self.device)
        zs = torch.tensor([cell], device=self.device)
        h, G, chi0, npix, every = self._sums(prepared.y, prepared.ok, prepared.w, zs, None)
        h, G, chi0, npix = (part[..., own] for part in (h, G, chi0, npix))
        chi_all, n_all = (v[None, :, None] for v in every)
        prior = -0.5 * (np.log(NOISE_SCALES) / NOISE_SCALE_WIDTH) ** 2
        prior = prior - np.logaddexp.reduce(prior)
        log_post = []
        for k, s in enumerate(NOISE_SCALES):
            u = 1 / s**2
            n, q, c, _ = _algebra(
                *(v * u for v in h.unbind(1)),
                *(v * u for v in G.unbind(1)),
                chi0 * u,
                npix,
                self._f_own[own],
                self.colour**2,
                chi_all * u,
                n_all,
            )
            null = prior[k] - n_all * np.log(s) - 0.5 * chi_all * (u - 1)
            log_post.append((null + c + _log_ratio(n, q))[0])
        log_post = _numpy(torch.stack(log_post))  # (scales, spectra, template phases)
        z1 = torch.tensor([1 + float(self.grid[cell])], dtype=self.dtype, device=self.device)
        weight = _numpy(self._phase_weights(prepared.dt, z1)[0][0, date])[:, inside]
        total = weight.sum(1)
        mixed = np.einsum("vb,svb->sv", weight / np.where(total > 0, total, 1)[:, None], log_post)
        post = np.exp(mixed - mixed.max(0))
        post /= post.sum(0)
        return np.where(total > 0, np.exp(np.log(NOISE_SCALES) @ post), np.nan)

    def light_curve_template(self, cell, key):
        """Template ``key`` (an index into `keys`) at each of its phases as B reads it at grid redshift ``cell``: (70,
        phases) float64 over the error profile, beyond its phases its spectrum at the nearer end, or 0 for a class
        of ``no_edge``."""
        n_bins, n_keys = len(self.centres), len(self.keys)
        mu = _numpy(self._mu[cell][:, self._src]).reshape(-1, n_bins, n_keys)[:, :, key]
        return mu * self._uses[:, key]

    def _build(self, templates, curves):
        """The tables, `BUILD_CHUNK` redshifts at a time: the templates over the error profile, mu (z, 70, slots)
        float64, with their coverage as uint8; each slot's scale to its class's light curve and the curve's spread
        (z, phases × templates); the slots B reads; and the light curves."""
        cls, template = np.asarray(templates["cls"], np.int64), np.asarray(templates["template"], np.int64)
        entry_bin, rest, rest_grid = np.asarray(templates["bin"]), templates["rest"], templates["rest_grid"]
        key = cls * 10**6 + template
        keys = np.unique(key)
        n_keys, n_bins, n_z, n_rows = len(keys), len(self.centres), len(self.grid), len(self.profile)
        k_of = np.searchsorted(keys, key)
        has = np.zeros((n_keys, n_bins), bool)
        has[k_of, entry_bin] = True
        lo, hi = np.argmax(has, 1), n_bins - 1 - np.argmax(has[:, ::-1], 1)
        own = (np.arange(n_bins)[None] >= lo[:, None]) & (np.arange(n_bins)[None] <= hi[:, None])
        gaps = []
        for k in range(n_keys):
            got = np.flatnonzero(has[k])
            for b in np.flatnonzero(own[k] & ~has[k]):
                a, c = got[got < b][-1], got[got > b][0]
                gaps.append((k, b, a, c, (self.centres[b] - self.centres[a]) / (self.centres[c] - self.centres[a])))
        # beyond a template's phase range, B takes its spectrum at the nearer end
        edge = np.clip(np.arange(n_bins)[None], lo[:, None], hi[:, None])
        key_cls = (keys // 10**6).astype(int)
        mean, curve, spread, days = _light_curves(curves, self.grid)
        j = np.clip(np.searchsorted(days, self.centres), 0, len(days) - 1)
        class_bands = np.moveaxis(mean[key_cls][:, :, :, j], (1, 2), (0, 3))
        class_curve = curve[key_cls][:, :, j].transpose(1, 0, 2)
        psi2 = spread[key_cls][:, :, j].transpose(1, 0, 2)
        cols = np.flatnonzero(own.T.reshape(-1))
        weights = self._weights

        def slots(a):
            return np.ascontiguousarray(np.swapaxes(a, 1, 2).reshape(a.shape[0], n_bins * n_keys, *a.shape[3:]))

        def on_cols(a):
            return np.ascontiguousarray(np.moveaxis(slots(a)[:, cols], 2, 1))

        nu = np.empty((n_z, n_bins * n_keys))
        mu_unit = _unit(rest) / _unit(self.profile)
        self._mu = torch.empty((n_z, n_rows, len(cols)), dtype=self.dtype, device=self.device)
        self._cov = torch.empty((n_z, n_rows, len(cols)), dtype=torch.uint8, device=self.device)
        for z0 in range(0, n_z, BUILD_CHUNK):
            zi = np.arange(z0, min(z0 + BUILD_CHUNK, n_z))
            T = np.full((len(zi), n_keys, n_bins, n_rows), np.nan)
            T[:, k_of, entry_bin] = template_rows(
                rest, rest_grid, self.grid[zi], templates.get("native"), templates.get("resolution")
            )
            for k, b, a, c, r in gaps:
                T[:, k, b] = (1 - r) * T[:, k, a] + r * T[:, k, c]
            # one set of bins per template and redshift: those that all its spectra present there cover
            present = np.isfinite(T).any(-1, keepdims=True)
            common = np.all(np.isfinite(T) | ~present, axis=2, keepdims=True)
            T = np.where(common, T, np.nan)
            T[np.isfinite(T).mean(-1) < COVERAGE] = np.nan
            good = np.isfinite(T)
            wsum = np.einsum("zkbp,np->zkbn", good, weights)
            bands = np.where(
                wsum >= BAND_COVERAGE * weights.sum(1),
                np.einsum("zkbp,np->zkbn", np.nan_to_num(T), weights) / np.maximum(wsum, 1e-300),
                0.0,
            )
            bands = np.take_along_axis(bands, edge[None, :, :, None], 2)
            m, level = class_bands[zi], class_curve[zi]
            with np.errstate(divide="ignore", invalid="ignore"):
                s = (bands * m).sum(-1) / (bands**2).sum(-1)
                scale = np.where((level > 0) & ((bands**2).sum(-1) > 0), s / level, 0.0)
            nu[zi] = slots(np.where(np.isfinite(scale) & (scale > 0), scale, 0.0))
            at = slice(zi[0], zi[-1] + 1)
            mu = on_cols(np.where(good, T, 0.0) / self.profile / mu_unit)
            self._mu[at] = torch.tensor(mu, dtype=self.dtype, device=self.device)
            self._cov[at] = torch.tensor(on_cols(good), dtype=torch.uint8, device=self.device)
            del T, good
        first = np.searchsorted(key_cls, np.arange(len(self.trained) + 1))
        self.keys, self.key_classes = keys, key_cls
        self._cols = torch.tensor(cols, device=self.device)
        self._src = torch.tensor(
            np.searchsorted(cols, (edge.T * n_keys + np.arange(n_keys)[None]).reshape(-1)), device=self.device
        )
        # (phases, templates): the slots B reads, all but those beyond the phases of a template of a no_edge class
        self._uses = own.T | ~np.isin(key_cls, self.no_edge)[None]
        self._use_mask = None
        if not self._uses.all():
            self._use_mask = torch.tensor(self._uses.reshape(-1), dtype=self.dtype, device=self.device)
        self._nu = torch.tensor(nu / _unit(nu), dtype=self.dtype, device=self.device)
        self._psi2 = torch.tensor(slots(psi2), dtype=self.dtype, device=self.device)
        self._curve = torch.tensor(curve / _unit(curve), dtype=self.dtype, device=self.device)
        self._days = days
        self._empty = first[1:] == first[:-1]
        self._class_keys = [
            (k, slice(first[k], first[k + 1])) for k in range(len(first) - 1) if first[k] < first[k + 1]
        ]

    def _centring(self, prepared):
        """The mean log ratios (2, classes, z) of `NULL_COPIES` copies containing only noise, seeded by the dates, at
        every `NULL_STEP`-th grid redshift and the last, interpolated between them."""
        n_z = len(self.grid)
        rng = np.random.default_rng([len(prepared.dt), int(1e3 * np.abs(prepared.dt).sum()) % 2**32])
        cells = np.unique(np.r_[np.arange(0, n_z, NULL_STEP), n_z - 1])
        draws = [rng.standard_normal(prepared.y.shape) * prepared.ok for _ in range(NULL_COPIES)]
        copies = [self._scores(y, prepared, cells)[0] for y in draws]
        mean = np.where(self._empty[:, None], 0.0, np.mean(copies, 0))
        return np.stack([[np.interp(np.arange(n_z), cells, x) for x in part] for part in mean])

    def _scores(self, y, prepared, cells, prior=None):
        """A's and B's log ratios (2, classes, len(cells)) of ``y``, log-mean-exp over templates and trial dates, with
        the most probable date and template; -inf for a class without templates."""
        n_cells, dates = len(cells), len(TRIAL_PHASES)
        out = torch.full((2, len(self.trained), n_cells), -np.inf, dtype=self.dtype, device=self.device)
        best_date, best_key = (torch.zeros(out.shape, dtype=torch.long, device=self.device) for _ in range(2))
        for at, pair in self._chunks(y, prepared, cells, self.colour**2, None, prior):
            for i, scan in enumerate(pair):
                for k, ks in self._class_keys:
                    per_key = scan[..., ks]
                    per_date = torch.logsumexp(per_key, -1) - np.log(ks.stop - ks.start)
                    out[i, k, at] = torch.logsumexp(per_date, -1) - np.log(dates)
                    best_date[i, k, at] = per_date.argmax(-1)
                    best_key[i, k, at] = ks.start + torch.logsumexp(per_key, 1).argmax(-1)
        return _numpy(out), best_date.cpu().numpy(), best_key.cpu().numpy()

    def _chunks(self, y, prepared, cells, colour2, factor, prior=None):
        """A's and B's log ratios (redshifts, dates, templates) at the grid redshifts ``cells``, a chunk at a time."""
        n_z, spectra = len(self.grid), len(y)
        step = max(2, min(REDSHIFT_CHUNK, CELL_SPECTRA // max(spectra, 1)))
        whole = len(cells) == n_z and np.array_equal(cells, np.arange(n_z))
        for c0 in range(0, len(cells), step):
            at = slice(c0, min(c0 + step, len(cells)))
            zs = at if whole else torch.tensor(cells[at], device=self.device)
            yield at, self._chunk(y, prepared, zs, cells[at], colour2, factor, prior)

    def _chunk(self, y, prepared, zs, cells, colour2, factor, prior=None):
        """A's and B's log ratios (nz, dates, templates) at the grid redshifts ``cells``, indexed by ``zs``."""
        z1 = torch.tensor(1 + self.grid[cells], dtype=self.dtype, device=self.device)
        n_z, dates, spectra, n_bins, n_keys = len(z1), len(TRIAL_PHASES), len(y), len(self.centres), len(self.keys)
        weight, phase = self._phase_weights(prepared.dt, z1)
        n, q, c, a, marginal = self._spectrum_terms(y, prepared.ok, prepared.w, zs, colour2, factor)
        per_spectrum = torch.zeros(n_z, spectra, n_bins * n_keys, dtype=self.dtype, device=self.device)
        per_spectrum[..., self._cols] = marginal
        flat = weight.reshape(n_z, dates, spectra * n_bins)
        score_a = torch.bmm(flat, per_spectrum.view(n_z, spectra * n_bins, n_keys))
        # B: beyond a template's phase range, each spectrum takes the template's spectrum at the nearer end, or for a
        # class of no_edge counts for nothing
        n, q, c, a = (x[..., self._src] for x in (n, q, c, a))
        if self._use_mask is not None:
            n, q, c = (x * self._use_mask for x in (n, q, c))
        v = a * a * self._psi2[zs][:, None]
        nu = self._nu[zs][:, None]
        nn = (n / (1 + q * v) * nu).view(n_z, spectra * n_bins, n_keys)
        qq = (q / (1 + q * v) * nu * nu).view(n_z, spectra * n_bins, n_keys)
        cc = torch.where(nu > 0, c - 0.5 * torch.log1p(q * v) + 0.5 * v * n * n / (1 + q * v), 0.0)
        cc = cc.view(n_z, spectra * n_bins, n_keys)
        score_b = torch.empty_like(score_a)
        for k, ks in self._class_keys:
            light = self._light(k, zs, phase)[..., None]

            def along(t):
                return (weight * t).reshape(n_z, dates, spectra * n_bins)

            N, Q = torch.bmm(along(light), nn[..., ks]), torch.bmm(along(light * light), qq[..., ks])
            terms = torch.bmm(along((light > 0).to(self.dtype)), cc[..., ks])
            score_b[..., ks] = terms + _log_ratio(N, Q) + torch.where(Q > 0, NULL_CENTRE, 0.0)
        if prior is not None:
            weight = _date_weights(prior, 1 + self.grid[cells]).to(self.device, self.dtype)[..., None]
            score_a, score_b = score_a + weight, score_b + weight
        return score_a, score_b

    def _spectrum_terms(self, y, ok, w, zs, colour2, factor):
        """Each spectrum's terms against every slot at the grid redshifts ``zs`` (`_noise_scaled`)."""
        return _noise_scaled(*self._sums(y, ok, w, zs, factor), self._f_own, colour2)

    def _sums(self, y, ok, w, zs, factor):
        """Each spectrum's sums against every slot at the grid redshifts ``zs``: h (nz, 3, spectra, slots), G (nz, 6,
        ...), the data power and number of bins each slot covers (nz, spectra, slots), and each spectrum's whole data
        power and number of used bins."""
        dtype = self.dtype
        r = torch.tensor(_unit(w[ok > 0]) / w, dtype=dtype, device=self.device)
        y, ok = (torch.tensor(a, dtype=dtype, device=self.device) for a in (y, ok))
        x, p2 = (torch.tensor(a, dtype=dtype, device=self.device) for a in (self._x, self._p2))
        spectra, slots = len(y), len(self._cols)
        hl = torch.cat([y * r, y * r * x, y * r * p2])
        o = ok * r * r
        gl = torch.cat([o, o * x, o * p2, o * x * x, o * x * p2, o * p2 * p2])
        cl = torch.cat([y * y, ok])
        every = ((y * y).sum(1), ok.sum(1))
        mu, cov = self._mu[zs], self._cov[zs].to(dtype)
        if factor is not None:
            mu = mu * factor[zs][..., None]
        h = torch.matmul(hl, mu).view(-1, 3, spectra, slots)
        G = torch.matmul(gl, mu * mu).view(-1, 6, spectra, slots)
        chi0, npix = torch.matmul(cl, cov).view(-1, 2, spectra, slots).unbind(1)
        return h, G, chi0, npix, every

    def _phase_weights(self, dt, z1):
        """Each spectrum's weights on the templates' phases (nz, dates, spectra, phases), linear between them, the end
        phases held flat out to the outer edges and zero beyond; and the spectra's rest-frame phases (nz, dates,
        spectra)."""
        dev, dtype = self.device, self.dtype
        phase = torch.tensor(dt, dtype=dtype, device=dev)[None, None] / z1[:, None, None]
        phase = phase + torch.tensor(TRIAL_PHASES, dtype=dtype, device=dev)[None, :, None]
        c, n_bins = torch.tensor(self.centres, dtype=dtype, device=dev), len(self.centres)
        j = torch.clamp(torch.searchsorted(c, phase.contiguous()) - 1, 0, n_bins - 2)
        r = torch.clamp((phase - c[j]) / (c[j + 1] - c[j]), 0.0, 1.0)
        inside = ((phase >= self.edges[0]) & (phase <= self.edges[-1])).to(dtype)
        weight = torch.zeros(*phase.shape, n_bins, dtype=dtype, device=dev)
        weight.scatter_add_(-1, j[..., None], ((1 - r) * inside)[..., None])
        weight.scatter_add_(-1, j[..., None] + 1, (r * inside)[..., None])
        return weight, phase

    def _light(self, k, zs, phase):
        """Class k's light curve at the phases (nz, dates, spectra), zero outside its days."""
        days = self._days
        u = (phase - days[0]) / (days[1] - days[0])
        i = torch.clamp(torch.floor(u), 0, len(days) - 2).long()
        r = u - i
        curve = self._curve[k][zs]
        zi = torch.arange(curve.shape[0], device=self.device)[:, None, None].expand_as(i)
        out = (1 - r) * curve[zi, i] + r * curve[zi, i + 1]
        return torch.where((u >= 0) & (u <= len(days) - 1), out, torch.zeros_like(out))


def _device(device, dtype=torch.float32):
    """The torch device the fit runs on: ``cpu``, ``cuda`` or ``mps``, or one of them with the index of a device this
    machine has, such as ``cuda:1``; refused with a plain reason otherwise."""
    try:
        found = torch.device(device)
    except (RuntimeError, TypeError):
        found = None
    if found is None or found.type not in ("cpu", "cuda", "mps"):
        raise ValueError(f"the device is 'cpu', 'cuda' or 'mps', or one with an index such as 'cuda:1', not {device!r}")
    device = found
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("device='cuda' needs a CUDA GPU, and PyTorch finds none here; use device='cpu'")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("device='mps' needs a Mac's GPU, and PyTorch finds none here; use device='cpu'")
    count = torch.cuda.device_count() if device.type == "cuda" else 1
    if device.index is not None and device.index >= count:
        have = f"PyTorch finds {count} CUDA GPU{'s' if count > 1 else ''}, numbered from 0" if count > 1 else ""
        raise ValueError(f"there is no device {str(device)!r}; {have or f'use device={device.type!r}'}")
    if device.type == "mps" and dtype != torch.float32:
        raise ValueError("the Mac's GPU (mps) has no 64-bit floats; use device='cpu'")
    return device


def peak_prior_of(value):
    """A peak-date prior as (MJD, 1σ observer-frame days, chance wrong) from a date with its error and, optionally,
    its chance wrong (None for the default); or None. A date without its error is refused."""
    from .io import PEAK_ERROR_NEEDED

    if value is None:
        return None
    parts = (value,) if np.ndim(value) == 0 else tuple(value)
    if len(parts) < 2 or parts[1] is None:
        raise ValueError(f"a peak-date prior needs its error. {PEAK_ERROR_NEEDED}")
    try:
        if len(parts) > 3:
            raise ValueError
        date, sigma, wrong = (*parts, None)[:3]
        wrong = PEAK_PRIOR_WRONG if wrong is None else wrong
        if not all(isinstance(v, numbers.Real) and not isinstance(v, bool) for v in (date, sigma, wrong)):
            raise ValueError
        date, sigma, wrong = float(date), float(sigma), float(wrong)
    except (TypeError, ValueError):
        raise ValueError(
            f"a peak-date prior is an MJD and its error in days, and optionally the chance it is wrong, not {value!r}"
        ) from None
    if not np.isfinite(date):
        raise ValueError(f"the peak-date prior's date {date!r} must be a finite MJD")
    if not (np.isfinite(sigma) and sigma > 0):
        raise ValueError(f"peak_mjd_error (--peak-date's DAYS) {sigma!r} must be a finite number of days above 0")
    if not 0 <= wrong < 1:
        raise ValueError(f"the chance that the peak date is wrong, {wrong!r}, must be from 0 up to 1")
    return date, sigma, wrong


def _date_weights(prior, z1):
    """The peak-date prior's log weight on each trial date (nz, dates) at 1 + z ``z1`` (nz,): its probability over the
    observer days the trial stands for, normalised over the dates against a flat weight, the chance it is wrong spread
    flat. In float64 on the CPU: it is small, and its tails reach far."""
    days, sigma, wrong = prior
    step = float(TRIAL_PHASES[1] - TRIAL_PHASES[0])
    z1 = torch.tensor(z1, dtype=torch.float64)
    u = torch.tensor(TRIAL_PHASES, dtype=torch.float64)[None]
    # trial u puts the peak -u (1 + z) days from the anchor spectrum
    a = (-(u + step / 2) * z1[:, None] - days) / sigma
    b = (-(u - step / 2) * z1[:, None] - days) / sigma
    mass = _log_mass(a, b)
    weight = mass - torch.logsumexp(mass, 1, keepdim=True) + np.log(len(TRIAL_PHASES))
    if wrong == 0:
        return weight
    return torch.logaddexp(weight + np.log1p(-wrong), torch.full_like(weight, np.log(wrong)))


def _log_mass(a, b):
    """log(Φ(b) − Φ(a)) for a < b, from the nearer tail so that it stays finite far from the centre."""
    upper = a > 0
    lo, hi = torch.where(upper, -b, a), torch.where(upper, -a, b)
    low, high = torch.special.log_ndtr(lo), torch.special.log_ndtr(hi)
    return high + torch.log(-torch.expm1(low - high))


def _unit(values):
    """The power of two nearest, in log, the median of the positive values, or 1 if there are none: dividing by it
    brings them near 1 and is exact."""
    values = np.asarray(values, np.float64)
    positive = values[values > 0]
    return float(2.0 ** np.round(np.log2(np.median(positive)))) if positive.size else 1.0


def _numpy(tensor):
    return tensor.cpu().numpy().astype(np.float64)


def _spectrum_snr(flux, error):
    """Each spectrum's S/N of its inverse-variance mean flux over the bins with a value."""
    ok = np.isfinite(flux) & np.isfinite(error) & (error > 0)
    w = np.where(ok, 1 / np.where(ok, error, 1.0) ** 2, 0.0)
    return (np.where(ok, flux, 0) * w).sum(1) / np.sqrt(np.maximum(w.sum(1), 1e-300))


def _band_weights(wave, curves):
    """Each band's weight on each wavelength bin (4, 70): the bin's width over the square of the bands' noise
    profile."""
    step = np.diff(wave)
    left, right = np.r_[step[0], step], np.r_[step, step[-1]]
    widths = np.where(left > 1.5 * right, right, np.where(right > 1.5 * left, left, 0.5 * (left + right)))
    edges = np.asarray(curves["band_edges"], np.float64)
    inside = (wave >= edges[:-1, None]) & (wave < edges[1:, None])
    return inside * widths / np.interp(wave, curves["profile_wavelength"], curves["profile_sigma"]) ** 2


def _light_curves(curves, grid):
    """The class light curves on the redshift grid: band means (classes, z, 4, days), the summed curve and its
    fractional variance (classes, z, days), and the days."""
    nodes = curves["z_nodes"]
    zi = np.clip(np.interp(np.log1p(grid), nodes, np.arange(len(nodes))), 0, len(nodes) - 1)
    i0 = np.minimum(np.floor(zi).astype(int), len(nodes) - 2)
    r = (zi - i0)[None, None, :, None]

    def at(a):
        return np.moveaxis((1 - r) * a[:, :, i0] + r * a[:, :, i0 + 1], 2, 1)

    mean, psi2, loadings = at(curves["mean"]), at(curves["psi2"]), np.moveaxis(curves["loadings"], -1, 0)
    loadings = np.stack([at(x) for x in loadings]).sum(3)
    total = mean.sum(2)
    var = psi2.sum(2) + (loadings**2).sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        spread = np.where(total > 0, np.minimum(var / total**2, SPREAD_MAX**2), 0.0)
    days = curves["window"][0] + np.arange(mean.shape[-1]) * 1.0
    return mean, np.where(total > 0, total, 0.0), spread, days


def _log_ratio(N, Q):
    """The brightness integral's log ratio against no source, less its mean for pure noise; 0 where Q is 0. With x
    the S/N on the template, it holds 0.5 x² + log Φ(x), written with erfc and erfcx so that nothing cancels for x
    far below 0."""
    x = N / torch.sqrt(torch.clamp(Q, min=torch.finfo(Q.dtype).tiny) * (1 + 1 / AMPLITUDE_PRIOR**2))
    t = x / 2**0.5
    value = torch.where(
        x < 0, torch.log(0.5 * torch.special.erfcx(-t)), 0.5 * x * x + torch.log1p(-0.5 * torch.erfc(t))
    )
    return torch.where(Q > 0, CONST - NULL_CENTRE + value, 0.0)


def _noise_scaled(h, G, chi0, npix, every, f2, colour2):
    """Each spectrum's terms over its noise scale s on `NOISE_SCALES`: A's log ratio (nz, spectra, slots) is the exact
    marginal over s; B, whose brightness is shared, takes for each hypothesis the s at which this spectrum alone, with
    its own brightness, is most probable. Returns B's n, q and c, the plug-in brightness a, and A's log ratio."""
    prior = -0.5 * (np.log(NOISE_SCALES) / NOISE_SCALE_WIDTH) ** 2
    prior = torch.tensor(prior - np.logaddexp.reduce(prior), dtype=h.dtype, device=h.device)
    chi_all, n_all = (v[None, :, None] for v in every)
    for k, s in enumerate(NOISE_SCALES):
        u = 1 / s**2
        n_, q_, c_, a = _algebra(
            *(v * u for v in h.unbind(1)),
            *(v * u for v in G.unbind(1)),
            chi0 * u,
            npix,
            f2,
            colour2,
            chi_all * u,
            n_all,
        )
        null = (prior[k] - n_all * np.log(s) - 0.5 * chi_all * (u - 1)).expand_as(c_)
        lp = null + c_ + _log_ratio(n_, q_)
        if k == 0:
            top, n, q, c, at, lse, norm = lp, n_, q_, c_, null, lp, null
            continue
        take = lp > top
        n, q, c, at = (torch.where(take, new, old) for new, old in ((n_, n), (q_, q), (c_, c), (null, at)))
        top, lse, norm = torch.maximum(top, lp), torch.logaddexp(lse, lp), torch.logaddexp(norm, null)
    return n, q, c + at - norm, a, lse - norm


def _algebra(hA, h1, h2, gAA, gA1, gA2, g11, g12, g22, chi0, npix, f2, colour2, chi_all, n_all):
    """One spectrum's sums after the template error and the colour terms, for each redshift and slot: n, q, c and the
    plug-in brightness a."""
    tiny = torch.finfo(gAA.dtype).tiny
    a = torch.where(gAA > 0, torch.clamp(hA / torch.clamp(gAA, min=tiny), min=0.0), torch.zeros_like(hA))
    level = a * a * gAA / torch.clamp(npix, min=1.0)
    tau = f2 * level
    dd = 1 + tau
    hA, h1, h2, gAA, gA1, gA2, g11, g12, g22 = (v / dd for v in (hA, h1, h2, gAA, gA1, gA2, g11, g12, g22))
    S = colour2 * a * a
    m11, m12, m22 = 1 + S * g11, S * g12, 1 + S * g22
    det = m11 * m22 - m12 * m12

    def solve(u, v):
        return S * (m22 * u - m12 * v) / det, S * (m11 * v - m12 * u) / det

    u1, u2 = solve(h1, h2)
    w1, w2 = solve(gA1, gA2)
    n = hA - gA1 * u1 - gA2 * u2
    q = torch.clamp(gAA - gA1 * w1 - gA2 * w2, min=0.0)
    c = 0.5 * (h1 * u1 + h2 * u2) - 0.5 * torch.log(det) + 0.5 * tau / dd * chi0 - 0.5 * npix * torch.log(dd)
    c = c + _unknown_rows(level, chi_all - chi0, n_all - npix)
    return n, q, torch.where(q > 0, c, torch.zeros_like(c)), a


def _unknown_rows(level, chi, n):
    """The log ratio of a spectrum's n bins the template does not cover (data power chi), each an unknown flux of
    variance UNKNOWN² times the model's mean S/N² per covered bin."""
    v = UNKNOWN**2 * level
    return -0.5 * n * torch.log1p(v) + 0.5 * v / (1 + v) * chi
