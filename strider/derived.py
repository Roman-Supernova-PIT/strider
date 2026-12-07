"""Outputs derived from the joint spectral fit at the answer: the peak date and each spectrum's phase, the closest
templates, the match quality and the error scale. See docs/results.rst.

Each is read for the top class at the grid redshift (``cell``) nearest the main peak of its own redshift posterior,
from the fit run again there with every trial peak date and template kept (`strider.spectral_fit.JointFit.key_scans`);
none changes the class probabilities. A and B are weighted as in the class probabilities (`Derived.powers`). Each
output is read on its own, so one that raises is marked not measured and the others stand.
"""

import dataclasses
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.special import logsumexp

from .posterior import FORMER_GROUPS, class_groups, quantile
from .spectral_fit import TRIAL_PHASES, _light_curves, _numpy

__all__ = ["Derived", "DerivedOutputs", "SETTINGS", "failed", "rank_p_value"]

PEAK_UNRELIABLE_SNR = 150.0  # S/N per 100 Å from which the peak date is unreliable
PEAK_EDGE = 0.05  # the share of the peak date's posterior on the first and last dates tried from which it is unreliable
TEMPLATES_SHOWN = 3  # the closest templates given
MATCH_MIN_SNR = 4.0  # S/N per 100 Å below which the match quality is not assessed
MATCH_BANDS = (MATCH_MIN_SNR, 10.0, 30.0)  # S/N per 100 Å: the bands a match is ranked within, each from its edge
MATCH_LEAST = 50  # reference transients a class group needs in a band to be ranked among them alone
NOISE_SCALE_SNR = 4.0  # S/N per 100 Å from which the second of a model's two noise-scale ranges applies
MATCH_LEVEL = 0.05  # a match's p-value below this is poor
MATCH_MIN_ROWS = 24  # bins a spectrum needs under the template to count in the spectra's score
RANGED = ("peak_mjd",)  # the quantities whose 68% ranges a model may scale
SCANNED = ("peak date", "closest templates", "match quality", "error scale")  # outputs that read `key_scans`
SETTINGS = {
    "peak_unreliable_snr": PEAK_UNRELIABLE_SNR,
    "peak_edge": PEAK_EDGE,
    "closest_templates": TEMPLATES_SHOWN,
    "match_min_snr": MATCH_MIN_SNR,
    "match_level": MATCH_LEVEL,
    "match_min_rows": MATCH_MIN_ROWS,
    "match_bands": list(MATCH_BANDS),
    "match_least": MATCH_LEAST,
    "noise_scale_snr": NOISE_SCALE_SNR,
}


@dataclass
class DerivedOutputs:
    """One transient's derived outputs, each a field of `strider.io.Classification` under the same name; ``flags``
    gives the flags they set."""

    derived_class: str | None = None
    derived_redshift: float | None = None
    peak_mjd: float | None = None
    peak_mjd_err_high: float | None = None
    peak_mjd_err_low: float | None = None
    peak_unreliable_reason: str | None = None
    phase: list[float] | None = None
    phase_err_high: list[float] | None = None
    phase_err_low: list[float] | None = None
    closest_templates: list[tuple[str, float]] = field(default_factory=list)
    match_quality: str = "not assessed"
    match_quality_p: float | None = None
    match_quality_part: str | None = None
    match_quality_group: str | None = None
    error_scale: float | None = None
    errors_mismatch: bool = field(default=False, metadata={"flag": True})

    @property
    def flags(self):
        """``peak_unreliable``, ``poor_match`` and ``errors_mismatch``."""
        return {
            "peak_unreliable": self.peak_unreliable_reason is not None,
            "poor_match": self.match_quality == "poor",
            "errors_mismatch": self.errors_mismatch,
        }

    def fields(self):
        """The outputs as a dict of `strider.io.Classification` fields; the flags are given by ``flags``."""
        return {
            item.name: getattr(self, item.name) for item in dataclasses.fields(self) if not item.metadata.get("flag")
        }


def failed(reason="joint fit failed"):
    """The derived outputs when the fit could not be used: the match quality not assessed, and why."""
    return DerivedOutputs(match_quality=f"not assessed: {reason}")


class Derived:
    """The derived outputs of a model package, read from its joint spectral fit ``fit``.

    ``fusion`` holds the fit's weight a, A's ratio and I0; ``config`` holds the derived outputs' settings, among them
    ``range_scale``, a factor by class on the 68% range of the peak date, fitted on simulations (factors for other
    quantities are ignored). Without ``reference``, the reference transients' match scores, the match quality is not
    assessed.
    """

    def __init__(self, fit, classes, light_curves, errors, fusion, config, names=None, reference=None):
        self.fit, self.classes = fit, list(classes)
        if len(self.classes) != fit.trained.shape[0]:
            raise ValueError("the derived outputs need one class name for each of the fit's classes")
        self.first = np.searchsorted(fit.key_classes, np.arange(len(self.classes) + 1))
        self.weight, self.ratio = float(fusion["fit_weight"]), float(fusion["free_brightness_ratio"])
        self.exposure_scale = float(fusion["exposure_scale"])
        _, self.curve, self.spread, self.days = _light_curves(light_curves, fit.grid)
        self.f2 = np.asarray(errors["f"], np.float64) ** 2
        scale = config.get("range_scale", {})
        self.range_scale = {name: _factors(scale.get(name, 1.0)) for name in RANGED}
        ranges = config.get("noise_scale_range")
        self.noise_scale_range = None if ranges is None else [tuple(float(v) for v in band) for band in ranges]
        self.names = {int(key): str(name) for key, name in (names or {}).items()}
        self.groups = class_groups(self.classes)
        self.reference = None if reference is None else _reference(reference)

    def __call__(self, prepared, mjd, cls, cell, exposure, snr):
        """The `DerivedOutputs` at class ``cls`` and grid redshift ``cell`` (indices), given the fit's exposure I and
        the S/N per 100 Å, and the reason each output that raised failed, by name."""
        out = DerivedOutputs(derived_class=self.classes[cls], derived_redshift=float(self.fit.grid[cell]))
        failures, scans = {}, (None, None)
        try:  # the scores by trial date and template that the peak date, closest templates, match and noise read
            scans = self.fit.key_scans(prepared, [cell])[:, 0]
        except Exception as error:
            failures = dict.fromkeys(SCANNED, _reason(error))
        free, tied = scans
        parts = {
            "peak date": lambda: self.peak_date(prepared, mjd, cls, cell, tied, exposure, snr),
            "closest templates": lambda: self.closest_templates(cls, free, tied, exposure),
            "match quality": lambda: self.match_quality(prepared, cls, cell, free, tied, exposure, snr),
            "error scale": lambda: self.noise_scale(prepared, cls, cell, free, tied, exposure, snr),
        }
        for name, part in parts.items():
            if name in failures:
                continue
            try:
                values = part()
            except Exception as error:
                failures[name] = _reason(error)
                continue
            for key, value in values.items():
                setattr(out, key, value)
        if "match quality" in failures:
            out.match_quality = "not assessed: error"
        return out, failures

    def powers(self, exposure):
        """A's and B's weights at exposure I: ratio a / (1 + I / I0) and a / (1 + I / I0)."""
        damping = 1 + exposure / self.exposure_scale
        return self.weight * self.ratio / damping, self.weight / damping

    def peak_date(self, prepared, mjd, cls, cell, tied, exposure, snr):
        """The peak date, the median of B's weighted posterior over the trial dates, and its errors in days; why it is
        unreliable, if it is; and each spectrum's phase. A peak-date prior counts here in full, not at B's weight."""
        keys = tied[:, self._keys(cls)]
        if not keys.size:
            return {}
        power = self.powers(exposure)[1]
        x = power * (logsumexp(keys, -1) - np.log(keys.shape[-1]))
        if prepared.peak_prior is not None:  # B carries the prior at B's weight; add the rest, so it counts in full
            x = x + (1 - power) * self.fit.peak_prior_weights(prepared, [cell])[0]
        if not np.isfinite(x).any():
            return {}
        weight = np.exp(x - x.max())
        weight /= weight.sum()
        z1 = 1 + float(self.fit.grid[cell])
        anchor = float(np.asarray(mjd, np.float64)[prepared.anchor])
        middle, low, high = (anchor - quantile(TRIAL_PHASES, weight, q) * z1 for q in (0.5, 0.84, 0.16))
        up, down = self._errors("peak_mjd", cls, middle, low, high)
        reason = None
        if weight[0] + weight[-1] >= PEAK_EDGE:
            reason = "outside the dates tried"
        elif snr >= PEAK_UNRELIABLE_SNR:
            reason = "very bright"
        days = np.asarray(mjd, np.float64)
        return {
            "peak_mjd": middle,
            "peak_mjd_err_high": up,
            "peak_mjd_err_low": down,
            "peak_unreliable_reason": reason,
            "phase": [float(v) for v in (days - middle) / z1],
            "phase_err_high": [down / z1] * len(days),  # a later peak date gives an earlier phase
            "phase_err_low": [up / z1] * len(days),
        }

    def closest_templates(self, cls, free, tied, exposure):
        """The class's `TEMPLATES_SHOWN` templates closest to the data, weighted by exp(A + B), each as weighted, summed
        over the trial dates and normalised over the class."""
        keys = self._keys(cls)
        weight, _ = _template_weights(free[:, keys], tied[:, keys], *self.powers(exposure))
        if weight is None:
            return {}
        order = np.argsort(-weight, kind="stable")[:TEMPLATES_SHOWN]
        return {"closest_templates": [(self._name(cls, keys.start + i), float(weight[i])) for i in order]}

    def match_quality(self, prepared, cls, cell, free, tied, exposure, snr):
        """The match quality: each score ranked among the reference transients of its S/N band (`MATCH_BANDS`) and
        class group, or the whole band if the group has under `MATCH_LEAST`; the smaller p-value, doubled when both
        parts are scored, poor below `MATCH_LEVEL`. Not assessed when neither part can be scored."""
        if not snr >= MATCH_MIN_SNR:
            return {"match_quality": "not assessed: " + ("no S/N" if np.isnan(snr) else f"S/N below {MATCH_MIN_SNR:g}")}
        if self.reference is None:
            return {"match_quality": "not assessed: no reference"}
        scores = self.match_scores(prepared, cls, cell, exposure, (free, tied))
        if scores is None:
            return {"match_quality": "not assessed: class"}
        band = int(np.searchsorted(MATCH_BANDS, snr, side="right")) - 1
        group = self.groups[cls] if (band, self.groups[cls]) in self.reference else None
        reference = self.reference[band, group]
        p_values = {
            part: rank_p_value(r, v)
            for part, r, v in zip(("spectra", "light curve"), reference, scores)
            if np.isfinite(v)
        }
        if not p_values:
            return {"match_quality": "not assessed: insufficient coverage"}
        part = min(p_values, key=p_values.get)  # the spectra on a tie
        p = min(1.0, len(p_values) * p_values[part])
        return {
            "match_quality": "poor" if p < MATCH_LEVEL else "good",
            "match_quality_p": p,
            "match_quality_part": part,
            "match_quality_group": group or "all",
        }

    def match_scores(self, prepared, cls, cell, exposure, scans=None):
        """The spectra's and the light curve's scores, (T − n) / √(2n) of a chi-square T over n bins or spectra, at
        the most probable template and trial date, as the reference transients' were made; None for a class without
        templates. ``scans`` are A's and B's `JointFit.key_scans`, if already made."""
        free, tied = self.fit.key_scans(prepared, [cell])[:, 0] if scans is None else scans
        keys = self._keys(cls)
        _, best = _template_weights(free[:, keys], tied[:, keys], *self.powers(exposure))
        if best is None:
            return None
        return self._misfit(prepared, cls, cell, keys.start + int(best[1]), int(best[0]))

    def _misfit(self, prepared, cls, cell, key, date):
        """The scores at one template (an index into `JointFit.keys`) and trial date (an index into `TRIAL_PHASES`)."""
        fit = self.fit
        z1 = torch.tensor([1 + float(fit.grid[cell])], dtype=fit.dtype, device=fit.device)
        weights, phases = fit._phase_weights(prepared.dt, z1)
        mu = fit.light_curve_template(cell, key)
        nu = _numpy(fit._nu[cell]).reshape(len(fit.centres), len(fit.keys))[:, key]
        light = _numpy(fit._light(cls, slice(cell, cell + 1), phases)[0, date])
        w, phase = _numpy(weights[0, date]), _numpy(phases[0, date])
        y, ok = prepared.y, prepared.ok
        # the spectra: each with its own brightness and its colour terms at their posterior mean
        shape = (w * nu) @ mu.T * light[:, None] / prepared.w
        used = ok * (shape != 0)
        scale = np.sum(used * shape * y, 1) / np.maximum(np.sum(used * shape**2, 1), 1e-300)
        model = np.maximum(scale, 0.0)[:, None] * shape
        for v in range(len(model)):
            terms = np.stack([model[v] * fit._x, model[v] * fit._p2], 1) * used[v][:, None]
            if np.any(terms):
                normal = terms.T @ terms + np.eye(2) / fit.colour**2
                model[v] = model[v] + terms @ np.linalg.solve(normal, terms.T @ (y[v] - model[v]))
        model = np.where(shape != 0, model, np.nan)
        on = (ok > 0) & np.isfinite(model)
        error2 = w @ self.f2[cls]
        total, rows = 0.0, 0
        for v in np.flatnonzero(on.sum(1) >= MATCH_MIN_ROWS):
            m = model[v, on[v]]
            r = (y[v, on[v]] - m) / np.sqrt(1 + error2[v] * np.mean(m**2))
            total, rows = total + float(np.sum(r**2)), rows + r.size
        spectra = float((total - rows) / np.sqrt(2 * rows)) if rows else np.nan
        # the light curve: each spectrum's brightness on the template against the class light curve
        shape = np.einsum("vb,b,pb->vp", w, nu, mu) / prepared.w
        used = ok * (shape != 0)
        q = (used * shape**2).sum(-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            a = np.where(q > 0, (used * shape * y).sum(-1) / q, np.nan)
            sa = np.where(q > 0, 1 / np.sqrt(q), np.nan)
        inside = (phase >= self.days[0]) & (phase <= self.days[-1])
        curve = np.where(inside, np.interp(phase, self.days, self.curve[cls, cell]), 0.0)
        spread = np.where(inside, np.interp(phase, self.days, self.spread[cls, cell]), 0.0)
        use = np.isfinite(a) & (curve > 0)
        if use.sum() < 2:
            return spectra, np.nan
        a, sa, curve, spread = a[use], sa[use], curve[use], spread[use]
        level = _light_curve_scale(a, sa, curve, spread)
        var = sa**2 + spread * (level * curve) ** 2
        return spectra, float((np.sum((a - level * curve) ** 2 / var) - use.sum()) / np.sqrt(2 * use.sum()))

    def noise_scale(self, prepared, cls, cell, free, tied, exposure, snr):
        """The spectra's median noise scale at the most probable template and trial date, and whether it lies outside
        the range expected at the S/N (``errors_mismatch``)."""
        keys = self._keys(cls)
        _, best = _template_weights(free[:, keys], tied[:, keys], *self.powers(exposure))
        if not np.isfinite(snr) or best is None:
            return {}
        scales = self.fit.noise_scales(prepared, cell, keys.start + int(best[1]), int(best[0]))
        if not np.isfinite(scales).any():
            return {}
        middle = float(np.nanmedian(scales))
        if self.noise_scale_range is None:
            return {"error_scale": middle}
        low, high = self.noise_scale_range[int(snr >= NOISE_SCALE_SNR)]
        return {"error_scale": middle, "errors_mismatch": not low <= middle <= high}

    def _keys(self, cls):
        return slice(int(self.first[cls]), int(self.first[cls + 1]))

    def _name(self, cls, key):
        key = int(self.fit.keys[key])
        return self.names.get(key, f"{self.classes[cls]} template {key % 10**6}")

    def _errors(self, quantity, cls, middle, low, high):
        """The errors up and down of ``middle``, whose 68% range is ``low`` to ``high``, scaled by the model's factor
        for the quantity and class ``cls``."""
        factors = self.range_scale[quantity]
        factor = factors.get(self.classes[cls], factors["default"])
        return float(factor * (high - middle)), float(factor * (middle - low))


def rank_p_value(reference, score):
    """The share of the reference scores (sorted, finite) at least ``score``, counting itself; 1 if it is not finite."""
    if not np.isfinite(score):
        return 1.0
    return float((1 + len(reference) - np.searchsorted(reference, score, side="left")) / (len(reference) + 1))


def _reason(error):
    return f"{type(error).__name__}: {error}"


def _factors(value):
    """A range scale as factors by class name with a ``default``, from a number or such a dict."""
    return {str(k): float(v) for k, v in (value.items() if isinstance(value, dict) else [("default", value)])}


def _reference(reference):
    """The reference match scores, sorted and finite, by S/N band and by class group with `MATCH_LEAST` or more in
    the band, and for the whole band (group None)."""
    snr = np.asarray(reference["snr"], np.float64)
    group = np.array([FORMER_GROUPS.get(name, name) for name in np.asarray(reference["group"]).astype(str)], str)
    band = np.searchsorted(MATCH_BANDS, snr, side="right") - 1
    parts = [np.asarray(reference[part], np.float64) for part in ("spectra", "light_curve")]
    out = {}
    for b in range(len(MATCH_BANDS)):
        inside = band == b
        out[b, None] = tuple(np.sort(_finite(part[inside])) for part in parts)
        for name in np.unique(group[inside]):
            rows = inside & (group == name)
            if rows.sum() >= MATCH_LEAST:
                out[b, str(name)] = tuple(np.sort(_finite(part[rows])) for part in parts)
    return out


def _finite(values):
    values = np.asarray(values, np.float64)
    return values[np.isfinite(values)]


def _template_weights(free, tied, power_free, power_tied):
    """Each template's weight, normalised, and the most probable (date, template); None where nothing is finite."""
    score = power_free * np.nan_to_num(free, nan=-np.inf) + power_tied * np.nan_to_num(tied, nan=-np.inf)
    if not np.isfinite(score).any():
        return None, None
    per = logsumexp(score, 0)
    return np.exp(per - logsumexp(per)), np.unravel_index(np.argmax(score), score.shape)


def _light_curve_scale(a, sa, curve, spread):
    """The scale on the class light curve fitting brightnesses a (errors sa) with its fractional variance ``spread``,
    by weighted least squares, iterated twice."""
    scale = np.sum(a * curve / sa**2) / max(np.sum(curve**2 / sa**2), 1e-300)
    for _ in range(2):
        var = sa**2 + spread * (max(scale, 0) * curve) ** 2
        scale = np.sum(a * curve / var) / max(np.sum(curve**2 / var), 1e-300)
    return scale
