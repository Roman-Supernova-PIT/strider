"""The template similarity: how closely each spectrum's features match each class's templates at every redshift, its
visit support, which the time-series network reads. See docs/how_it_works.rst.

An encoder (``comparison.pt``) turns a spectrum, and each template at each grid redshift, into tokens and a gate. A
spectrum's similarity to a template is a learned scale (at most 40) times its gate times the cosine similarity of
their tokens. The visit support is the log-mean-exp over each class's templates in each phase bin, then over its phase
bins, so that the number of templates favours no class: a log evidence for each cell, one class at one grid redshift.
The template vectors take about 1.7 GB for the released model.
"""

import warnings

import numpy as np
import torch
from scipy.ndimage import convolve1d

from .preprocess import spectrum_snr

__all__ = ["TemplateComparison"]

REST_START, REST_STEP = 1800.0, 0.002  # Å and ln λ: the templates' first rest wavelength, and their step
POINTS = 5  # points averaged in each wavelength bin
COVERAGE = 0.4  # share of its bins a template needs measured at a redshift
TEMPLATE_SNR = 10.0  # a template is read with an error of its median absolute flux over this
SMOOTHING = 12000.0  # km/s: the width of the Gaussian smoothing taken from a spectrum's flux
MAXIMUM_SCALE = 40.0  # the learned scale's bound, so scores lie within ±40
FILL = -1.0e4  # the score of a template left out, and the support of a class it leaves without one
CELLS = 5  # grid redshifts encoded at once at load, which bounds the memory the build takes
SPECTRA = {"cpu": 48, "cuda": 128}  # spectra scored at once, which bounds the memory a transient takes
UNUSED = ("encoder.vector.weight", "encoder.vector.bias")  # weights the visit support does not use


class TemplateComparison:
    """The template similarity of a model package (``comparison.pt`` and ``comparison_templates.npz``): its template
    vectors, built at load at every grid redshift, and the visit support of spectra on the 70 wavelength bins.
    ``trained`` (classes, z) bool marks the cells with training transients."""

    def __init__(self, state, templates, grid, trained, device="cpu"):
        self.device = torch.device(device)
        self.trained = np.asarray(trained, bool)
        self.wave = np.asarray(templates["wave"], dtype=np.float64)
        self.module = _module({key: value for key, value in state.items() if key not in UNUSED}).to(self.device)
        self.module.eval()
        cls = np.asarray(templates["cls"], dtype=np.int64)
        bins = len(templates["edges"]) - 1
        group, at = np.unique(cls * bins + np.asarray(templates["bin"], dtype=np.int64), return_inverse=True)
        if cls.min() < 0 or cls.max() >= len(self.trained) or len(self.wave) != self.module.encoder.pixels:
            raise ValueError("comparison_templates.npz is not for this model's classes and wavelength bins")
        if self.trained.shape[1] != len(grid):
            raise ValueError("the template similarity was trained on a different redshift grid from the model's")
        self.onehot = torch.tensor(np.eye(len(group), dtype=np.float32)[at], device=self.device)
        self.group_cell = torch.tensor(group, device=self.device)
        self.bins = bins
        with torch.inference_mode():
            covered = self._build(np.asarray(templates["rest"], dtype=np.float32), np.asarray(grid, np.float64))
            self.valid = torch.tensor(covered & self.trained[cls].T, device=self.device)[None]
            self.counts = self.valid.to(torch.float32) @ self.onehot

    def support(self, flux, error):
        """The visit support (spectra, classes, z) and the S/N the gates read (spectra, 2) of spectra on the 70
        wavelength bins (spectra, 70), as float32 tensors on the comparison's device."""
        flux, error = np.asarray(flux, dtype=np.float64), np.asarray(error, dtype=np.float64)
        x = torch.tensor(_inputs(flux, error, self.wave), device=self.device)
        snr = torch.tensor(_snr(flux, error), device=self.device)
        out = torch.empty((len(x), *self.trained.shape), device=self.device)
        chunk = SPECTRA.get(self.device.type, SPECTRA["cpu"])
        with torch.inference_mode():
            for start in range(0, len(x), chunk):
                part = slice(start, start + chunk)
                out[part] = self._support(x[part], snr[part])
        return out, snr

    def _support(self, x, snr):
        """The visit support (spectra, classes, z) of encoder inputs and their S/N; a cell no template reaches takes
        the spectrum's mean over the cells it scores."""
        (tokens, weight), gate = self.module.encoder(x), self.module.encoder.gate_of(x, snr)
        num = (tokens * weight[..., None]).flatten(1) @ self.vectors.T
        du = (tokens.square().sum(-1) * weight) @ self.weights.T
        dv = weight @ self.norms.T
        cosine = (num / torch.sqrt((du * dv).clamp(min=1e-12))).clamp(-1, 1)
        scale = self.module.log_scale.clamp(max=float(np.log(MAXIMUM_SCALE))).exp() * gate
        scores = (scale[:, None] * cosine).view(len(x), *self.valid.shape[1:])
        # the log-mean-exp over each class's templates in each phase bin, then over its phase bins
        scores = torch.where(self.valid, scores, torch.full_like(scores, FILL))
        top = scores.amax(-1, keepdim=True)
        group = torch.log((torch.exp(scores - top) @ self.onehot).clamp_min(1e-37)) + top
        group = torch.where(self.counts > 0, group - torch.log(self.counts.clamp(min=1)), torch.full_like(group, FILL))
        full = torch.full((*group.shape[:2], len(self.trained) * self.bins), FILL, device=x.device)
        full[..., self.group_cell] = group
        full = full.view(*group.shape[:2], len(self.trained), self.bins)
        evidence = _log_mean_exp(full, full > FILL / 2).transpose(1, 2)
        scored = evidence > FILL / 2
        mean = (evidence * scored).sum((1, 2)) / scored.sum((1, 2)).clamp(min=1)
        return torch.where(scored, evidence, mean[:, None, None])

    def _build(self, rest, grid):
        """The templates' vectors at every grid redshift, `CELLS` at a time: tokens times weights (redshifts ×
        templates, tokens × width), the weights and the weighted squared norms; returns where each is measured."""
        points = _row_points(self.wave)
        encoder = self.module.encoder
        cells, count = len(grid), len(rest)
        shapes = ((encoder.tokens * encoder.width,), (encoder.tokens,), (encoder.tokens,))
        vectors, weights, norms = (torch.empty((cells * count, *s), device=self.device) for s in shapes)
        covered = np.empty((cells, count), bool)
        for start in range(0, cells, CELLS):
            z = grid[start : start + CELLS]
            T = np.stack([_template_rows(rest, points, redshift) for redshift in z]).astype(np.float32)
            T[np.isfinite(T).mean(-1) < COVERAGE] = np.nan
            covered[start : start + len(z)] = np.isfinite(T).any(-1)
            tokens, weight = encoder(torch.tensor(_template_inputs(T, self.wave), device=self.device))
            rows = slice(start * count, (start + len(z)) * count)
            vectors[rows] = (tokens * weight[..., None]).flatten(-2).flatten(0, 1)
            weights[rows] = weight.flatten(0, 1)
            norms[rows] = (tokens.square().sum(-1) * weight).flatten(0, 1)
        self.vectors, self.weights, self.norms = vectors, weights, norms
        return covered


def _module(state):
    """The comparison of ``comparison.pt``, its sizes read from its weights."""
    width, inputs = state["encoder.body.1.weight"].shape
    tokens, window = state["encoder.position"].shape
    encoder = _Encoder(
        pixels=inputs // 3,
        hidden=width,
        gate=state["encoder.gate.0.weight"].shape[0],
        tokens=tokens,
        size=window // 9,
        local=state["encoder.local.0.weight"].shape[0],
        width=state["encoder.local.2.weight"].shape[0],
    )
    module = torch.nn.Module()
    module.encoder = encoder
    module.log_scale = torch.nn.Parameter(torch.zeros(()))
    module.load_state_dict(state)
    return module


class _Encoder(torch.nn.Module):
    """A spectrum's tokens, each from a window of three tokens' bins, with their weights; and its gate."""

    def __init__(self, pixels, hidden, gate, tokens, size, local, width):
        super().__init__()
        nn = torch.nn
        if tokens * size != pixels:
            raise ValueError("comparison.pt's tokens do not cover its wavelength bins")
        self.pixels, self.tokens, self.size, self.width = pixels, tokens, size, width
        self.body = nn.Sequential(
            nn.Flatten(-2), nn.Linear(3 * pixels, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU()
        )
        self.gate = nn.Sequential(nn.Linear(hidden + 2, gate), nn.GELU(), nn.Linear(gate, 1))
        self.local = nn.Sequential(nn.Linear(9 * size, local), nn.GELU(), nn.Linear(local, width))
        self.position = nn.Parameter(torch.zeros(tokens, 9 * size))

    def forward(self, x):
        windows = torch.nn.functional.pad(x, (self.size, self.size)).unfold(-1, 3 * self.size, self.size)
        tokens = self.local(windows.movedim(-3, -2).flatten(-2) + self.position)
        return tokens, x[..., 2, :].unflatten(-1, (self.tokens, self.size)).mean(-1)

    def gate_of(self, x, snr):
        return torch.sigmoid(self.gate(torch.cat([self.body(x), snr], -1)))[..., 0]


def _log_mean_exp(x, valid):
    """The log mean exp over the valid entries of the last axis; `FILL` where none is valid."""
    count = valid.sum(-1)
    out = torch.logsumexp(torch.where(valid, x, torch.full_like(x, FILL)), -1) - torch.log(count.clamp(min=1))
    return torch.where(count > 0, out, torch.full_like(out, FILL))


def _inputs(flux, error, wave):
    """Spectra (n, 70) as the encoder reads them, (n, 3, 70) float32: asinh of the flux less its smoothing over the
    error, a channel of zeros (the networks read every error as one profile), and whether each bin is measured."""
    ok = np.isfinite(flux) & np.isfinite(error) & (error > 0)
    e = np.where(ok, error, 1.0)
    f = _less_smoothed(np.where(ok, flux, 0.0), ok, wave)
    return np.stack([np.where(ok, np.arcsinh(f / e), 0), np.zeros_like(f), ok], 1).astype(np.float32)


def _template_inputs(T, wave):
    """Templates (..., 70), NaN where unmeasured, as the encoder reads them: (..., 3, 70) float32, each read as a
    spectrum without noise at S/N `TEMPLATE_SNR` on its median absolute flux."""
    shape = T.shape
    T = T.reshape(-1, shape[-1])
    ok = np.isfinite(T)
    f = _less_smoothed(np.where(ok, T, 0.0), ok, wave)
    with warnings.catch_warnings():  # a template measured nowhere has no level
        warnings.simplefilter("ignore", RuntimeWarning)
        level = np.nan_to_num(np.nanmedian(np.where(ok, np.abs(T), np.nan), -1, keepdims=True), nan=1.0)
    x = np.stack([np.where(ok, np.arcsinh(TEMPLATE_SNR * f / np.maximum(level, 1e-30)), 0), np.zeros_like(f), ok], 1)
    return x.reshape(*shape[:-1], 3, shape[-1]).astype(np.float32)


def _snr(flux, error):
    """The S/N the gate reads (n, 2) float32: the asinh of each spectrum's median S/N per bin, and of a tenth of the
    S/N of its inverse-variance mean flux."""
    ok = np.isfinite(flux) & np.isfinite(error) & (error > 0)
    with warnings.catch_warnings():  # a spectrum measured nowhere has no median
        warnings.simplefilter("ignore", RuntimeWarning)
        row = np.nan_to_num(np.nanmedian(np.where(ok, flux / np.where(ok, error, 1.0), np.nan), -1))
    return np.stack([np.arcsinh(row), np.arcsinh(spectrum_snr(flux, error) / 10)], -1).astype(np.float32)


def _less_smoothed(flux, ok, wave):
    """Flux less its smoothing by a Gaussian of `SMOOTHING` over the measured bins (the mask the only weight, so it
    is linear in the flux); zero where unmeasured."""
    sigma = float(np.log1p(SMOOTHING / 299792.458) / np.median(np.diff(np.log(wave))))
    reach = max(1, round(4 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    kernel = kernel / kernel.sum()
    f = np.where(ok, flux, 0.0)
    smooth = convolve1d(f, kernel, axis=-1, mode="constant") / np.maximum(
        convolve1d(ok.astype(float), kernel, axis=-1, mode="constant"), 1e-6
    )
    return np.where(ok, f - smooth, 0.0)


def _row_points(wave):
    """`POINTS` points in ln λ inside each bin (bins, points), the bins' edges halfway between their wavelengths."""
    lw = np.log(wave)
    middle = 0.5 * (lw[1:] + lw[:-1])
    edges = np.r_[2 * lw[0] - middle[0], middle, 2 * lw[-1] - middle[-1]]
    return edges[:-1, None] + np.diff(edges)[:, None] * (np.arange(POINTS) + 0.5) / POINTS


def _template_rows(rest, points, z):
    """Rest-frame templates (templates, rest points) at redshift z, averaged over each bin's points: (templates, 70)
    float64, NaN where a point falls off the templates' wavelengths."""
    i = ((points - np.log1p(z)).ravel() - np.log(REST_START)) / REST_STEP
    i0 = np.clip(np.floor(i).astype(int), 0, rest.shape[1] - 2)
    sampled = np.where(
        (i >= 0) & (i <= rest.shape[1] - 1), (1 - (i - i0)) * rest[:, i0] + (i - i0) * rest[:, i0 + 1], np.nan
    )
    return sampled.reshape(len(rest), *points.shape).mean(-1)
