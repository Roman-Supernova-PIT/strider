"""The time-series network: networks trained on simulations (four in the released model) that read all of a
transient's spectra with their dates and score every class at every redshift. See docs/how_it_works.rst.

The networks read the bins as `strider.preprocess.network_rows` gives them, every error the profile, and date the
spectra in days from the one of highest S/N, which is thus the brightest. Each network's training prior is divided
out, so a network that learns nothing gives a flat score. The network score is the log of the networks' mean
probability, rounded to float32 as they compute: (classes, z) float64, finite on the trained cells (classes at grid
redshifts with training transients) and -inf elsewhere.
"""

import numpy as np
import torch

from .preprocess import spectrum_snr

__all__ = ["TimeSeries"]

ATTENTION_HEADS = 4  # the networks' attention heads, which their weights do not show
MAP_FLOOR, FINE_FLOOR, FINE_CELLS = -60.0, -50.0, 11
MASKED = -1.0e9  # the network's output on untrained cells, before normalising


class TimeSeries:
    """The time-series network of a model package: its networks (``time_series_*.pt``), each with its training prior
    (networks, classes, z), and the template similarity they read, whose trained cells they score."""

    def __init__(self, states, priors, comparison, device="cpu"):
        self.comparison = comparison
        self.trained = comparison.trained
        self.device = torch.device(device)
        self.networks = [_series_network(state, self.trained).to(self.device).eval() for state in states]
        self.priors = np.asarray(priors, dtype=np.float64)
        if self.priors.shape != (len(states), *self.trained.shape) or not (self.priors >= 0).all():
            raise ValueError(
                "time_series_priors.npy does not give each network a prior over the model's classes and redshifts"
            )

    def score(self, mjd, flux, error):
        """The score (classes, z) float64 of one transient's bins (spectra, 70) in date order, as
        `strider.preprocess.network_rows` gives them."""
        mjd, flux, error = (np.asarray(a, dtype=np.float64) for a in (mjd, flux, error))
        days = (mjd - mjd[np.argmax(spectrum_snr(flux, error))])[:, None]
        x = np.concatenate([_pixels(flux, error), (days / 100).astype(np.float32)], 1)
        stack = _stacked(flux, error)
        support = [self.comparison.support(*rows) for rows in ((flux, error), stack)]
        support, snr = (torch.cat([part[n] for part in support])[None].to(self.device) for n in (0, 1))
        x = torch.from_numpy(x)[None].to(self.device)
        stack = torch.from_numpy(_pixels(*stack)).to(self.device)
        pad = torch.zeros(x.shape[:2], dtype=torch.bool, device=self.device)
        terms = []
        with torch.inference_mode():
            for network, prior in zip(self.networks, self.priors):
                out = torch.log_softmax(network(x, pad, support, snr, stack).float(), 1)[0].cpu().numpy()
                terms.append(_prior_divided(out.reshape(self.trained.shape), prior, self.trained))
        terms = np.stack(terms).astype(np.float64)
        mean = (np.logaddexp.reduce(terms, axis=0) - np.log(len(terms))).astype(np.float32)
        score = np.where(self.trained, mean.reshape(self.trained.shape).astype(np.float64), -np.inf)
        if not np.isfinite(score[self.trained]).all():
            raise ValueError(
                "the time-series network gave a score that is not finite at a class and redshift "
                "with training transients"
            )
        return score


def _pixels(flux, error):
    """Spectra (n, 70) as the networks read them, before their dates: (n, 3 × 70) float32 of asinh(flux / error), a
    channel of zeros (the networks read every bin's error as the fixed profile) and whether the bin has a value."""
    ok = np.isfinite(flux) & np.isfinite(error) & (error > 0)
    f = np.where(ok, flux, 0) / np.where(ok, error, 1.0)
    return np.concatenate([np.where(ok, np.arcsinh(f), 0), np.zeros_like(f), ok.astype(float)], 1).astype(np.float32)


def _stacked(flux, error):
    """Spectra (n, 70) as one inverse-variance stack (1, 70): its flux and error, NaN where no spectrum has a value."""
    ok = np.isfinite(flux) & np.isfinite(error) & (error > 0)
    w = np.where(ok, 1 / np.where(ok, error, 1.0) ** 2, 0.0)
    total = w.sum(0)
    seen = total > 0
    stacked = np.where(seen, (np.where(ok, flux, 0) * w).sum(0) / np.where(seen, total, 1.0), np.nan)
    return stacked[None], np.where(seen, 1 / np.sqrt(np.where(seen, total, 1.0)), np.nan)[None]


def _prior_divided(out, prior, trained):
    """A network's log posterior (classes, z) with its training prior divided out where above 0; a class's other
    trained cells are interpolated in redshift step (0 for a class the prior never covers). Normalised over the
    trained cells and flattened: (classes × z,) float32."""
    filled = (prior > 0) & trained
    evidence = np.zeros(out.shape)
    evidence[filled] = out[filled].astype(np.float64) - np.log(prior[filled])
    for c in range(len(evidence)):
        known, empty = np.flatnonzero(filled[c]), np.flatnonzero(trained[c] & ~filled[c])
        if not (len(known) and len(empty)):
            continue
        at = np.searchsorted(known, empty)
        low, high = known[np.clip(at - 1, 0, len(known) - 1)], known[np.clip(at, 0, len(known) - 1)]
        t = np.where(high > low, (empty - low) / np.maximum(high - low, 1), 0.0)
        evidence[c, empty] = (1 - t) * evidence[c, low] + t * evidence[c, high]
    evidence = np.where(trained, evidence, -np.inf).ravel()
    return (evidence - np.logaddexp.reduce(evidence)).astype(np.float32)


def _series_network(state, trained, heads=ATTENTION_HEADS):
    """A network of ``time_series_*.pt``, its sizes read from its weights."""
    hidden, inputs = state["visit.0.weight"].shape
    periods = len(state["freq"])
    network = _SeriesNetwork(
        inputs=inputs - 2 * periods,
        hidden=hidden,
        width=state["query"].shape[-1],
        layers=len({key.split(".")[2] for key in state if key.startswith("across.layers.")}),
        heads=heads,
        feedforward=state["across.layers.0.linear1.weight"].shape[0],
        head_width=state["head.0.weight"].shape[0],
        channels=state["conv.0.weight"].shape[0],
        periods=periods,
        trained=trained,
    )
    if state["head.3.weight"].shape[0] != trained.size:
        raise ValueError("a time-series network is not for this model's classes and redshifts")
    if not torch.equal(state["valid"].bool()[0, 0], torch.from_numpy(trained)):
        raise ValueError(
            "a time-series network was trained on other classes and redshifts than the model's training prior"
        )
    network.load_state_dict(state)
    return network


class _SeriesNetwork(torch.nn.Module):
    """One time-series network. Each spectrum and the stack pass through a per-spectrum encoder and transformer layers
    and are pooled by a learned query; the visit support, weighted per spectrum, adds each class's maxima to the pooled
    summary and passes through a small convolution over redshift. The result is a score per cell."""

    def __init__(self, inputs, hidden, width, layers, heads, feedforward, head_width, channels, periods, trained):
        super().__init__()
        nn = torch.nn
        self.freq = nn.Parameter(torch.zeros(periods))
        self.visit = nn.Sequential(nn.Linear(inputs + 2 * periods, hidden), nn.SiLU(), nn.Linear(hidden, width))
        self.stack_type = nn.Parameter(torch.zeros(1, 1, width))
        layer = nn.TransformerEncoderLayer(width, heads, feedforward, dropout=0.0, batch_first=True, norm_first=True)
        self.across = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.query = nn.Parameter(torch.zeros(1, 1, width))
        self.pool = nn.MultiheadAttention(width, heads, batch_first=True)
        self.weight = nn.Linear(width + 2, 1)
        classes = trained.shape[0]
        self.head = nn.Sequential(
            nn.Linear(width + 2 * classes, head_width), nn.SiLU(), nn.Dropout(0.0), nn.Linear(head_width, trained.size)
        )
        self.conv = nn.Sequential(
            nn.Conv2d(3, channels, (1, 9), padding=(0, 4)),
            nn.SiLU(),
            nn.Conv2d(channels, channels, (1, 9), padding=(0, 4)),
            nn.SiLU(),
            nn.Conv2d(channels, 1, 1),
        )
        self.register_buffer("valid", torch.tensor(trained, dtype=torch.float32)[None, None])
        masked = torch.tensor(np.where(trained.ravel(), 0.0, MASKED), dtype=torch.float32)
        self.register_buffer("masked", masked, persistent=False)

    def forward(self, x, pad, support, snr, stack):
        tokens = self.visit(torch.cat([x[..., :-1], self._fourier(x[..., -1:] * 100)], -1))
        no_date = torch.zeros(len(x), 2 * len(self.freq), device=x.device)
        tokens = torch.cat([tokens, self.visit(torch.cat([stack, no_date], -1))[:, None] + self.stack_type], 1)
        pad = torch.cat([pad, torch.zeros(len(x), 1, dtype=torch.bool, device=x.device)], 1)
        h = self.across(tokens, src_key_padding_mask=pad)
        pooled = self.pool(self.query.expand(len(h), -1, -1), h, h, key_padding_mask=pad, need_weights=False)[0][:, 0]
        weights = torch.softmax(self.weight(torch.cat([h, snr], -1))[..., 0].masked_fill(pad, -torch.inf), 1)
        m = self._channels(torch.einsum("bv,bvcz->bcz", weights, support))
        out = self.head(torch.cat([pooled, m.amax(-1).flatten(1)], 1))
        out = out + self.conv(torch.cat([m, self.valid.expand(len(m), -1, -1, -1)], 1)).flatten(1)
        return out + self.masked

    def _fourier(self, days):
        phase = days * self.freq
        return torch.cat([torch.sin(phase), torch.cos(phase)], -1)

    def _channels(self, support):
        """The weighted support (B, classes, z) as the network reads it, in two channels: its log posterior over the
        trained cells, floored at -60, and how far each cell lies below the best within ±5 redshift steps, floored at
        -50; each divided by the size of its floor, so that it lies between -1 and 0."""
        untrained = self.valid[0, 0] == 0
        lp = support.masked_fill(untrained, -torch.inf)
        lp = lp - torch.logsumexp(lp.flatten(1), 1)[:, None, None]
        floored = support.masked_fill(untrained, MASKED)
        pool = torch.nn.functional.max_pool1d(floored, FINE_CELLS, 1, FINE_CELLS // 2)
        fine = (floored - pool).clamp(FINE_FLOOR, 0)
        lp = lp.clamp(MAP_FLOOR, 0).masked_fill(untrained, MAP_FLOOR)
        return torch.stack([lp / -MAP_FLOOR, fine.masked_fill(untrained, FINE_FLOOR) / -FINE_FLOOR], 1)
