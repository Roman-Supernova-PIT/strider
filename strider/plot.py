"""The figure of a result (`strider.Classification.plot`), and with how it built up spectrum by spectrum
(`strider.Model.plot_accumulation`), drawn with matplotlib and cmasher's colour maps. docs/results.rst describes its
panels: (a) the spectra against the best fit, (b) the closest match against the runner-up, (c) the light curve, (d) the
probability map, (e) the class and redshift probabilities, (f) the build-up.
"""

import textwrap

import matplotlib
import numpy as np

from . import posterior
from .io import FEW_CLASSES, _name, _percent, _tier
from .posterior import SHORT_GROUPS, _cell_edges
from .preprocess import ROW_EDGES
from .registry import name_of

__all__ = ["figure", "pyplot"]

PAGE, FACE, BAND = "#FBF7EE", "#FDFAF3", "#F5EEDC"  # parchment: the page, the panels and the header's band
INK, LABEL, DETAIL = "#2B2118", "#5E4E3A", "#45382A"  # brown-black ink; the header's labels and details
RULES = ((0.42, 1.2), (0.465, 0.5), (1.245, 0.5), (1.29, 1.2))  # the header's rules: inches from its top, width
LEVEL_COLOURS = {"high": "#2F5233", "medium": "#8A6A14", "low": "#9B3A24"}  # forest, ochre, rust
TIER = {
    "green": LEVEL_COLOURS["high"],
    "yellow": LEVEL_COLOURS["medium"],
    "orange": "#B0601A",
    "red": LEVEL_COLOURS["low"],
}
CLASS_COLOURS = {  # by family: thermonuclear blues, hydrogen-rich reds, stripped-envelope purples, rare browns
    "Ia": "#2468A0",
    "Iax": "#0AC6D7",
    "91bg": "#465FE4",
    "IIP": "#C71B2B",
    "IIL": "#F2980A",
    "IIn": "#990F43",
    "IIb": "#E96B04",
    "Ib": "#CA59B5",
    "Ic": "#670BC0",
    "Ic-BL": "#C88DCC",
    "SLSN": "#A90891",
    "TDE": "#925001",
    "ILOT": "#968D1D",
    "KN": "#893603",
    "PISN": "#97720E",
}
OTHERS, UNNAMED = "#D9D9D9", "#7A6A58"  # the other classes summed; a class without a colour of its own
REDSHIFT, PEAK, TRUTH = "#D44207", "#3175C5", "#286044"  # (d)'s redshift and peak date; a true value
ROWS = np.sqrt(ROW_EDGES[1:] * ROW_EDGES[:-1])  # Å, the centre of each wavelength bin
STYLE = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "text.hinting": "no_hinting",  # the same text widths at any dpi and in any matplotlib version
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.6,
    "axes.grid": False,
    "xtick.direction": "out",
    "ytick.direction": "in",
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "figure.facecolor": PAGE,
    "savefig.facecolor": PAGE,
    "axes.facecolor": FACE,
    **dict.fromkeys(
        ("text.color", "axes.labelcolor", "axes.edgecolor", "axes.titlecolor", "xtick.color", "ytick.color"), INK
    ),
}
STEPS = [1, 2, 2.5, 5, 10]  # tick steps
TOP_PAD = 40  # points above the top row's panels for (a)'s observed wavelength and the keys of (b) and (c)
ROW_PAD = 14  # points above the middle row's panels: its titles level and clear of the colour bar's top label
RIGHT = 0.885  # the panels' right edge: room for (f)'s keys
GAP = 2.0  # points: the least gap between a label and what it must not touch
SHOWN, TALL = 8, 12  # (a) shows at most this many spectra, those of highest predicted S/N; on a tall panel, more
NEGLIGIBLE = 1e-6  # a model whose peak is below this share of the data's is drawn on the data's scale
DETAIL_LINES = 2  # lines of detail a header tile holds before the header grows
WIDTHS = {"Class": 1.0, "Group": 1.15, "Redshift": 0.9, "Peak date": 1.1, "Confidence": 1.0, "Data": 0.85}  # tiles
# what the header's numbers mean, under the panels: what the probabilities allow for, without a class prior given
# or with one, and what the confidence measures
KEY = (
    "Probabilities allow for how common each class is.",
    "Probabilities allow for the class probabilities given.",
    "Confidence: how clearly the spectra separate the closest match from the runner-up, before allowing for how "
    "common each class is.",
)
KEY_ROOM = 0.4  # inches under the panels for the key
# lines about one em apart in any matplotlib: 3.11 spaces them by the font's full height, earlier versions by the
# height of its letters
LINESPACING = 1.0 if tuple(int(part) for part in matplotlib.__version__.split(".")[:2]) >= (3, 11) else 1.2
POINT, BAR, TRUE_LINE = {"marker": "o", "ms": 3.5}, {"lw": 0.9}, {"color": TRUTH, "ls": "--", "lw": 0.9}


def pyplot():
    """matplotlib.pyplot, imported when a figure is drawn, with cmasher's colour maps."""
    import cmasher  # noqa: F401  (it registers its maps with matplotlib)
    import matplotlib.pyplot as plt

    return plt


def figure(result, name=None, steps=None, true_redshift=None, true_peak_mjd=None):
    """The figure of a result: the header and panels (a) to (e), and with ``steps`` (`strider.Model.classify_first`)
    and more than one spectrum panel (f), with any true values drawn in it. With four spectra or more, (a) runs down
    two rows."""
    plt = pyplot()
    if getattr(result, "_source", None) is None:
        raise ValueError(
            "this result has no figure: draw it from a result of Model.classify, or give classify_many "
            "a folder for plots"
        )
    count = len(result.spectra_used)
    steps = steps if count > 1 else None
    tiles, lines = _tiles(result), _warning_lines(result)
    grown = 0.15 * max(0, max(len(_wrapped(detail, label)) for label, *_, detail in tiles) - DETAIL_LINES)
    heading = 2.12 + grown + 0.22 * len(lines)
    height = heading + (9.0 if steps else 5.9) + KEY_ROOM
    hypothesis = _hypothesis(result)
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(7.2, height))
        grid = fig.add_gridspec(
            3 if steps else 2,
            3,
            height_ratios=[1, 0.95, 1.4] if steps else [1, 0.95],
            top=1 - heading / height,
            bottom=(0.45 + KEY_ROOM) / height,
            right=RIGHT,
            hspace=0.6,
            wspace=0.45,
        )
        tall = count >= 4
        _spectra(fig.add_subplot(grid[:2, 0] if tall else grid[0, 0]), result, hypothesis, TALL if tall else SHOWN)
        _versus(fig.add_subplot(grid[0, 1]), result)
        _light_curve(fig.add_subplot(grid[0, 2]), result, hypothesis)
        _probability_map(fig, grid[1, 1] if tall else grid[1, :2], result)
        _probabilities(fig, grid[1, 2], result)
        if steps:
            _accumulation(fig, grid[2, :], result, steps, true_redshift, true_peak_mjd)
        _tidy(fig)
        fig.canvas.draw()
        box = fig.get_tightbbox(fig.canvas.get_renderer())
        width = fig.get_figwidth()
        left, right = min(box.x0 / width, 0.02), max(box.x1 / width, 0.98)  # the whole card's width
        _heading(fig, result, name, tiles, lines, left, right, height, grown)
        key = "\n".join(textwrap.wrap(_key(result), 125))
        fig.text(box.x0 / width, (box.y0 - 0.06) / height, key, fontsize=8.5, color=LABEL, va="top")
        fig.canvas.draw()
    return fig


def _key(result):
    """The key under the panels, as `KEY` says it for the result."""
    return f"{KEY[bool(getattr(result, '_class_prior_given', False))]} {KEY[2]}"


def _colour(label):
    return CLASS_COLOURS.get(label, UNNAMED)


def _tone(grey):
    """A grey, 0 black to 1 white, as the same shade between the ink and the panel face."""
    from matplotlib.colors import to_hex, to_rgb

    return to_hex((1 - grey) * np.array(to_rgb(INK)) + grey * np.array(to_rgb(FACE)))


def _ink_on(fill):
    """The ink or the face colour, whichever reads on a fill."""
    from matplotlib.colors import to_rgb

    r, g, b = to_rgb(fill)
    return FACE if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.45 else _tone(0.1)


def _tiles(result):
    """The header's tiles, each a label, value, colour and detail of at most two lines: class, group, redshift, peak
    date, class confidence and data. The class and group give the next most likely after them."""
    ranked = result._ranked()
    (top, p), (second, q) = ranked[0], ranked[1] if len(ranked) > 1 else (None, 0.0)
    groups = sorted(result.group_probabilities.items(), key=lambda item: -item[1])
    other, r = groups[1] if len(groups) > 1 else (None, 0.0)  # the next group, as ``second`` the next class
    best, following = result.closest_match[0], result.runner_up_class
    if following is None:
        against = ["Only class allowed"]
    elif result.class_confidence == "not assessed" and result.flags.get("few_classes_trained"):
        against = [FEW_CLASSES.capitalize()]
    else:  # the closest match when not the top class, and the runner-up unless it is the top class beside it
        against = [] if best == top else [f"Closest match: {_name(best)}"]
        against += [] if best != top and following == top else [f"Runner-up: {_name(following)}"]
    level, chance = result.class_confidence, result.group_probability
    peak, spread = result._peak()
    redshift, spread_z = result._redshift()
    spectra, context = result._spectra()
    context = context.replace(" not measured", ": none")  # to fit the tile
    if result.spectra_given > len(result.spectra_used):  # to fit the tile, "6 of 16"
        spectra = spectra.removesuffix(" observed spectra")
    return [
        (
            "Class",
            f"{_name(top)} {_percent(p)}",
            TIER[_tier(p)],
            f"Next: {_name(second)} {_percent(q)}" if q >= 0.01 else "Others <1%",
        ),
        (
            "Group",
            f"{SHORT_GROUPS.get(result.group, result.group)} {_percent(chance)}",
            TIER[_tier(chance)],
            f"Next: {SHORT_GROUPS.get(other, other)} {_percent(r)}" if r >= 0.01 else "Others <1%",
        ),
        ("Redshift", redshift, INK, spread_z),
        ("Peak date", peak[0].upper() + peak[1:], INK, spread),
        ("Confidence", level.capitalize(), LEVEL_COLOURS.get(level, INK), "\n".join(against)),
        ("Data", spectra, INK, context.replace(" per 100 Å", "").replace(" observed", "").replace(", ", "\n")),
    ]


def _wrapped(detail, label):
    """A tile's detail as its lines, each part wrapped to the tile's width."""
    width = round(20 * WIDTHS[label])
    return [row for part in detail.split("\n") for row in textwrap.wrap(part, width, break_on_hyphens=False)]


def _warning_lines(result):
    """The warnings and the notes under the header, as the summary gives them, wrapped."""
    parts = [("Warnings: ", result.warnings), ("Notes: ", result._notes())]
    return [line for head, texts in parts if texts for line in textwrap.wrap(head + "; ".join(texts), 110)]


def _heading(fig, result, name, tiles, lines, left, right, height, grown):
    """The header: the name after a compass star, the model, the tiles (`WIDTHS`) between double rules, the warnings
    and notes."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    def y(inches):
        return 1 - inches / height

    renderer, to_figure = fig.canvas.get_renderer(), fig.transFigure.inverted()

    def extent(text):
        return text.get_window_extent(renderer).transformed(to_figure)

    model = fig.text(right, y(0.15), name_of(result.model), fontsize=8, color=LABEL, ha="right", va="top")
    title = str(name or "Transient")
    text = fig.text((left + right) / 2, y(0.3), title, fontsize=12, fontweight="bold", va="baseline", ha="center")
    while extent(text).x1 > extent(model).x0 - 0.1 / fig.get_figwidth() and len(title) > 8:
        title = title[:-2] + "…"  # a long name stops short of the model's
        text.set_text(title)
    _compass(fig, extent(text).x0 - 0.2 / fig.get_figwidth(), y(0.245), 0.105)
    bottom = 1.29 + grown
    band = Rectangle((left, y(bottom)), right - left, y(0.42) - y(bottom), transform=fig.transFigure, fc=BAND, lw=0)
    fig.add_artist(band)
    for at, width in RULES:
        at = at + grown if at > 1 else at
        fig.add_artist(Line2D([left, right], [y(at)] * 2, transform=fig.transFigure, color=INK, lw=width))
    share = np.array([WIDTHS[label] for label, *_ in tiles])
    starts = left + (right - left) * np.r_[0.0, np.cumsum(share)[:-1]] / share.sum()
    for x, (label, value, colour, detail) in zip(starts + 0.012, tiles):
        fig.text(x, y(0.49), _small_caps(label), fontsize=8.5, color=INK, va="top")
        fig.text(x, y(0.64), value, fontsize=13, fontweight="bold", color=colour, va="top")
        detail = "\n".join(_wrapped(detail, label))
        fig.text(x, y(0.89), detail, fontsize=9, color=DETAIL, va="top", linespacing=0.96 * LINESPACING)
    for k, line in enumerate(lines):
        fig.text(left, y(bottom + 0.1 + 0.22 * k), line, fontsize=8.5, color=LEVEL_COLOURS["low"], va="top")


def _title(ax, text, pad):
    ax.set_title(_small_caps(text), loc="left", pad=pad, fontsize=8.5, fontweight="bold", linespacing=LINESPACING)


def _small_caps(text, track=0.06):
    """Letter-spaced capitals, class names as written and line breaks kept."""
    letter, word = (rf"$\hspace{{{em}}}$" for em in (track, 3 * track))
    names = {part for label in CLASS_COLOURS for part in _name(label).split()}
    return "\n".join(
        f" {word}".join(w if w in names else letter.join(w.upper()) for w in line.split()) for line in text.split("\n")
    )


def _compass(fig, x, y, size):
    """An eight-point compass star centred at (x, y), in figure fractions, ``size`` inches to a long point's tip."""
    from matplotlib.patches import Polygon

    w, h = fig.get_size_inches()

    def at(r, angle):
        return x + size * r * np.cos(angle) / w, y + size * r * np.sin(angle) / h

    points = [(np.pi / 4 * (2 * k + 1), 0.58, 0.16) for k in range(4)] + [(np.pi / 2 * k, 1.0, 0.2) for k in range(4)]
    for angle, tip, shoulder in points:
        for side, fill in ((1, INK), (-1, BAND)):
            corners = [at(0, 0), at(tip, angle), at(shoulder, angle + side * np.pi / 4)]
            fig.add_artist(Polygon(corners, transform=fig.transFigure, fc=fill, ec=INK, lw=0.4, joinstyle="miter"))


def _hypothesis(result, label=None, cell=None):
    """The joint spectral fit's best hypothesis under B for class ``label`` at grid redshift ``cell`` (an index), by
    default the top class where the derived outputs are read: each spectrum's predicted flux, colour terms at their
    posterior mean, and its own brightness on the template with its error. None if the fit has none."""
    import torch

    from .spectral_fit import TRIAL_PHASES, _numpy

    model, found, output = result._source
    label = result.top_class if label is None else label
    fit, top = output["fit"], list(result.class_probabilities).index(label)
    if fit is None or (cell is None and result.derived_redshift is None):
        return None
    joint = model.joint_fit
    cell = int(np.argmin(np.abs(joint.grid - result.derived_redshift))) if cell is None else cell
    if fit.template[1, top, cell] < 0:
        return None
    prepared = joint.prepare(found.mjd, found.flux, found.error)
    key, first_phase = int(fit.template[1, top, cell]), float(fit.peak_phase[1, top, cell])
    date = int(np.argmin(np.abs(TRIAL_PHASES - first_phase)))
    z = float(joint.grid[cell])
    weights, phases = joint._phase_weights(prepared.dt, torch.tensor([1 + z], dtype=joint.dtype, device=joint.device))
    w, phase = _numpy(weights[0, date]), _numpy(phases[0, date])
    mu = joint.light_curve_template(cell, key)
    nu = _numpy(joint._nu[cell]).reshape(len(joint.centres), len(joint.keys))[:, key]
    light = _numpy(joint._light(top, slice(cell, cell + 1), phases)[0, date])
    y, ok = prepared.y, prepared.ok
    template = (w * nu) @ mu.T / prepared.w  # in units of the errors, as y is, at unit light-curve brightness
    used = ok * (template != 0)
    q = (used * template**2).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        brightness = np.where(q > 0, (used * template * y).sum(1) / q, np.nan)
        error = np.where(q > 0, 1 / np.sqrt(q), np.nan)
    shape = template * light[:, None]
    scale = max(np.sum(used * shape * y) / max(np.sum(used * shape**2), 1e-300), 0.0)
    predicted = scale * shape
    for v in range(len(predicted)):
        terms = np.stack([predicted[v] * joint._x, predicted[v] * joint._p2], 1) * used[v][:, None]
        if np.any(terms):
            normal = terms.T @ terms + np.eye(2) / joint.colour**2
            predicted[v] += terms @ np.linalg.solve(normal, terms.T @ (y[v] - predicted[v]))
    sigma = joint.profile[None] * prepared.w
    derived = model.derived
    return {
        "class": label,
        "z": z,
        "fit_peak": float(found.mjd[prepared.anchor]) - first_phase * (1 + z),
        "flux": np.asarray(found.flux, np.float64),
        "sigma": np.where(ok > 0, sigma, np.nan),
        "ok": ok > 0,
        "model": np.where(shape != 0, predicted * sigma, np.nan),
        "phase": phase,
        "brightness": brightness,
        "error": error,
        "days": derived.days,
        "curve": scale * _numpy(joint._curve[top, cell]),  # in the fit's units, as the brightness is
        "spread": derived.spread[top, cell],
    }


def _match_cell(result, label):
    """The grid redshift (an index) where class ``label`` matches the data best, within any redshift range given."""
    model, _, output = result._source
    free, tied, series = model._parts(output)
    score = posterior.match_score(
        free,
        tied,
        series,
        model.prior["training"],
        *model.weights,
        model.redshift_grid,
        redshift_bounds=result.redshift_range,
    )
    return int(np.argmax(score[list(result.class_probabilities).index(label)]))


def _why_not(result, label=None):
    if result.flags.get("fit_failed"):
        return "the joint fit failed"
    return f"no template for {_name(result.top_class if label is None else label)}"


def _spectra(ax, result, hypothesis, most=SHOWN):
    """(a) The spectra in the rest frame, earliest at the top, against the best class's template at each spectrum's
    phase, each scaled to the template's peak; at most ``most``, those the template predicts brightest. Up to `TALL`
    on a tall panel, further apart and with the noise clipped closer, so that neighbours keep apart."""
    if hypothesis is None:
        _, found, _ = result._source
        flux, error = np.asarray(found.flux, np.float64), np.asarray(found.error, np.float64)
        ok = np.isfinite(flux) & np.isfinite(error) & (np.nan_to_num(error) > 0)
        sigma, model, z = np.where(ok, error, np.nan), np.full_like(flux, np.nan), result.redshift
        power = np.sqrt(np.nansum((flux / sigma) ** 2, 1))
    else:
        flux, sigma, model, ok, z = (hypothesis[k] for k in ("flux", "sigma", "model", "ok", "z"))
        power = np.sqrt(np.nansum((model / sigma) ** 2, 1))
    rest = ROWS / (1 + z) / 1e4
    step, (bottom, top), room = (1.7, (-0.35, 1.45), (1.7, 0.75)) if most > SHOWN else (1.25, (-0.6, 1.6), (1.9, 1.05))
    shown = np.sort(np.argsort(-power, kind="stable")[:most])
    n = len(shown)
    phases = result.phase if result.phase is not None else (hypothesis or {}).get("phase")
    for row, j in enumerate(shown):
        on = ok[j]
        unit = _scale(model[j], flux[j][on])
        base = step * (n - 1 - row)
        values = (flux[j] - sigma[j], flux[j] + sigma[j], flux[j])
        low, high, line = (base + np.clip(v / unit, bottom, top) for v in values)
        ax.fill_between(rest[on], low[on], high[on], color=_tone(0.88), lw=0)
        ax.plot(rest[on], line[on], color=_tone(0.5), lw=0.5)
        if hypothesis is not None:
            ax.plot(rest, base + model[j] / unit, color=_colour(hypothesis["class"]), lw=0.9)
        if phases is not None and np.isfinite(phases[j]):
            ax.annotate(
                f"{round(float(phases[j])):+d} d".replace("-", "−"),  # rounded first: never −0
                (1, base + 0.3),
                xycoords=ax.get_yaxis_transform(),
                xytext=(3, 0),
                textcoords="offset points",
                fontsize=6.5,
                va="center",
                color=_tone(0.3),
            )
    if hypothesis is None:
        note = [f"Spectra at z = {z:.2f}:", _why_not(result)]
    else:
        note = [f"{_name(hypothesis['class'])} at z = {z:.2f}"]
    if n < len(flux):
        note.append(f"{n} of {len(flux)} spectra shown")
    ax.set(xlim=(rest[0], rest[-1]), ylim=(-0.8, step * (n - 1) + room[0] + room[1] * len(note)), yticks=[])
    ax.set_xlabel(r"Rest-frame wavelength ($\mu$m)")
    span = rest[-1] - rest[0]  # ticks every 0.1 µm where they fit, so the main lines are easy to place
    tick = next((s for s in (0.1, 0.2, 0.25, 0.5) if span / s <= 5.5), 1.0)
    ax.set_xticks(np.arange(np.ceil(rest[0] / tick - 1e-9) * tick, rest[-1] + 1e-9, tick))
    ax.annotate(
        "\n".join(note),
        (0, 1),
        xycoords="axes fraction",
        xytext=(3, -3),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=6.5,
        color=_tone(0.2),
        linespacing=LINESPACING,
    )
    observed = ax.secondary_xaxis("top", functions=(lambda x: x * (1 + z), lambda x: x / (1 + z)))
    observed.set_xlabel(r"Observed wavelength ($\mu$m)", labelpad=6)
    observed.set_xticks([1.0, 1.5])
    _title(ax, "(a) Spectra and best fit", TOP_PAD)


def _versus(ax, result):
    """(b) The closest match and the runner-up, each at the redshift where it matches best and scaled to the spectrum
    by its weighted least-squares brightness, so that their shapes compare, as the shape score compares them; on the
    spectrum where they differ most, in the observed frame. A class with no prediction there is named in the key."""
    from matplotlib.lines import Line2D

    _title(ax, "(b) Match and runner-up", TOP_PAD)
    labels = [label for label in (result.closest_match[0], result.runner_up_class) if label is not None]
    hypotheses = [_hypothesis(result, label, _match_cell(result, label)) for label in labels]
    given = [h for h in hypotheses if h is not None]
    if not given:
        reason = f"No fit to compare:\n{_why_not(result, labels[0])}"
        ax.text(0.5, 0.5, reason, transform=ax.transAxes, ha="center", va="center", linespacing=LINESPACING)
        ax.set(xticks=[], yticks=[])
        return
    flux, sigma, ok = (given[0][key] for key in ("flux", "sigma", "ok"))
    fitted = [None if h is None else _shape_fitted(h["model"], flux, sigma, ok) for h in hypotheses]
    present = [np.zeros(len(flux), bool) if f is None else np.isfinite(f).any(1) for f in fitted]
    with np.errstate(invalid="ignore"):
        if len(fitted) > 1 and (present[0] & present[1]).any():  # where the two differ most
            power = np.where(present[0] & present[1], np.nansum(((fitted[0] - fitted[1]) / sigma) ** 2, 1), -1.0)
        else:  # the match alone, else the runner-up alone, else the data, where brightest
            n = next((n for n, there in enumerate(present) if there.any()), None)
            shown, there = (flux, True) if n is None else (fitted[n], present[n])
            power = np.where(there, np.nansum((shown / sigma) ** 2, 1), -1.0)
    j = int(np.argmax(power))
    on, observed = ok[j], ROWS / 1e4
    first = next((f[j] for f, there in zip(fitted, present) if there[j]), np.full(len(observed), np.nan))
    unit = _scale(first[on], flux[j][on])
    ax.fill_between(
        observed[on], ((flux[j] - sigma[j]) / unit)[on], ((flux[j] + sigma[j]) / unit)[on], color=_tone(0.88), lw=0
    )
    ax.plot(observed[on], (flux[j] / unit)[on], color=_tone(0.5), lw=0.5)
    keys = []
    for label, h, f, there in zip(labels, hypotheses, fitted, present):
        if h is None:
            keys.append((Line2D([], [], ls="none"), f"{_name(label)}: no template"))
        elif not there[j]:
            keys.append((Line2D([], [], ls="none"), f"{_name(label)}: no prediction at its best date"))
        else:
            (line,) = ax.plot(observed, f[j] / unit, color=_colour(label), lw=1)
            keys.append((line, f"{_name(label)}, z = {h['z']:.2f}"))
    ax.legend(
        *zip(*keys),
        loc="lower left",
        bbox_to_anchor=(0, 1),
        title=f"Spectrum {result.spectra_used[j] + 1} of {result.spectra_given}",
        alignment="left",
        fontsize=7,
        title_fontsize=7,
        frameon=False,
        handlelength=1.2,
        borderaxespad=0.2,
    )
    ax.set(xlim=(observed[on][0], observed[on][-1]), ylim=(-0.6, 1.9), yticks=[])
    ax.set_xlabel(r"Observed wavelength ($\mu$m)")


def _shape_fitted(model, flux, sigma, ok):
    """A model (spectra, bins) scaled to each spectrum by its inverse-variance weighted least-squares brightness, at
    least 0; all NaN for a spectrum it predicts nothing of, being NaN or 0 on every bin used."""
    with np.errstate(invalid="ignore", divide="ignore"):
        use = ok & np.isfinite(model) & (model != 0)
        weight = np.where(use, 1.0 / sigma**2, 0.0)
        m, y = np.where(use, model, 0.0), np.where(use, flux, 0.0)
        q = (weight * m * m).sum(1)
        brightness = np.clip((weight * m * y).sum(1) / np.where(q > 0, q, 1.0), 0.0, None)
    return np.where((q > 0)[:, None], brightness[:, None] * model, np.nan)


def _scale(model, data):
    """What a spectrum is drawn relative to: the model's peak, or the data's where the model is missing or negligible
    against them (its peak below `NEGLIGIBLE` of theirs); 1 if both are 0."""
    peak = np.nanmax(np.abs(model)) if np.isfinite(model).any() else 0.0
    largest = np.nanmax(np.abs(data)) if np.isfinite(data).any() else 0.0
    return float(peak if peak > NEGLIGIBLE * largest else largest or 1.0)


def _light_curve(ax, result, hypothesis):
    """(c) Each spectrum's brightness on the best template against the class's light curve with its 3σ spread, in
    days from the peak date; a point is open where poorly measured. The curve is named in the top right corner, or
    above the panel when the peak date's range reaches the right half."""
    _title(ax, "(c) Light curve", TOP_PAD)
    if hypothesis is None:
        reason = f"No light curve:\n{_why_not(result)}"
        ax.text(0.5, 0.5, reason, transform=ax.transAxes, ha="center", va="center", linespacing=LINESPACING)
        ax.set(xticks=[], yticks=[])
        return
    h = hypothesis
    _, found, _ = result._source
    peak = result.peak_mjd if result.peak_mjd is not None else h["fit_peak"]
    unit = h["curve"].max() if h["curve"].max() > 0 else 1.0
    days = found.mjd - peak
    if result.peak_mjd is not None:
        ax.axvspan(-result.peak_mjd_err_low, result.peak_mjd_err_high, color=_tone(0.88), lw=0, zorder=-10)
        ax.axvline(0, color=_tone(0.25), lw=0.7, ls="--")
    ax.axhline(0, color=_tone(0.53), lw=0.5, zorder=-5)
    line, along = _colour(h["class"]), h["days"] * (1 + h["z"]) + h["fit_peak"] - peak
    width = 3 * np.sqrt(h["spread"])
    ax.plot(along, h["curve"] / unit, color=line, lw=1)
    low, high = h["curve"] * (1 - width) / unit, h["curve"] * (1 + width) / unit
    ax.fill_between(along, low, high, color=line, alpha=0.15, lw=0)
    a, sa = h["brightness"], h["error"]
    seen = np.isfinite(a)
    loose = seen & ((sa >= np.abs(a)) | (a <= 0))
    for these, fill in ((seen & ~loose, _tone(0.25)), (loose, FACE)):
        ax.errorbar(
            days[these],
            a[these] / unit,
            sa[these] / unit,
            fmt="o",
            ms=3,
            mfc=fill,
            mec=_tone(0.25),
            mew=0.7,
            color=_tone(0.25),
            elinewidth=0.6,
            capsize=0,
        )
    firm = seen & ~loose
    top = np.nanmax(np.r_[1.0, (a[firm] + sa[firm]) / unit]) if firm.any() else 1.0
    ax.set(
        xlim=(min(days.min(), 0) - 8, max(days.max(), 30) + 12),
        ylim=(-0.3, min(max(1.35, 1.15 * top), 2.5)),
        xlabel="Days from peak (observer frame)",
        ylabel="Relative brightness",
    )
    _inner_ticks(ax, top=True)
    low, high = ax.get_xlim()
    corner = result.peak_mjd is None or (result.peak_mjd_err_high - low) / (high - low) < 0.5  # clear of the range
    ax.annotate(
        f"{_name(h['class'])} light curve",
        (1, 1) if corner else (0, 1),
        xycoords="axes fraction",
        xytext=(-3, -3) if corner else (0, 3),
        textcoords="offset points",
        ha="right" if corner else "left",
        va="top" if corner else "bottom",
        fontsize=6.5,
        color=_tone(0.2),
    )


def _joint(result):
    """(classes, redshifts) the probability of each class and redshift."""
    probability = np.array(list(result.class_probabilities.values()))[:, None]
    return np.nan_to_num(result.class_redshift_posterior) * probability


def _probability_map(fig, spec, result):
    """(d) Every class at every redshift, relative to the most probable class and redshift on a log scale from 10⁻⁴,
    the main redshift ringed."""
    from matplotlib.colors import LogNorm

    values = _joint(result)
    classes = list(result.class_probabilities)
    sub = spec.subgridspec(1, 3, width_ratios=[1, 0.025, 0.12], wspace=0.03)
    ax = fig.add_subplot(sub[0])
    edges = _cell_edges(result.redshift_grid)
    mesh = ax.pcolormesh(
        edges,
        np.arange(len(classes) + 1) - 0.5,
        np.clip(values / max(values.max(), 1e-300), 1e-4, 1.0),
        cmap="cmr.ember",
        norm=LogNorm(1e-4, 1.0),
        shading="flat",
        rasterized=True,
    )
    shown = np.flatnonzero((values >= 1e-4 * values.max()).any(0)) if values.max() > 0 else []
    if len(shown):
        low, high = edges[shown[0]], edges[shown[-1] + 1]
        margin = max(0.1, 0.1 * (high - low))
        ax.set_xlim(max(edges[0], low - margin), min(edges[-1], high + margin))
    ax.set_ylim(len(classes) - 0.5, -0.5)
    ax.set_yticks(range(len(classes)), classes, fontsize=6)
    ax.tick_params(axis="y", length=0)
    cell = int(np.abs(result.redshift_grid - result.redshift).argmin())
    ring = {"ms": 9, "mfc": "none", "mec": "white", "mew": 1.6, "clip_on": False}
    ax.plot(result.redshift, int(np.argmax(values[:, cell])), "o", **ring)
    ax.set_xlabel("Redshift")
    _title(ax, "(d) Class and redshift", ROW_PAD)
    bar = fig.colorbar(mesh, cax=fig.add_subplot(sub[1]))
    bar.ax.tick_params(labelsize=7)
    bar.set_label("Relative probability", fontsize=8)


def _probabilities(fig, spec, result):
    """(e) The three most likely classes, and the redshift probability of all classes and of the top class, the
    central 68% shaded."""
    above, below = spec.subgridspec(2, 1, hspace=0.75, height_ratios=[0.75, 1])
    ax = fig.add_subplot(above)
    ranked = result._ranked()[:3][::-1]
    ax.barh(range(len(ranked)), [p for _, p in ranked], color=[_colour(label) for label, _ in ranked], height=0.6)
    ax.set_yticks(range(len(ranked)), [_name(label) for label, _ in ranked])
    for at, (_, p) in enumerate(ranked):
        ax.text(p + 0.03, at, _percent(p), va="center", ha="left", fontsize=8)
    ax.set(xlim=(0, 1.3), xticks=[0, 0.5, 1])
    ax.tick_params(axis="y", length=0)
    _title(ax, "(e) Class probabilities", ROW_PAD)
    ax = fig.add_subplot(below)
    grid, widths = result.redshift_grid, result.redshift_cell_widths
    low, high = result.redshift - result.redshift_err_low, result.redshift + result.redshift_err_high
    reach = max(0.1, 1.5 * (high - low))
    view = (grid >= low - reach) & (grid <= high + reach)
    density = result.redshift_posterior / widths
    peak = density[view].max() if view.any() and density[view].max() > 0 else 1.0
    shade = view & (grid >= low) & (grid <= high)
    ax.fill_between(grid[shade], 0, density[shade] / peak, color=_tone(0.47), alpha=0.3, lw=0)
    ax.plot(grid[view], density[view] / peak, color=_tone(0.47), lw=0.6, label="All classes")
    top = list(result.class_probabilities).index(result.top_class)
    alone = _joint(result)[top] / widths
    ax.plot(grid[view], alone[view] / peak, color=_colour(result.top_class), lw=1, label=_name(result.top_class))
    ax.legend(
        loc="upper center", ncol=2, fontsize=7, frameon=False, handlelength=1.2, columnspacing=1.2, borderaxespad=0.2
    )
    ax.set(ylim=(0, 1.5), yticks=[])
    ax.set_xlabel("Redshift")
    _title(ax, "Redshift probability", None)


def _accumulation(fig, spec, result, steps, true_redshift, true_peak_mjd):
    """(f) After each set of first spectra, on one time axis: the stacked probabilities of the final three most likely
    classes and the others, the redshift and the peak date, any true values dashed."""
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D

    counts = sorted(steps)
    results = [steps[k] for k in counts]
    first = result.spectrum_mjd[0]
    t = np.array([r.spectrum_mjd[-1] - first for r in results])
    gap = np.median(np.diff(t)) if len(t) > 1 else 10.0
    edges = np.r_[t, t[-1] + max(gap, 5.0)]
    xlim = (edges[0] - 0.015 * (edges[-1] - edges[0]), edges[-1])
    rows = spec.subgridspec(3, 1, hspace=0)
    ax = [fig.add_subplot(rows[0])]
    ax += [fig.add_subplot(rows[j], sharex=ax[0]) for j in (1, 2)]

    classes = list(result.class_probabilities)
    probabilities = np.array([[r.class_probabilities[c] for c in classes] for r in results])
    order = list(np.argsort(-probabilities[-1], kind="stable")[:3])
    parts = [probabilities[:, k] for k in order] + [1 - probabilities[:, order].sum(1)]
    x = np.repeat(edges, 2)[1:-1]
    ax[0].set(xlim=xlim, ylim=(0, 1))
    base = np.zeros(len(t))
    for part, label in zip(parts, [classes[k] for k in order] + [None]):
        height = np.clip(part, 0, 1)
        fill = OTHERS if label is None else _colour(label)
        name = "Other classes" if label is None else _name(label)
        ax[0].fill_between(x, np.repeat(base, 2), np.repeat(base + height, 2), color=fill, ec=FACE, lw=0.6, label=name)
        if label is not None and height[-1] >= 0.12:
            end = edges[-1] - 0.01 * (edges[-1] - edges[0])
            text = ax[0].text(end, base[-1] + height[-1] / 2, name, fontsize=6.5, ha="right", va="center")
            text.set_color(_ink_on(fill))
            if not _inside(ax[0], text, base, base + height, edges):
                text.remove()
        base = base + height
    ax[0].set_ylabel("Class\nprobability", fontsize=8, linespacing=LINESPACING)
    sure = np.flatnonzero(probabilities[:, classes.index(result.top_class)] >= 0.9)
    if len(sure):
        k = sure[0]
        exact = counts[k] == 1 or (k > 0 and counts[k - 1] == counts[k] - 1)
        number = results[k].spectra_used[-1] + 1  # the latest spectrum by then, by its number in the input
        ax[0].plot(t[k], 1.0, "v", ms=5, color=_tone(0.0), clip_on=False, zorder=5)
        ax[0].set_title(
            f"$\\blacktriangledown$ {_name(result.top_class)} probability reaches 90% "
            f"{'at' if exact else 'by'} spectrum {number}",
            loc="right",
            fontsize=7.5,
        )
    key = {"loc": "upper left", "bbox_to_anchor": (1.01, 1.0), "fontsize": 7, "frameon": False, "borderaxespad": 0}
    ax[0].legend(handlelength=1, **key)

    redshifts = np.array([r.redshift for r in results])
    ranges = np.array([(r.redshift - r.redshift_err_low, r.redshift + r.redshift_err_high) for r in results])
    _estimates(ax[1], t, redshifts, ranges, true_redshift, 0.05, REDSHIFT, floor=0.0)
    ax[1].set_ylabel("Redshift", fontsize=8)
    peaks = np.array([np.nan if r.peak_mjd is None else r.peak_mjd - first for r in results])
    spans = np.array(
        [
            (np.nan, np.nan) if r.peak_mjd is None else (p - r.peak_mjd_err_low, p + r.peak_mjd_err_high)
            for r, p in zip(results, peaks)
        ]
    )
    _estimates(ax[2], t, peaks, spans, None if true_peak_mjd is None else true_peak_mjd - first, 3.0, PEAK)
    ax[2].set_ylabel("Day of peak", fontsize=8)
    ax[2].set(xlim=xlim, xlabel="Days since first spectrum")
    every = np.asarray(result.spectrum_mjd) - first
    marks = ax[2].get_xaxis_transform()
    ax[2].plot(every, np.zeros(len(every)), "|", ms=5, color=_tone(0.35), transform=marks, clip_on=False)

    neutral = {"ls": "none", "color": _tone(0.35)}  # one key for both rows
    estimate = (Line2D([], [], marker="|", ms=9, mew=BAR["lw"], **neutral), Line2D([], [], **POINT, **neutral))
    keys, labels = [estimate], ["Estimate,\n68% range"]
    if true_redshift is not None or true_peak_mjd is not None:
        keys, labels = [*keys, Line2D([], [], **TRUE_LINE)], [*labels, "True value"]
    ax[1].legend(keys, labels, handler_map={tuple: HandlerTuple(ndivide=1)}, handlelength=1.2, **key)
    fig.align_ylabels(ax)
    for row in ax[:2]:
        row.tick_params(axis="x", labelbottom=False, length=0)
    above = ax[0].twiny()
    marked = sorted({int(round(i)) for i in np.linspace(0, len(counts) - 1, min(len(counts), 5))})
    above.set(xlim=ax[0].get_xlim(), xticks=[t[i] for i in marked])
    above.set_xticklabels([str(counts[i]) for i in marked], fontsize=7)
    above.set_xlabel("Number of spectra", fontsize=8, labelpad=5)
    for row, crowded in zip(ax, ({"bottom": True}, {"bottom": True, "top": True}, {"top": True})):
        _inner_ticks(row, **crowded)
    _title(ax[0], "(f) Spectrum by spectrum", 32)


def _estimates(ax, x, best, band, truth, least, colour, floor=-np.inf):
    """A row of (d): each estimate with its uncertainty as a faded bar. The view holds every point, the truth and bars
    up to 3 times the median half-width, with a margin of at least ``least``; a longer bar runs off the edge."""
    known = np.isfinite(best)
    if not known.any():
        ax.text(0.5, 0.5, "Not measured", transform=ax.transAxes, ha="center", va="center", fontsize=7)
        return
    half = (band[:, 1] - band[:, 0]) / 2
    typical = known & (half <= 3 * np.nanmedian(half))
    view = np.r_[best[known], band[typical].ravel(), [] if truth is None else [truth]]
    lo, hi = view.min(), view.max()
    pad = max(least, 0.1 * (hi - lo))
    ax.vlines(x[known], band[known, 0], band[known, 1], color=colour, alpha=0.4, zorder=3, **BAR)
    ax.plot(x[known], best[known], ls="none", color=colour, zorder=4, **POINT)
    if truth is not None:
        ax.axhline(truth, zorder=2, **TRUE_LINE)
    ax.set_ylim(max(floor, lo - pad), hi + pad)


def _inside(ax, text, low, high, edges):
    """Whether a drawn text lies `GAP` inside the band ``low`` to ``high`` (per column between ``edges``)."""
    box = text.get_window_extent(ax.figure.canvas.get_renderer()).padded(GAP / 2 * ax.figure.dpi / 72)
    box = box.transformed(ax.transData.inverted())
    under = (edges[1:] > box.x0) & (edges[:-1] < box.x1)
    return bool((low[under] <= box.y0).all() and (high[under] >= box.y1).all())


def _inner_ticks(ax, bottom=False, top=False, clear=7):
    """At most five y ticks in view, none within ``clear`` points of a crowded edge, so their labels stay off it."""
    from matplotlib.ticker import MaxNLocator

    lo, hi = ax.get_ylim()
    pad = clear / 72 / (ax.get_position().height * ax.figure.get_figheight()) * (hi - lo)
    ticks = MaxNLocator(5, steps=STEPS).tick_values(lo, hi)
    ax.set_yticks(ticks[(ticks >= lo + (pad if bottom else 0)) & (ticks <= hi - (pad if top else 0))])


def _tidy(fig):
    """At most about five labelled ticks on each linear axis, and no minor ticks."""
    from matplotlib.ticker import AutoLocator, MaxNLocator

    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if axis.get_scale() == "linear" and type(axis.get_major_locator()) is AutoLocator:
                axis.set_major_locator(MaxNLocator(5, steps=STEPS))
        ax.minorticks_off()
