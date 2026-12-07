"""Combine the three scores, the time-series network's and the joint spectral fit's two, into the class
probabilities, the redshift posterior and the class confidence. See docs/how_it_works.rst.

Scores and posteriors are (classes, z) float64 in natural log, -inf where the model has no training transients. Each
grid redshift stands for a cell reaching halfway to its neighbours (`cell_widths`); probabilities are per cell. With A
and B the joint spectral fit's shape and light-curve scores, E their weighted sum (`fit_parts`) and log P_net the
network score, the match score is a E + w log P_net, with the model's weights a and w.
`fuse` adds the training prior to it, and `summarise` replaces that with the survey prior.
"""

import numpy as np

__all__ = [
    "redshift_grid",
    "cell_widths",
    "fit_parts",
    "fuse",
    "match_score",
    "match",
    "class_groups",
    "prior_change",
    "host_redshift_log_prior",
    "redshift_range_log_prior",
    "redshift_density_log_prior",
    "change_prior",
    "quantile",
    "central_interval",
    "window_probability",
    "redshift_peaks",
    "class_redshifts",
    "summarise",
]

# share of a host redshift's prior spread flat over the grid, for a wrong host galaxy or a failed photometric redshift
HOST_OUTLIER = 0.05
# half-width of the window a redshift's probability is quoted in: the outlier cut, |dz| > 0.1
WINDOW = 0.1
# posterior values this close, as a share of the highest, are equal: machines round the last digits differently
# (about 1e-15), which must not choose a redshift peak on a flat posterior
TIED = 1e-9
# A and B, each alone, disagree on the redshift if their best redshifts are MODE_SEPARATION or more apart in
# ln(1 + z); each is informative if its best class leads by INFORMATIVE or more
MODE_SEPARATION, INFORMATIVE = 0.05, 1.0
DAMAGED = "the package is damaged. Download it again"
# the groups of classes: their probabilities, the group confidence and the match quality read them; a class in none
# is a group of its own
GROUPS = {
    "SN Ia": ("Ia",),
    "Peculiar Ia": ("91bg", "Iax"),
    "SN II": ("IIP", "IIL", "IIn"),
    "Stripped-envelope": ("IIb", "Ib", "Ic", "Ic-BL"),
    "Rare": ("SLSN", "TDE", "ILOT", "KN", "PISN"),
}
SHORT_GROUPS = {"Peculiar Ia": "Pec. Ia", "Stripped-envelope": "Stripped"}  # where a full name does not fit
# the groups' names in the match reference of packages made before STRIDER 0.5.0
FORMER_GROUPS = {
    "peculiar SN Ia": "Peculiar Ia",
    "hydrogen-rich SN II": "SN II",
    "stripped-envelope": "Stripped-envelope",
    "rare classes": "Rare",
}


def redshift_grid(settings):
    """The candidate redshifts (float32) from the ``model`` settings of ``model_config.json``, uniform in z or in
    ln(1 + z)."""
    low, high, bins = settings["redshift_min"], settings["redshift_max"], settings["redshift_bins"]
    if settings["redshift_spacing"] == "log1p":
        return np.expm1(np.linspace(np.log1p(low), np.log1p(high), bins)).astype(np.float32)
    return np.linspace(low, high, bins, dtype=np.float32)


def cell_widths(grid):
    """Widths of the redshift cells (float32): each reaches halfway to its neighbours, and the end cells stop at the
    grid's ends."""
    return np.diff(_cell_edges(grid)).astype(np.float32)


def _cell_edges(grid):
    grid = np.asarray(grid, dtype=np.float64)
    return np.concatenate([grid[:1], 0.5 * (grid[:-1] + grid[1:]), grid[-1:]])


def _cell_shares(edges, low, high):
    """The share of each redshift cell between ``low`` and ``high``."""
    return np.clip(np.minimum(edges[1:], high) - np.maximum(edges[:-1], low), 0.0, None) / np.diff(edges)


def fit_parts(free, tied, exposure, ratio, exposure_scale, floor):
    """A (``free``) and B (``tied``) as the fusion weighs them: each divided by 1 + I / I0 (``exposure`` over
    ``exposure_scale``), which softens them for a bright transient, A then times ``ratio`` and B under the class floor
    (`_class_floor`). Their sum is E; -inf stays -inf."""
    damping = 1.0 + exposure / exposure_scale
    with np.errstate(invalid="ignore"):
        return ratio * np.asarray(free, dtype=np.float64) / damping, _class_floor(
            np.asarray(tied, dtype=np.float64) / damping, floor
        )


def _class_floor(score, floor):
    """Each class's score lifted by log(1 + exp(best - floor - its best)), keeping its redshift shape: with a chance
    of about e^-floor its templates do not stand for the transient, and it then scores ``floor`` below the best."""
    best = np.where(np.isfinite(score), score, -np.inf).max(axis=1, keepdims=True)
    with np.errstate(invalid="ignore"):
        return score + np.where(np.isfinite(best), np.logaddexp(0.0, best.max() - floor - best), 0.0)


def _weighted(score, weight):
    """``weight`` times ``score``, -inf where the score is -inf whatever the weight."""
    score = np.asarray(score, dtype=np.float64)
    return np.where(np.isneginf(score), -np.inf, weight * score)


def fuse(fit, time_series, training, fit_weight, time_series_weight):
    """The log posterior under the training prior π, a E + log π + w log P_net normalised, from ``fit`` E,
    ``time_series`` log P_net and ``training`` log π; -inf where π is 0 or either part is -inf."""
    trained = np.isfinite(training)
    with np.errstate(invalid="ignore"):
        fused = (
            _weighted(fit, fit_weight) + np.where(trained, training, 0.0) + _weighted(time_series, time_series_weight)
        )
    fused = np.where(trained & np.isfinite(fused), fused, -np.inf)
    if not np.isfinite(fused).any():
        raise ValueError(
            "no class and redshift with training transients has a score from both the joint spectral fit "
            "and the time-series network"
        )
    return _normalise(fused)


def match_score(
    free, tied, time_series, training, fit_weight, time_series_weight, grid, *, classes=None, redshift_bounds=None
):
    """The match score a E + w log P_net (E = ``free`` + ``tied``), (classes, z), on the trained cells within
    ``classes`` ((classes,) bool) and ``redshift_bounds`` (low, high); -inf elsewhere."""
    allowed = _allowed(training, grid, classes, redshift_bounds)
    time_series = np.asarray(time_series, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        fit = np.asarray(free, dtype=np.float64) + np.asarray(tied, dtype=np.float64)
        score = fit_weight * fit + time_series_weight * time_series
    return np.where(allowed & np.isfinite(fit) & np.isfinite(time_series), score, -np.inf)


def match(
    free,
    tied,
    time_series,
    training,
    fit_weight,
    time_series_weight,
    grid,
    levels,
    *,
    classes=None,
    redshift_bounds=None,
    groups=None,
):
    """The best match before any prior, and the class confidence.

    The match score (`match_score`) is read on the trained cells within ``classes`` ((classes,) bool) and
    ``redshift_bounds`` (low, high). The confidence gap is how far the best class leads the best
    other class allowed, each at its own best redshift; ``levels`` turn it into high, medium or low. With ``groups``
    (`class_groups`) the group confidence is read the same way, against the best class outside the best match's
    group. The shape and light-curve scores disagree when A and B, each alone on every trained class in the range, are
    informative and pick different classes or redshifts. The class each score prefers is read like the best match,
    each score on its own.

    Returns
    -------
    dict
        ``best_class``, ``best_redshift``, ``next_best_class`` (None with no other class allowed),
        ``confidence_gap``, ``class_confidence``, ``group_confidence_gap``, ``group_confidence``, ``warnings``,
        ``warning_codes`` and ``preferred_classes``, the class the time-series network, A and B each prefer (None
        where a score has no allowed cell).
    """
    x = np.log1p(np.asarray(grid, dtype=np.float64))
    scored = np.isfinite(training)
    if redshift_bounds is not None:
        scored = scored & np.isfinite(redshift_range_log_prior(grid, *redshift_bounds))
    score = match_score(
        free,
        tied,
        time_series,
        training,
        fit_weight,
        time_series_weight,
        grid,
        classes=classes,
        redshift_bounds=redshift_bounds,
    )
    if not np.isfinite(score).any():
        raise ValueError("no class allowed has training transients within the redshift range; allow more of them")
    best, k = _best(score)
    following, gap = _next_best(score, best)
    if not np.isfinite(score[following]).any():
        following, gap = None, np.nan
    warnings, codes = [], []
    alone = [np.where(scored, _weighted(part, fit_weight), -np.inf) for part in (free, tied)]
    (free_class, free_z), (tied_class, tied_z) = (_best(part) for part in alone)
    informative = all(_next_best(part, top)[1] >= INFORMATIVE for part, top in zip(alone, (free_class, tied_class)))
    if informative and (free_class != tied_class or abs(x[free_z] - x[tied_z]) >= MODE_SEPARATION):
        warnings.append("shape and light-curve scores disagree")
        codes.append("shape_light_curve_disagree")
    group_gap = np.nan
    if groups is not None:
        top = score.max(axis=1)
        outside = np.where([name != groups[best] for name in groups], top, -np.inf).max()
        group_gap = float(top[best] - outside) if np.isfinite(outside) else np.nan
    allowed = _allowed(training, grid, classes, redshift_bounds)
    return {
        "best_class": best,
        "best_redshift": _inside(grid[k], redshift_bounds),
        "next_best_class": following,
        "confidence_gap": gap,
        "class_confidence": _level(gap, levels),
        "group_confidence_gap": group_gap,
        "group_confidence": None if groups is None else _level(group_gap, levels),
        "warnings": warnings,
        "warning_codes": codes,
        "preferred_classes": [_preferred(part, allowed) for part in (time_series, free, tied)],
    }


def _allowed(training, grid, classes=None, redshift_bounds=None):
    """The trained cells within ``classes`` ((classes,) bool) and ``redshift_bounds`` (low, high)."""
    allowed = np.isfinite(training)
    if redshift_bounds is not None:
        allowed = allowed & np.isfinite(redshift_range_log_prior(grid, *redshift_bounds))
    if classes is not None:
        allowed = allowed & np.asarray(classes, dtype=bool)[:, None]
    return allowed


def _preferred(score, allowed):
    """The class a score prefers on the ``allowed`` cells, each class at its own best redshift; None with no finite
    score there."""
    score = np.asarray(score, dtype=np.float64)
    score = np.where(allowed & np.isfinite(score), score, -np.inf)
    return _best(score)[0] if np.isfinite(score).any() else None


def class_groups(classes):
    """Each class's group of `GROUPS`, by name; a class in none is a group of its own."""
    return [next((group for group, members in GROUPS.items() if name in members), name) for name in classes]


def _level(gap, levels):
    """A gap as ``high``, ``medium`` or ``low`` at ``levels``; ``not assessed`` with nothing to compare with (NaN)."""
    if not np.isfinite(gap):
        return "not assessed"
    return "high" if gap >= levels["high"] else "medium" if gap >= levels["medium"] else "low"


def _inside(redshift, bounds):
    """A grid redshift, moved to the nearer end of ``bounds`` (low, high) if it lies outside them."""
    return float(redshift if bounds is None else np.clip(redshift, *bounds))


def _best(score):
    """The indices (class, grid redshift) of the highest score."""
    c, k = np.unravel_index(np.argmax(score), score.shape)
    return int(c), int(k)


def _next_best(score, best):
    """The best class other than ``best``, each at its own best redshift, and how far ``best`` is ahead of it."""
    top = score.max(axis=1)
    other = int(np.argmax(np.delete(top, best)))
    other += other >= best
    return other, float(top[best] - top[other])


def prior_change(priors, classes, grid, widths):
    """How the survey prior of ``priors.json`` changes the training prior, each (classes, z): ``survey``, log(survey /
    training), 0 where a class has no training mass; ``equal_classes``, the same with every class equally common; and
    ``training`` and ``survey_mass``, the log of each prior in each cell, -inf where 0. A subtype never trained on at
    a redshift adds nothing to the survey prior there."""
    subtypes = priors["fine_to_output"]
    names = list(subtypes)
    unknown = sorted(set(subtypes.values()) - set(classes))
    if unknown:
        raise ValueError(f"priors.json maps subtypes onto {unknown}, which are not classes of this model; " + DAMAGED)
    training = _subtype_density(priors["training_population"]["fine"], names, grid, widths)
    survey = _subtype_density(priors["survey"]["fine"], names, grid, widths)
    member = np.array([[subtypes[name] == output for name in names] for output in classes], dtype=np.float64)
    p_train = member @ training
    trained = member @ np.where(training > 0.0, survey, 0.0)
    mix = np.array([float(priors["survey"]["class_fraction"][name]) for name in classes])
    absent = [name for name, share in zip(classes, mix) if not share > 0.0]
    if absent:
        raise ValueError(
            f"priors.json gives {', '.join(absent)} no share of the survey prior; the equal-prior "
            "probabilities divide by each class's share, so every class needs one"
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        survey_change = np.log(np.where(p_train > 0.0, trained / p_train, 1.0))
    equal_classes = survey_change - np.log(mix / mix.sum())[:, None]
    widths = np.asarray(widths, dtype=np.float64)
    with np.errstate(divide="ignore"):
        training, survey_mass = np.log(p_train * widths), np.log(trained * widths)
    return {
        "survey": survey_change,
        "equal_classes": equal_classes,
        "training": training,
        "survey_mass": survey_mass,
    }


def _subtype_density(part, names, grid, widths):
    """Each subtype's density p(s) n(z | s) on the grid, (subtypes, z), from one prior of ``priors.json`` (``part``,
    the training or the survey prior); all zeros for a subtype absent from it or with no redshift mass."""
    grid, widths = np.asarray(grid, dtype=np.float64), np.asarray(widths, dtype=np.float64)
    fraction = np.array([float(part["class_fraction"].get(name, 0.0)) for name in names])
    edges = np.asarray(part["redshift_edges"], dtype=np.float64)
    bins = np.clip(np.searchsorted(edges, grid, side="right") - 1, 0, len(edges) - 2)
    inside = (grid >= edges[0]) & (grid <= edges[-1])
    rows = [part["redshift_density"].get(name, np.zeros(len(edges) - 1)) for name in names]
    n = np.stack([np.where(inside, np.asarray(row, dtype=np.float64)[bins], 0.0) for row in rows])
    if np.any(n < 0) or np.any(fraction < 0) or not fraction.sum() > 0:
        raise ValueError("priors.json has a negative density or fraction, or no class mass, in a prior; " + DAMAGED)
    mass = (n * widths).sum(axis=1, keepdims=True)
    n = np.divide(n, mass, out=np.zeros_like(n), where=mass > 0)
    return fraction[:, None] / fraction.sum() * n


def host_redshift_log_prior(grid, widths, measure, redshift, error, outlier=HOST_OUTLIER):
    """The change of prior (`change_prior`) for a host redshift N(redshift, error²), (z,): its probability in each
    cell, mixed with a share ``outlier`` spread over the cells by width, over the cell's prior measure."""
    import torch

    if not (np.isfinite(redshift) and np.isfinite(error) and error > 0.0):
        raise ValueError("host_redshift must be finite and host_redshift_error positive")
    edges = torch.from_numpy(_cell_edges(grid))
    low, high = (edges[:-1] - redshift) / error, (edges[1:] - redshift) / error
    # log(Φ(high) − Φ(low)), accurate in both tails
    flip = low > 0
    low, high = torch.where(flip, -high, low), torch.where(flip, -low, high)
    upper = torch.special.log_ndtr(high)
    mass = (upper + torch.log1p(-torch.exp(torch.special.log_ndtr(low) - upper))).numpy()
    widths = np.asarray(widths, dtype=np.float64)
    with np.errstate(divide="ignore"):
        mixed = np.logaddexp(np.log1p(-outlier) + mass, np.log(outlier) + np.log(widths / widths.sum()))
    return mixed - _log_measure(widths, measure)


def redshift_range_log_prior(grid, low, high):
    """The change of prior (`change_prior`) for a redshift between ``low`` and ``high``, (z,): the log of the share
    of each redshift cell inside the range, -inf outside it."""
    with np.errstate(divide="ignore"):
        return np.log(_cell_shares(_cell_edges(grid), low, high))


def redshift_density_log_prior(widths, measure, density):
    """The change of prior (`change_prior`) for a redshift density at each grid point, (z,): density times cell width,
    over the cell's prior measure."""
    with np.errstate(divide="ignore"):
        return (
            np.log(np.asarray(density, dtype=np.float64))
            + _log_measure(widths, "flat_z")
            - _log_measure(widths, measure)
        )


def change_prior(log_posterior, log_ratio):
    """The log posterior under another prior, given log p_new(c, z) / p_old(c, z)."""
    return _normalise(log_posterior + log_ratio)


def _log_measure(widths, measure):
    """The log prior measure of each redshift cell: its width for ``flat_z``, equal for ``flat_log1p``."""
    widths = np.asarray(widths, dtype=np.float64)
    return np.log(np.maximum(widths, 1e-12)) if measure == "flat_z" else np.zeros_like(widths)


def _normalise(log_values):
    peak = log_values.max()
    return log_values - (peak + np.log(np.exp(log_values - peak).sum()))


def _normalise_rows(log_values):
    """Each row normalised, NaN where a row has no probability."""
    peak = log_values.max(axis=1, keepdims=True)
    with np.errstate(invalid="ignore"):
        return log_values - (peak + np.log(np.exp(log_values - peak).sum(axis=1, keepdims=True)))


def _within(grid, widths, bounds):
    """Each cell's centre and width counting only its part between ``bounds`` (low, high), so the summaries of a
    posterior restricted to a redshift range stay inside it; cells wholly outside keep their own."""
    edges = _cell_edges(grid)
    low, high = np.maximum(edges[:-1], bounds[0]), np.minimum(edges[1:], bounds[1])
    inside = high > low
    return (
        np.where(inside, 0.5 * (low + high), np.asarray(grid, dtype=np.float64)),
        np.where(inside, high - low, np.asarray(widths, dtype=np.float64)),
    )


def quantile(grid, probability, value, bounds=None):
    """A quantile of probability masses on an ordered grid, linear between the cells' midpoint cumulative masses;
    with ``bounds`` (a redshift range), at the centres of the cells' parts inside it."""
    mass = np.asarray(probability, dtype=np.float64)
    mass = mass / mass.sum()
    grid = np.asarray(grid, dtype=np.float64)
    if bounds is not None:
        grid = _within(grid, np.zeros_like(grid), bounds)[0]
    keep = mass > 0.0  # cells without probability (outside a range, or untrained for the classes allowed)
    grid, mass = grid[keep], mass[keep]
    return float(np.interp(value, np.cumsum(mass) - 0.5 * mass, grid, left=grid[0], right=grid[-1]))


def central_interval(grid, probability, mass=0.68, bounds=None):
    """The equal-tailed interval holding ``mass`` of the posterior, inside ``bounds`` if given."""
    tail = 0.5 * (1.0 - mass)
    return quantile(grid, probability, tail, bounds), quantile(grid, probability, 1.0 - tail, bounds)


def window_probability(grid, probability, half=WINDOW, at=None):
    """P(|z' - z| <= half) at each grid redshift, or at ``at``, each cell counted by its share inside the window."""
    centres = np.asarray(grid if at is None else at, dtype=np.float64)
    share = _cell_shares(_cell_edges(grid), centres[..., None] - half, centres[..., None] + half)
    return share @ np.asarray(probability, dtype=np.float64)


def redshift_peaks(grid, probability, widths, half=WINDOW, minimum=0.10, dip=0.5):
    """The distinct peaks of a redshift posterior as (redshift, probability within ``half``), the main one first.

    The main peak is where the probability within ``half`` (`window_probability`) is highest. Another counts if its
    own is at least ``minimum`` and the posterior dips below ``dip`` times it towards every higher peak. A peak's
    redshift is the density's highest point among the cells within ``half`` holding 95% of its window probability,
    refined by a parabola in ln(1 + z). Values within `TIED` are equal, so a flat posterior gives the same peaks on any
    machine.
    """
    mass = np.asarray(probability, dtype=np.float64)
    mass = mass / mass.sum()
    grid = np.asarray(grid, dtype=np.float64)
    density = mass / np.asarray(widths, dtype=np.float64)
    near = _rounded(window_probability(grid, mass, half))
    peaks = np.union1d(_local_peaks(near), [int(np.argmax(near))]).astype(int)
    seen, found = [], []
    for i in sorted(peaks, key=lambda i: -near[i]):
        saddle = max((near[min(i, j) : max(i, j) + 1].min() for j in seen), default=-np.inf)
        seen.append(i)
        if found and not (near[i] >= minimum and saddle < dip * near[i]):
            continue
        inside = np.flatnonzero((np.abs(grid - grid[i]) <= half) & (near >= 0.95 * near[i]))
        level = _rounded(density[inside])
        highest = inside[level == level.max()]
        redshift = _refined_peak(grid, density, int(highest[np.argmin(np.abs(highest - i))]))
        quoted = float(window_probability(grid, mass, half, at=redshift))
        if not found or quoted >= minimum:
            found.append((redshift, quoted))
    return [found[0], *sorted(found[1:], key=lambda peak: -peak[1])]


def _refined_peak(grid, density, index):
    """The redshift at ``index`` refined by the parabola in ln(1 + z) through it and its neighbours; the grid point
    itself at an end or where the parabola does not curve down."""
    grid = np.asarray(grid, dtype=np.float64)
    if index == 0 or index == len(grid) - 1:
        return float(grid[index])
    x = np.log1p(grid[index - 1 : index + 2])
    y = np.log(np.clip(_rounded(density[index - 1 : index + 2]), 1.0e-300, None))
    left, right = np.diff(y) / np.diff(x)
    curvature = (right - left) / (x[2] - x[0])
    if not np.isfinite(curvature) or curvature >= 0.0:
        return float(grid[index])
    return float(np.expm1(np.clip((x[0] + x[1]) / 2 - left / (2.0 * curvature), x[0], x[-1])))


def _rounded(values):
    """``values`` rounded to `TIED` of the highest, so that values only rounding tells apart are equal."""
    values = np.asarray(values, dtype=np.float64)
    step = TIED * values.max()
    return np.round(values / step) * step if np.isfinite(step) and step > 0.0 else values


def class_redshifts(grid, posteriors, widths, bounds=None):
    """The main-peak redshift of each class's redshift posterior (classes, z), NaN for a class with none, inside
    ``bounds`` if given."""
    if bounds is not None:
        widths = _within(grid, widths, bounds)[1]
    peaks = np.array(
        [
            redshift_peaks(grid, row, widths)[0][0] if np.isfinite(row).all() and row.sum() > 0.0 else np.nan
            for row in posteriors
        ]
    )
    return peaks if bounds is None else np.clip(peaks, *bounds)


def _local_peaks(values):
    """Indices of local maxima, an end counting if it is higher than its neighbour."""
    interior = np.flatnonzero((values[1:-1] > values[:-2]) & (values[1:-1] >= values[2:])) + 1
    last = len(values) - 1
    ends = [end for end, neighbour in ((0, 1), (last, last - 1)) if values[end] > values[neighbour]]
    return np.union1d(interior, ends).astype(int)


def summarise(
    log_joint,
    grid,
    widths,
    measure,
    prior,
    host=None,
    *,
    classes=None,
    class_prior=None,
    redshift_prior=None,
    redshift_bounds=None,
    host_outlier=HOST_OUTLIER,
):
    """The results for one transient from ``log_joint`` (classes, z), its log posterior under the training prior
    (`fuse`), with ``prior`` from `prior_change`, a ``host`` redshift and its 1σ error, and the user's priors
    (`strider.Model._priors`); ``measure`` is the grid's prior measure, ``flat_z`` or ``flat_log1p``.

    Returns arrays for the `strider.Classification` fields of the same names, with ``redshift_range`` the bounds,
    ``trained_here`` (classes,) bool at the main redshift, and ``flags``; ``log_evidence`` is a E + w log P_net less a
    constant. ValueError if the classes and redshifts allowed have no probability.
    """
    trained = np.isfinite(prior["training"])
    log_evidence = np.where(trained, log_joint - np.where(trained, prior["training"], 0.0), -np.inf)
    if host is not None:
        log_joint = log_joint + host_redshift_log_prior(grid, widths, measure, *host, host_outlier)
    if redshift_prior is not None:
        log_joint = log_joint + redshift_prior
    survey, equal = prior["survey"], prior["equal_classes"]
    with np.errstate(divide="ignore"):
        if class_prior is not None:
            survey = equal + np.log(class_prior / class_prior.sum())[:, None]
        if classes is not None:
            survey, equal = survey + np.log(classes)[:, None], equal + np.log(classes)[:, None]
    with np.errstate(invalid="ignore"):
        log_survey = change_prior(log_joint, survey)
    if not np.isfinite(log_survey).any():
        raise ValueError("no probability is left within the classes and redshifts allowed; allow more of them")
    joint = np.exp(log_survey)
    equal = np.exp(change_prior(log_joint, equal))
    redshift = joint.sum(axis=0)
    if redshift_bounds is None:
        peaks = redshift_peaks(grid, redshift, widths)
    else:  # the summaries of a posterior restricted to a range stay inside it
        peaks = redshift_peaks(grid, redshift, _within(grid, widths, redshift_bounds)[1])
        peaks = [(float(np.clip(z, *redshift_bounds)), p) for z, p in peaks]
    class_redshift = np.exp(_normalise_rows(log_joint + prior["survey"]))
    trained_here = trained[:, int(np.clip(np.searchsorted(_cell_edges(grid), peaks[0][0]) - 1, 0, len(grid) - 1))]
    low, high = central_interval(grid, redshift, 0.68, redshift_bounds)
    return {
        "class_probabilities": joint.sum(axis=1),
        "equal_prior_probabilities": equal.sum(axis=1),
        "redshift_posterior": redshift,
        "redshift_peaks": peaks,
        "redshift": peaks[0][0],
        "redshift_probability": peaks[0][1],
        "redshift_err_high": high - peaks[0][0],
        "redshift_err_low": peaks[0][0] - low,
        "redshift_range": redshift_bounds,
        "class_redshift_posterior": class_redshift,
        "class_redshifts": class_redshifts(grid, class_redshift, widths, redshift_bounds),
        "log_evidence": log_evidence,
        "trained_here": trained_here,
        "flags": {"few_classes_trained": bool(trained_here.sum() < 0.5 * len(trained_here))},
    }
