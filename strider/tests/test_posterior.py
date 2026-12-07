import math

import numpy as np
import pytest

from strider import posterior

GRID = np.linspace(0.0, 3.0, 301)
WIDTHS = posterior.cell_widths(GRID)
CLASSES = ["a", "b"]


def log_posterior(scores, measure="flat_z"):
    """A normalised log posterior from scores, each cell weighted by its width (``flat_z``) or equally."""
    scores = scores + (np.log(WIDTHS) if measure == "flat_z" else 0.0)
    return scores - np.logaddexp.reduce(scores.ravel())


def gaussian(mean, sigma, mass=1.0):
    """``mass`` times a Gaussian density of height 1, as probabilities per cell."""
    return mass * np.exp(-0.5 * ((GRID - mean) / sigma) ** 2) * WIDTHS


def priors(survey_top=1.5):
    """Class b pools the subtypes b1 and b2, and b2 has no training mass."""

    def part(fine, top):
        edges, density = ([0.0, 3.0], [1.0]) if top == 3.0 else ([0.0, top, 3.0], [1.0, 0.0])
        return {"class_fraction": fine, "redshift_edges": edges, "redshift_density": {name: density for name in fine}}

    return {
        "fine_to_output": {"a": "a", "b1": "b", "b2": "b"},
        "training_population": {"fine": part({"a": 0.5, "b1": 0.5}, 3.0)},
        "survey": {"class_fraction": {"a": 0.6, "b": 0.4}, "fine": part({"a": 0.6, "b1": 0.3, "b2": 0.1}, survey_top)},
    }


def test_cell_widths_cover_the_grid():
    assert np.isclose(WIDTHS.sum(), 3.0)
    assert np.isclose(WIDTHS[0], 0.5 * WIDTHS[1])
    grid = posterior.redshift_grid(
        {"redshift_min": 0.0, "redshift_max": 3.0, "redshift_bins": 5, "redshift_spacing": "log1p"}
    )
    np.testing.assert_allclose(np.log1p(grid), np.linspace(0.0, np.log(4.0), 5), rtol=1e-6)


def test_the_posterior_is_normalised_and_a_change_of_prior_reverses():
    rng = np.random.default_rng(0)
    start = log_posterior(rng.normal(size=(2, len(GRID))))
    ratio = rng.normal(size=(2, len(GRID)))
    changed = posterior.change_prior(start, ratio)
    assert np.isclose(np.exp(changed).sum(), 1.0)
    np.testing.assert_allclose(posterior.change_prior(changed, -ratio), start, atol=1e-12)


def test_the_survey_prior_counts_only_subtypes_with_training_mass():
    """With equal evidence everywhere, the posterior is the prior: the survey's mass that the model trained on."""
    prior = posterior.prior_change(priors(), CLASSES, GRID, WIDTHS)
    flat = log_posterior(np.zeros((2, len(GRID))))
    found = posterior.summarise(flat, GRID, WIDTHS, "flat_z", prior)
    np.testing.assert_allclose(found["class_probabilities"], [2 / 3, 1 / 3], rtol=1e-6)
    # with every class equally common, a keeps all its mass and b the three quarters in b1
    np.testing.assert_allclose(found["equal_prior_probabilities"], [1 / 1.75, 0.75 / 1.75], rtol=1e-6)
    assert found["redshift_posterior"][GRID > 1.5].sum() < 1e-12
    assert posterior.quantile(GRID, found["redshift_posterior"], 0.5) == pytest.approx(0.75, abs=0.01)
    # flat over 0 < z < 1.5: one peak, holding the 0.2 of the 1.5 that a window of ±0.1 covers
    assert found["redshift"] < 1.5 and found["redshift_probability"] == pytest.approx(0.2 / 1.5, abs=0.01)
    assert found["flags"] == {"few_classes_trained": False}


def test_a_survey_prior_without_some_class_is_refused():
    declared = priors()
    declared["survey"]["class_fraction"]["b"] = 0.0
    with pytest.raises(ValueError, match="priors.json gives b no share of the survey prior"):
        posterior.prior_change(declared, CLASSES, GRID, WIDTHS)


def test_median_and_intervals_of_a_gaussian():
    probability = gaussian(1.2, 0.1)
    assert posterior.quantile(GRID, probability, 0.5) == pytest.approx(1.2, abs=1e-6)
    lower, upper = posterior.central_interval(GRID, probability)
    assert lower == pytest.approx(1.2 - 0.0994, abs=1e-3) and upper == pytest.approx(1.2 + 0.0994, abs=1e-3)
    lower, upper = posterior.central_interval(GRID, probability, 0.95)
    assert lower == pytest.approx(1.2 - 0.196, abs=1e-3) and upper == pytest.approx(1.2 + 0.196, abs=1e-3)


def within(sigma, height=1.0):
    """The probability of a Gaussian of `gaussian`'s height and width within 0.1 of its mean."""
    return height * sigma * math.sqrt(2.0 * math.pi) * math.erf(0.1 / (sigma * math.sqrt(2.0)))


def area(sigma, height=1.0):
    return height * sigma * math.sqrt(2.0 * math.pi)


@pytest.mark.parametrize(
    "probability, expected",
    [
        (gaussian(1.0, 0.1), [(1.0, math.erf(1.0 / math.sqrt(2.0)))]),
        (
            gaussian(0.6, 0.1) + gaussian(2.0, 0.1, 0.5),
            [(0.6, within(0.1) / area(0.1) / 1.5), (2.0, 0.5 * within(0.1) / area(0.1) / 1.5)],
        ),
        (gaussian(0.6, 0.1) + gaussian(2.0, 0.1, 0.01), [(0.6, within(0.1) / area(0.1) / 1.01)]),
        # a narrow spike holds more within 0.1 than a broad peak with more probability in all, so it is the main one
        (
            gaussian(0.5, 0.02, 3.0) + gaussian(1.8, 0.3, 0.7),
            [
                (0.5, within(0.02, 3.0) / (area(0.02, 3.0) + area(0.3, 0.7))),
                (1.8, within(0.3, 0.7) / (area(0.02, 3.0) + area(0.3, 0.7))),
            ],
        ),
        # two equal peaks, each holding half
        (
            gaussian(0.5, 0.05) + gaussian(2.0, 0.05),
            [(0.5, 0.5 * math.erf(2.0 / math.sqrt(2.0))), (2.0, 0.5 * math.erf(2.0 / math.sqrt(2.0)))],
        ),
        # a peak at the grid's end: half a Gaussian, nearly all of it within 0.1
        (gaussian(0.0, 0.05), [(0.0, math.erf(2.0 / math.sqrt(2.0)))]),
    ],
)
def test_redshift_peaks_most_probable_first(probability, expected):
    found = posterior.redshift_peaks(GRID, probability, WIDTHS)
    assert len(found) == len(expected)
    for (redshift, near), (want_redshift, want_near) in zip(sorted(found), sorted(expected)):
        assert redshift == pytest.approx(want_redshift, abs=2e-3) and near == pytest.approx(want_near, abs=3e-3)
    assert found[0][1] == pytest.approx(max(near for _, near in expected), abs=3e-3)  # the main one first


@pytest.mark.parametrize("seed", range(20))
def test_the_main_peak_holds_the_most_and_the_others_at_least_the_minimum(seed):
    """On rough posteriors: the main peak is quoted at no less than 93% of the most any redshift holds within 0.1,
    and every other peak at no less than 10%, in falling order."""
    rng = np.random.default_rng(seed)
    probability = sum(
        gaussian(rng.uniform(0.0, 3.0), rng.uniform(0.01, 0.3), rng.uniform(0.2, 1.0))
        for _ in range(rng.integers(1, 5))
    ) * rng.uniform(0.7, 1.3, len(GRID))
    found = posterior.redshift_peaks(GRID, probability, WIDTHS)
    best = posterior.window_probability(GRID, probability / probability.sum()).max()
    assert found[0][1] >= 0.93 * best
    assert all(near >= 0.10 for _, near in found[1:])
    assert [near for _, near in found[1:]] == sorted((near for _, near in found[1:]), reverse=True)


@pytest.mark.parametrize("per", ["cell", "redshift"])
def test_a_flat_posterior_has_one_peak_and_a_low_probability(per):
    found = posterior.redshift_peaks(GRID, np.ones(len(GRID)) if per == "cell" else WIDTHS.copy(), WIDTHS)
    assert len(found) == 1 and found[0][1] < 0.1


def test_ripples_on_one_peak_are_one_peak():
    """As a host redshift's prior can leave them: one answer, not several within its own width."""
    ripples = gaussian(1.0, 0.05) * (1.0 + 0.6 * np.sin(2.0 * np.pi * GRID / 0.04))
    found = posterior.redshift_peaks(GRID, ripples, WIDTHS)
    assert len(found) == 1 and found[0][1] > 0.9


def test_two_broad_jagged_humps_are_two_peaks():
    jagged = (gaussian(0.45, 0.2) + gaussian(1.25, 0.2)) * np.random.default_rng(1).lognormal(0.0, 0.5, len(GRID))
    found = posterior.redshift_peaks(GRID, jagged, WIDTHS)
    assert len(found) == 2 and sorted(round(z, 1) for z, _ in found) == pytest.approx([0.4, 1.2], abs=0.15)


def test_a_peak_between_grid_points_is_found_between_them():
    """The parabola in ln(1 + z) is exact for a density that is Gaussian in ln(1 + z)."""
    off_grid = 1.0 + 0.4 * (GRID[1] - GRID[0])
    density = np.exp(-0.5 * ((np.log1p(GRID) - np.log1p(off_grid)) / 0.05) ** 2)
    assert posterior.redshift_peaks(GRID, density * WIDTHS, WIDTHS)[0][0] == pytest.approx(off_grid, abs=1e-9)


def test_each_class_redshift_is_its_main_peak():
    rows = np.stack([gaussian(0.4, 0.1), gaussian(2.2, 0.1), np.full(len(GRID), np.nan)])
    found = posterior.class_redshifts(GRID, rows / np.nansum(rows, axis=1, keepdims=True), WIDTHS)
    assert found[:2] == pytest.approx([0.4, 2.2], abs=2e-3) and np.isnan(found[2])


def bump(at, height=1.0):
    return height * np.exp(-0.5 * ((GRID - at) / 0.1) ** 2)


def test_the_fit_parts_are_damped_by_the_exposure_and_the_tied_one_floored_per_class():
    """ratio A / (1 + I / I0), and B / (1 + I / I0) with each class lifted to log(e^its + e^(best - δ)) at its best,
    its shape kept; -inf stays -inf."""
    rng = np.random.default_rng(3)
    free, tied = 10.0 * rng.normal(size=(2, 2, len(GRID)))
    tied[1] -= 60.0  # class b far behind
    free[:, :5], tied[:, :5] = -np.inf, -np.inf
    damped, floored = posterior.fit_parts(free, tied, 300.0, 0.6, 1000.0, 7.0)
    np.testing.assert_array_equal(damped, 0.6 * free / 1.3)
    best = (tied / 1.3)[:, 5:].max(axis=1)
    np.testing.assert_allclose(floored[:, 5:].max(axis=1), np.logaddexp(best, best.max() - 7.0), rtol=1e-12)
    np.testing.assert_allclose(np.diff(floored[:, 5:]), np.diff(tied[:, 5:] / 1.3), atol=1e-12)
    assert np.isneginf(floored[:, :5]).all() and np.isneginf(damped[:, :5]).all()
    # far behind, class b ends close to the best less δ; the best class is lifted by log(1 + e^-δ)
    assert floored[1].max() == pytest.approx(best[0] - 7.0, abs=1e-3)
    assert floored[0].max() - best[0] == pytest.approx(np.log1p(np.exp(-7.0)), rel=1e-9)
    tied[1] = -np.inf  # a class with no score is not lifted
    assert np.isneginf(posterior.fit_parts(free, tied, 300.0, 0.6, 1000.0, 7.0)[1][1]).all()


def test_the_fusion_adds_the_fit_and_the_time_series_to_the_training_prior():
    """a E + log π + w log P_net: with E and log P_net 0 the posterior is the training prior, and none is left where π
    is 0 or either part is -inf, whatever its weight."""
    with np.errstate(divide="ignore"):
        training = np.log(np.stack([gaussian(1.0, 0.5), np.where(GRID < 2.0, WIDTHS, 0.0)]))
    training -= np.logaddexp.reduce(training[np.isfinite(training)])
    trained = np.isfinite(training)
    zero = np.where(trained, 0.0, -np.inf)
    np.testing.assert_allclose(posterior.fuse(zero, zero, training, 0.3, 0.6), training, atol=1e-12)
    rng = np.random.default_rng(2)
    fit, series = np.where(trained, rng.normal(size=(2, 2, len(GRID))), -np.inf)
    found = posterior.fuse(fit, series, training, 0.3, 0.6)
    expected = np.where(trained, 0.3 * fit + training + 0.6 * series, -np.inf)
    np.testing.assert_allclose(found, expected - np.logaddexp.reduce(expected[trained]), atol=1e-12)
    assert np.isneginf(found[1, GRID >= 2.0]).all()
    fit[0, 10], series[0, 20] = -np.inf, -np.inf
    found = posterior.fuse(fit, series, training, 0.3, 0.0)
    assert np.isneginf(found[0, [10, 20]]).all() and np.isfinite(found[0, 30])
    with pytest.raises(ValueError, match="no class and redshift with training transients has a score"):
        posterior.fuse(np.full_like(fit, -np.inf), series, training, 0.3, 0.6)


LEVELS = {"high": 5, "medium": 2}


def match(other=4.0, second=6.0, at=2.0, free=None, tied=None, fit_weight=1.0, **keywords):
    """Class a's score peaks at 8 at z = 1 with a second peak of ``second`` at z = ``at``, and class b's is ``other``
    everywhere, whatever the fit's two parts (``free``, ``tied``; 0 if not given): the time-series score makes up the
    rest, at the weight w = 0.5."""
    training = np.log(np.tile(WIDTHS / (2 * WIDTHS.sum()), (2, 1)))
    target = np.stack([bump(1.0, 8.0) + bump(at, second), np.full_like(GRID, other)])
    free = np.zeros_like(target) if free is None else free
    tied = np.zeros_like(target) if tied is None else tied
    series = (target - fit_weight * (free + tied)) / 0.5
    return posterior.match(free, tied, series, training, fit_weight, 0.5, GRID, LEVELS, **keywords)


def test_the_class_confidence_follows_the_gap_to_the_next_class():
    found = match()
    assert (found["best_class"], found["next_best_class"]) == (0, 1) and found["best_redshift"] == GRID[100]
    assert found["confidence_gap"] == pytest.approx(4.0) and found["class_confidence"] == "medium"
    assert match(other=2.0)["class_confidence"] == "high" and match(other=7.5)["class_confidence"] == "low"


def test_the_match_leaves_a_second_redshift_to_the_posterior_s_peaks():
    assert match()["warnings"] == [] and match()["warning_codes"] == []


def test_the_fit_s_two_parts_alone_favouring_different_answers_are_warned_of():
    """Each part alone must lead by 1 or more at the fit's weight; then a different class or a redshift 0.05 or more
    apart in ln(1 + z) is a disagreement. The match itself does not change."""
    one, two = np.stack([bump(1.0, 3.0), np.zeros_like(GRID)]), np.stack([np.zeros_like(GRID), bump(1.0, 3.0)])
    found = match(second=4.0, free=one, tied=two)
    assert found["warnings"] == ["shape and light-curve scores disagree"]
    assert found["warning_codes"] == ["shape_light_curve_disagree"]
    assert found["confidence_gap"] == pytest.approx(4.0)
    assert match(second=4.0, free=one, tied=0.3 * two)["warnings"] == []  # the tied part alone too weak
    assert match(second=4.0, free=one, tied=two, fit_weight=0.25)["warnings"] == []  # weak at the fit's weight
    apart = np.stack([bump(2.0, 3.0), np.zeros_like(GRID)])
    assert match(second=4.0, free=one, tied=apart)["warning_codes"] == ["shape_light_curve_disagree"]
    assert match(second=4.0, free=one, tied=one)["warnings"] == []


def test_the_class_confidence_is_read_within_the_classes_and_redshifts_allowed():
    found = match(redshift_bounds=(1.5, 3.0))  # class a's peak at z 1 left out: its second peak, 2 ahead of b
    assert found["best_redshift"] == pytest.approx(2.0) and found["confidence_gap"] == pytest.approx(2.0)
    assert found["class_confidence"] == "medium" and found["warnings"] == []
    # a cell with any part inside the range counts (the cell at z 1 spans 0.995 to 1.005); its redshift stays inside
    assert match(redshift_bounds=(0.0, 0.996))["best_redshift"] == 0.996
    assert match(redshift_bounds=(0.0, 0.995))["best_redshift"] == GRID[99]


def test_with_no_other_class_allowed_the_class_confidence_is_high_and_the_gap_not_a_number():
    alone = match(classes=np.array([False, True]))
    assert alone["best_class"] == 1 and alone["next_best_class"] is None
    assert math.isnan(alone["confidence_gap"]) and alone["class_confidence"] == "not assessed"


@pytest.mark.parametrize("bounds", [(5.0, 6.0), (2.0, 1.0), (np.nan, 1.0)])
def test_nothing_allowed_within_the_redshift_range_is_refused(bounds):
    with pytest.raises(ValueError, match="no class allowed has training transients within the redshift range"):
        match(redshift_bounds=bounds)


def test_a_class_untrained_within_the_redshift_range_is_refused_alone():
    training = np.log(np.tile(WIDTHS / (2 * WIDTHS.sum()), (2, 1)))
    training[1, GRID < 1.5] = -np.inf  # class b trained only from z 1.5
    zero = np.zeros((2, len(GRID)))
    args = zero, zero, zero, training, 1.0, 0.5, GRID, LEVELS
    with pytest.raises(ValueError, match="no class allowed has training transients"):
        posterior.match(*args, classes=np.array([False, True]), redshift_bounds=(0.0, 1.0))
    assert posterior.match(*args, classes=np.array([True, True]), redshift_bounds=(0.0, 1.0))["best_class"] == 0


def test_the_fit_s_parts_alone_are_read_on_every_class_whatever_the_classes_allowed():
    """A part alone weak among all classes stays weak when one class is allowed: with that class alone it would lead
    by an infinite gap."""
    one, two = np.stack([bump(1.0, 3.0), np.zeros_like(GRID)]), np.stack([np.zeros_like(GRID), bump(1.0, 3.0)])
    only_a = np.array([True, False])
    assert match(second=4.0, free=one, tied=0.3 * two, classes=only_a)["warnings"] == []
    found = match(second=4.0, free=one, tied=two, classes=only_a)
    assert found["warning_codes"] == ["shape_light_curve_disagree"] and found["next_best_class"] is None


def test_the_survey_prior_replaces_the_training_prior():
    prior = posterior.prior_change(priors(survey_top=3.0), CLASSES, GRID, WIDTHS)
    log_joint = np.log(np.stack([np.full(len(GRID), math.e), np.ones(len(GRID))]) * WIDTHS / (math.e + 1.0) / 3.0)
    found = posterior.summarise(log_joint, GRID, WIDTHS, "flat_z", prior)
    expected = np.array([math.e, 1.0]) * np.array([0.6, 0.3]) / np.array([0.5, 0.5])
    np.testing.assert_allclose(found["class_probabilities"], expected / expected.sum(), rtol=1e-6)
    np.testing.assert_allclose(found["log_evidence"], log_joint - prior["training"], rtol=1e-12)
    assert set(found["flags"]) == {"few_classes_trained"}


@pytest.mark.parametrize("measure", ["flat_z", "flat_log1p"])
def test_a_host_redshift_multiplies_the_evidence_by_its_probability_in_each_cell(measure):
    pytest.importorskip("torch")
    logits = np.random.default_rng(1).normal(size=(2, len(GRID)))
    start = log_posterior(logits, measure)
    edges = np.concatenate([GRID[:1], 0.5 * (GRID[1:] + GRID[:-1]), GRID[-1:]])
    below = np.array([0.5 * math.erfc(-(edge - 1.2) / 0.05 / math.sqrt(2.0)) for edge in edges])
    for outlier in (0.0, 0.05):
        ratio = posterior.host_redshift_log_prior(GRID, WIDTHS, measure, 1.2, 0.05, outlier)
        found = np.exp(posterior.change_prior(start, ratio))
        # the Gaussian's mass in each cell, with a share spread over the cells by width
        expected = np.exp(logits) * ((1.0 - outlier) * np.diff(below) + outlier * WIDTHS / WIDTHS.sum())
        np.testing.assert_allclose(found, expected / expected.sum(), rtol=1e-6, atol=1e-15)
    with pytest.raises(ValueError, match="positive"):
        posterior.host_redshift_log_prior(GRID, WIDTHS, measure, 1.2, 0.0)


def test_a_wrong_host_redshift_cannot_overrule_strong_evidence():
    """With the default share left for a wrong host, evidence of 20 nats at z 0.5 beats a host at 2.5 ± 0.01; with no
    share it does not."""
    pytest.importorskip("torch")
    logits = np.full((2, len(GRID)), -10.0)
    logits[0, np.argmin(np.abs(GRID - 0.5))] = 10.0
    prior = posterior.prior_change(priors(3.0), CLASSES, GRID, WIDTHS)
    trusted = posterior.summarise(logits, GRID, WIDTHS, "flat_z", prior, host=(2.5, 0.01))
    certain = posterior.summarise(logits, GRID, WIDTHS, "flat_z", prior, host=(2.5, 0.01), host_outlier=0.0)
    assert trusted["redshift"] == pytest.approx(0.5, abs=0.02) and certain["redshift"] > 2.4


def evidence(seed=2):
    """A posterior from random logits under the survey prior of `priors`, with each class over the whole grid."""
    return np.random.default_rng(seed).normal(size=(2, len(GRID))), posterior.prior_change(
        priors(3.0), CLASSES, GRID, WIDTHS
    )


def test_a_class_restriction_renormalises_over_the_classes_kept():
    logits, prior = evidence()
    found = posterior.summarise(logits, GRID, WIDTHS, "flat_z", prior)
    kept = posterior.summarise(logits, GRID, WIDTHS, "flat_z", prior, classes=np.array([False, True]))
    np.testing.assert_allclose(kept["class_probabilities"], [0.0, 1.0], atol=1e-15)
    np.testing.assert_allclose(kept["equal_prior_probabilities"], [0.0, 1.0], atol=1e-15)
    np.testing.assert_allclose(kept["class_redshift_posterior"], found["class_redshift_posterior"], rtol=1e-12)
    np.testing.assert_allclose(kept["redshift_posterior"], found["class_redshift_posterior"][1], rtol=1e-12)
    everything = posterior.summarise(logits, GRID, WIDTHS, "flat_z", prior, classes=np.array([True, True]))
    assert np.array_equal(everything["class_probabilities"], found["class_probabilities"])
    assert np.array_equal(everything["redshift_posterior"], found["redshift_posterior"])


def test_a_class_prior_replaces_the_survey_mix_of_classes():
    logits, prior = evidence()
    found = posterior.summarise(logits, GRID, WIDTHS, "flat_z", prior)
    equal = posterior.summarise(logits, GRID, WIDTHS, "flat_z", prior, class_prior=np.array([3.0, 3.0]))
    np.testing.assert_allclose(equal["class_probabilities"], found["equal_prior_probabilities"], rtol=1e-12)
    survey = posterior.summarise(logits, GRID, WIDTHS, "flat_z", prior, class_prior=np.array([0.6, 0.4]))
    np.testing.assert_allclose(survey["class_probabilities"], found["class_probabilities"], rtol=1e-12)
    odds = found["equal_prior_probabilities"] * [0.9, 0.1]
    tilted = posterior.summarise(logits, GRID, WIDTHS, "flat_z", prior, class_prior=np.array([0.9, 0.1]))
    np.testing.assert_allclose(tilted["class_probabilities"], odds / odds.sum(), rtol=1e-12)


def test_a_redshift_range_keeps_the_share_of_each_cell_inside_it():
    logits, prior = evidence()
    found = posterior.summarise(logits, GRID, WIDTHS, "flat_z", prior)["redshift_posterior"]
    low, high = 1.0025, 2.0  # a quarter of the cell at 1.0 and all of the cell at 2.0 lie inside
    ranged = posterior.summarise(
        logits, GRID, WIDTHS, "flat_z", prior, redshift_prior=posterior.redshift_range_log_prior(GRID, low, high)
    )
    share = np.where((GRID > low) & (GRID < high), 1.0, 0.0)
    share[np.isclose(GRID, 1.0)], share[np.isclose(GRID, 2.0)] = 0.25, 0.5
    np.testing.assert_allclose(
        ranged["redshift_posterior"], found * share / (found * share).sum(), rtol=1e-9, atol=1e-15
    )
    z = ranged["redshift"]
    assert low <= z - ranged["redshift_err_low"] < z + ranged["redshift_err_high"] <= high
    assert not np.any(posterior.redshift_range_log_prior(GRID, -np.inf, np.inf))
    with pytest.raises(ValueError, match="no probability is left"):
        posterior.summarise(
            logits,
            GRID,
            WIDTHS,
            "flat_z",
            prior,
            redshift_prior=posterior.redshift_range_log_prior(GRID, 5.0, 6.0),
        )


@pytest.mark.parametrize("measure", ["flat_z", "flat_log1p"])
def test_a_redshift_density_multiplies_the_posterior_as_a_host_redshift_does(measure):
    pytest.importorskip("torch")
    logits, prior = evidence()
    density = np.exp(-0.5 * ((GRID - 1.2) / 0.05) ** 2) / (0.05 * math.sqrt(2.0 * math.pi))
    by_density = posterior.redshift_density_log_prior(WIDTHS, measure, density)
    by_host = posterior.host_redshift_log_prior(GRID, WIDTHS, measure, 1.2, 0.05, outlier=0.0)
    near = np.abs(GRID - 1.2) < 0.1  # the density at a grid point against the mass in its cell: (w/σ)²/24 apart
    np.testing.assert_allclose(by_density[near], by_host[near], atol=5e-3)
    found = posterior.summarise(logits, GRID, WIDTHS, measure, prior)
    flat = posterior.summarise(
        logits,
        GRID,
        WIDTHS,
        measure,
        prior,
        redshift_prior=posterior.redshift_density_log_prior(WIDTHS, measure, np.ones(len(GRID))),
    )
    expected = found["redshift_posterior"] * (WIDTHS if measure == "flat_log1p" else 1.0)
    np.testing.assert_allclose(flat["redshift_posterior"], expected / expected.sum(), rtol=1e-6)
