"""The derived outputs on the fit's small synthetic library: the peak date and phases, the closest templates, the
match quality, the SN Ia stretch and colour, and the host's dust, with their rules and statuses."""

import dataclasses

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from strider import derived as dm  # noqa: E402
from strider import spectral_fit as sf  # noqa: E402
from strider.io import Classification  # noqa: E402
from strider.tests.test_spectral_fit import (  # noqa: E402
    CENTRES,
    DAYS,
    EDGES,
    GRID,
    REST_GRID,
    TRUE_CELL,
    WAVE,
    light_curve,
    spectrum,
)

NAMES = ["Ia", "IIP", "IIn"]  # the third has no templates
FUSION = {"fit_weight": 0.35, "free_brightness_ratio": 0.6, "exposure_scale": 1e6}  # I is about 3e5 here
CONFIG = {
    "template_av": 0.0,
    "colour_spread": {"IIP": 0.3},
    "colour_spread_default": 0.4,
    "sn_ia_x1": [-1.0, 1.0],
    "noise_scale_range": [[0.8, 1.1], [0.65, 1.35]],
}
PEAK = 60003.0
REST_PHASES = np.array([-8.0, 0.0, 9.0, 21.0, 40.0])
LAW = {"wave": np.linspace(1500.0, 26000.0, 400), "colorlaw": np.linspace(1.5, -1.0, 400)}  # a colour law of sorts


def templates():
    cls, template, knot, rest = [], [], [], []
    for c in range(2):
        for t in range(2):
            for b in range(len(CENTRES)):
                cls.append(c), template.append(t), knot.append(b), rest.append(spectrum(c, t))
    return dict(
        cls=np.array(cls),
        template=np.array(template),
        bin=np.array(knot),
        rest=np.array(rest, np.float32),
        rest_grid=REST_GRID,
        centres=CENTRES,
        edges=EDGES,
        wave=WAVE,
    )


def sn_ia_templates(library):
    first = library["cls"] == 0
    return {key: value[first] if key in ("cls", "template", "bin", "rest") else value for key, value in library.items()}


def inputs():
    nodes = np.linspace(0.0, np.log1p(2.0), 5)
    shape = np.array([light_curve(min(c, 1), DAYS) for c in range(3)])
    mean = np.broadcast_to(0.25 * shape[:, None, None], (3, 4, len(nodes), len(DAYS))).copy()
    curves = dict(
        z_nodes=nodes,
        window=np.array([-30.0, 200.0]),
        mean=mean,
        psi2=0.01 * mean**2,
        loadings=np.zeros(mean.shape + (2,)),
        band_edges=np.array([7500.0, 9340.0, 11620.0, 14460.0, 18000.0]),
        profile_wavelength=np.linspace(7000.0, 19000.0, 50),
        profile_sigma=np.ones(50),
    )
    errors = dict(f=np.full((3, len(CENTRES)), 0.05), colour=0.1)
    trained = np.ones((3, len(GRID)), bool)
    return templates(), curves, errors, np.ones(len(WAVE)), GRID, trained


def make(cls, template, av=0.0, snr=40.0, seed=5):
    """Five spectra of one template at the true grid redshift, peaking at MJD PEAK, with an extra A_V of host dust."""
    z = float(GRID[TRUE_CELL])
    rest = spectrum(cls, template) * 10 ** (-0.4 * av * dm.ccm89(np.exp(REST_GRID), dm.DUST_RV))
    rows = sf.template_rows(rest[None].astype(np.float32), REST_GRID, [z])[0, 0]
    clean = snr * light_curve(cls, REST_PHASES)[:, None] * rows[None]
    noise = np.random.default_rng(seed).standard_normal(clean.shape)
    return PEAK + REST_PHASES * (1 + z), clean + noise, np.ones_like(clean)


def derived_outputs(model, transient, cls, snr=10.0):
    fit, derived = model
    mjd, flux, error = transient
    prepared = fit.prepare(mjd, flux, error)
    out, failures = derived(prepared, mjd, cls, TRUE_CELL, fit.exposure(prepared), snr)
    assert not failures
    return out


@pytest.fixture(scope="module")
def model():
    pieces = inputs()
    fit = sf.JointFit(*pieces)
    return fit, dm.Derived(fit, NAMES, pieces[1], pieces[2], FUSION, CONFIG, sn_ia_templates(pieces[0]), LAW)


@pytest.fixture(scope="module")
def sn_ia(model):
    return derived_outputs(model, make(0, 1), 0)


def test_ccm89_is_one_at_v_and_one_over_r_v_from_b_to_v():
    assert dm.ccm89(1e4 / 1.82, 3.1) == pytest.approx(1.0, abs=1e-12)
    assert dm.ccm89(4400.0, 3.1) - dm.ccm89(5500.0, 3.1) == pytest.approx(1 / 3.1, abs=0.01)
    for x in (1.1, 3.3, 5.9, 8.0):  # continuous where its pieces meet
        assert dm.ccm89(1e4 / (x - 1e-9), 3.1) == pytest.approx(dm.ccm89(1e4 / (x + 1e-9), 3.1), abs=1e-3)
    with pytest.raises(ValueError, match="1000 to 33,333"):
        dm.ccm89([900.0], 3.1)


def test_the_rank_p_value_counts_the_reference_scores_at_least_as_high_and_the_score_itself():
    reference = np.array([1.0, 2.0, 3.0, 4.0])
    assert dm.rank_p_value(reference, 5.0) == pytest.approx(1 / 5)
    assert dm.rank_p_value(reference, 3.0) == pytest.approx(3 / 5)
    assert dm.rank_p_value(reference, 0.0) == 1.0
    assert dm.rank_p_value(reference, np.nan) == 1.0


def test_a_flat_likelihood_gives_the_exponential_prior_on_the_absolute_a_v():
    for spread in (0.0, 0.4):
        av, p = dm._av_posterior(np.zeros(len(dm.DUST_GRID)), dm.DUST_GRID, 0.1, 1.0, spread)
        assert av[0] == pytest.approx(0.0) and p.sum() == pytest.approx(1.0)
        assert np.allclose(np.log(p[1:] / p[:-1]), -dm.DUST_STEP, atol=1e-9)


def test_the_a_v_posterior_stays_level_beyond_the_grid_where_the_likelihood_turns_up_at_its_ends():
    grid = dm.DUST_GRID
    loglike = -100 * (grid - 0.8) ** 2
    loglike[[0, -1]] = loglike[[1, -2]] + 8  # small upturns, but the spline's end slopes rise outward steeply
    for spread in (0.2, 0.4):
        av, p = dm._av_posterior(loglike, grid, 0.0, 1.0, spread)
        assert np.isfinite(p).all() and p.sum() == pytest.approx(1.0)
        assert 0.5 < av[np.argmax(p)] < 0.9 and p[av < 0.1].sum() < 0.05 and p[av > 2].sum() < 1e-3


def test_the_grid_summary_reads_the_mean_and_68_percent_range_of_each_axis():
    x1, c = np.linspace(-3, 3, 241), np.linspace(-0.3, 0.5, 321)
    loglike = -0.5 * ((x1[None] - 0.5) / 0.4) ** 2 - 0.5 * ((c[:, None] - 0.1) / 0.05) ** 2
    (m1, lo1, hi1), (mc, loc, hic) = dm._grid_summary(loglike, x1, c)
    assert m1 == pytest.approx(0.5, abs=1e-6) and hi1 - lo1 == pytest.approx(0.8, rel=0.01)
    assert mc == pytest.approx(0.1, abs=1e-6) and hic - loc == pytest.approx(0.1, rel=0.01)


def test_the_outputs_are_classification_fields_and_set_four_flags():
    names = {item.name for item in dataclasses.fields(Classification)}
    assert set(dm.DerivedOutputs().fields()) <= names and "errors_mismatch" not in dm.DerivedOutputs().fields()
    assert set(dm.DerivedOutputs().flags) == {"peak_unreliable", "poor_match", "dusty", "errors_mismatch"}
    out = dm.failed()
    assert out.sn_ia_status == out.ebv_status == "not measured: joint fit failed"
    assert out.match_quality == "not assessed: joint fit failed" and not any(out.flags.values())


def test_an_sn_ia_gives_its_peak_date_phases_template_and_stretch(sn_ia, model):
    z = float(GRID[TRUE_CELL])
    assert sn_ia.derived_class == "Ia" and sn_ia.derived_redshift == pytest.approx(z)
    up, down = sn_ia.peak_mjd_err_high, sn_ia.peak_mjd_err_low
    assert up > 0 and down > 0 and abs(sn_ia.peak_mjd - PEAK) < 2 * (1 + z)
    assert sn_ia.peak_unreliable_reason is None
    assert np.allclose(sn_ia.phase, REST_PHASES + (PEAK - sn_ia.peak_mjd) / (1 + z))
    assert len(sn_ia.phase_err_high) == len(sn_ia.phase_err_low) == len(sn_ia.phase)
    for high, low in zip(sn_ia.phase_err_high, sn_ia.phase_err_low):  # a later peak date gives an earlier phase
        assert (high, low) == pytest.approx((down / (1 + z), up / (1 + z)))
    (name, weight), *_ = sn_ia.closest_templates
    assert name == "Ia template 1" and weight > 0.5 and len(sn_ia.closest_templates) == 2
    assert sn_ia.sn_ia_status == "measured" and sn_ia.sn_ia_x1 > 0 and abs(sn_ia.sn_ia_c) < 0.1
    assert sn_ia.sn_ia_x1_err_low > 0 and sn_ia.sn_ia_x1_err_high >= 0  # at the grid's top, x1 can be its range's end
    assert sn_ia.ebv_status == "not measured: SN Ia" and sn_ia.ebv is None
    assert sn_ia.match_quality == "not assessed: no reference"


def test_the_outputs_do_not_depend_on_the_flux_unit(model, sn_ia):
    mjd, flux, error = make(0, 1)
    exact = derived_outputs(model, (mjd, flux * 2.0**-56, error * 2.0**-56), 0)  # a power of two changes no digit
    again = derived_outputs(model, (mjd, flux * 1e-17, error * 1e-17), 0)
    for name, within in (("peak_mjd", 5e-3), ("sn_ia_x1", 1e-3), ("sn_ia_c", 5e-3)):  # 32-bit floats in the fit
        assert getattr(exact, name) == getattr(sn_ia, name)
        assert getattr(again, name) == pytest.approx(getattr(sn_ia, name), abs=within)


def test_named_templates_and_the_scaled_ranges(model, sn_ia):
    fit, derived = model
    library, curves, errors, *_ = inputs()
    config = CONFIG | {"range_scale": {"peak_mjd": {"default": 3.0, "Ia": 2.0}, "sn_ia_x1": 0.5}}
    wider = dm.Derived(
        fit, NAMES, curves, errors, FUSION, config, sn_ia_templates(library), LAW, names={1: "SN 2011fe"}
    )
    out = derived_outputs((fit, wider), make(0, 1), 0)
    assert out.closest_templates[0][0] == "SN 2011fe"
    for name, factor in (("peak_mjd", 2.0), ("sn_ia_x1", 0.5), ("sn_ia_c", 1.0)):
        errors = [getattr(sn_ia, f"{name}_err_{side}") for side in ("high", "low")]
        assert getattr(out, name) == getattr(sn_ia, name)
        assert [getattr(out, f"{name}_err_{side}") for side in ("high", "low")] == pytest.approx(
            [factor * error for error in errors]
        )
    assert out.phase_err_high == pytest.approx([2 * error for error in sn_ia.phase_err_high])


def test_host_dust_is_found_in_a_reddened_transient_and_not_in_a_clean_one(model):
    dusty = derived_outputs(model, make(1, 0, av=1.2), 1)
    clean = derived_outputs(model, make(1, 0), 1)
    assert dusty.ebv_status == clean.ebv_status == "measured" and dusty.sn_ia_status == "not measured: not SN Ia"
    assert dusty.ebv - dusty.ebv_err_low < 1.2 / 3.1 < dusty.ebv + dusty.ebv_err_high
    assert dusty.p_dusty >= 0.9 and dusty.flags["dusty"] and not dusty.ebv_upper_limit
    assert clean.ebv_upper_limit and not clean.flags["dusty"]
    assert clean.ebv + clean.ebv_err_high < dusty.ebv - dusty.ebv_err_low


def test_the_class_colour_spread_widens_the_dust_range(model):
    fit, derived = model
    transient = make(1, 0, av=1.2)
    narrow = derived_outputs(model, transient, 1)
    derived.colour_spread["IIP"] = 0.8
    try:
        wide = derived_outputs(model, transient, 1)
    finally:
        derived.colour_spread["IIP"] = CONFIG["colour_spread"]["IIP"]
    assert wide.ebv_err_high + wide.ebv_err_low > narrow.ebv_err_high + narrow.ebv_err_low


def test_dust_is_not_measured_for_some_classes_or_below_s_n_1(model):
    fit, derived = model
    mjd, flux, error = make(1, 0)
    prepared = fit.prepare(mjd, flux, error)
    exposure = fit.exposure(prepared)
    assert derived.host_dust(prepared, 1, TRUE_CELL, exposure, 0.5) == {"ebv_status": "not measured: S/N below 1"}
    assert derived.host_dust(prepared, 1, TRUE_CELL, exposure, np.nan) == {"ebv_status": "not measured: no S/N"}
    assert derived.host_dust(prepared, 2, TRUE_CELL, exposure, 10.0) == {"ebv_status": "not measured: class"}
    derived.classes[1] = "SLSN"
    try:
        assert derived.host_dust(prepared, 1, TRUE_CELL, exposure, 10.0) == {"ebv_status": "not measured: class"}
    finally:
        derived.classes[1] = "IIP"


def test_the_sn_ia_stretch_and_colour_are_not_measured_below_s_n_1(model):
    fit, derived = model
    mjd, flux, error = make(0, 1)
    prepared = fit.prepare(mjd, flux, error)
    exposure = fit.exposure(prepared)
    assert derived.sn_ia_readout(prepared, 0, TRUE_CELL, exposure, 0.5) == {"sn_ia_status": "not measured: S/N below 1"}
    assert derived.sn_ia_readout(prepared, 0, TRUE_CELL, exposure, np.nan) == {"sn_ia_status": "not measured: no S/N"}
    assert derived.sn_ia_readout(prepared, 0, TRUE_CELL, exposure, 1.0)["sn_ia_status"] == "measured"


def test_a_class_without_templates_has_no_peak_date_and_no_templates(model):
    out = derived_outputs(model, make(1, 0), 2)
    assert out.derived_class == "IIn" and out.peak_mjd is None and out.phase is None
    assert out.closest_templates == [] and not out.flags["peak_unreliable"]


def test_the_peak_date_is_unreliable_at_the_dates_ends_or_when_very_bright(model):
    fit, derived = model
    mjd, flux, error = make(0, 1)
    prepared = fit.prepare(mjd, flux, error)
    exposure = fit.exposure(prepared)
    _, tied = fit.key_scans(prepared, [TRUE_CELL])[:, 0]
    for snr, reason in ((10.0, None), (150.0, "very bright"), (np.nan, None)):
        assert derived.peak_date(prepared, mjd, 0, TRUE_CELL, tied, exposure, snr)["peak_unreliable_reason"] == reason
    early = np.where(np.arange(len(sf.TRIAL_PHASES))[:, None] == 0, 100.0, 0.0) * np.ones_like(tied)
    out = derived.peak_date(prepared, mjd, 0, TRUE_CELL, early, exposure, 200.0)
    assert out["peak_unreliable_reason"] == "outside the dates tried"
    assert out["peak_mjd"] == pytest.approx(mjd[prepared.anchor] + 30 * (1 + GRID[TRUE_CELL]), abs=1.0)


def test_the_match_is_poor_when_it_fits_worse_than_the_reference_and_names_the_part(model):
    fit, derived = model
    mjd, flux, error = make(1, 0)
    prepared = fit.prepare(mjd, flux, error)
    exposure = fit.exposure(prepared)
    free, tied = fit.key_scans(prepared, [TRUE_CELL])[:, 0]
    spectra, light_curve_score = derived.match_scores(prepared, 1, TRUE_CELL, exposure)
    assert derived.match_scores(prepared, 2, TRUE_CELL, exposure) is None  # a class without templates
    # the template error's allowance makes the right template fit better than the noise alone would
    assert -20 < spectra < 0 and np.isfinite(light_curve_score)

    def quality(spectra_scores, light_curve_scores, snr=10.0, group="hydrogen-rich SN II", band_snr=12.0):
        n = len(spectra_scores)
        reference = {"spectra": spectra_scores, "light_curve": light_curve_scores, "snr": np.full(n, band_snr)}
        derived.reference = dm._reference(reference | {"group": np.full(n, group)})
        try:
            return derived.match_quality(prepared, 1, TRUE_CELL, free, tied, exposure, snr)
        finally:
            derived.reference = None

    below = (np.linspace(-50, spectra - 1, 100), np.linspace(-50, 50, 100))
    out = quality(*below)
    assert out["match_quality"] == "poor" and out["match_quality_part"] == "spectra"
    assert out["match_quality_p"] == pytest.approx(2 / 101)
    above = (np.linspace(spectra + 1, 50, 100), np.linspace(light_curve_score + 1, 50, 100))
    assert quality(*above)["match_quality"] == "good" and quality(*above)["match_quality_p"] == 1.0
    assert quality(*below, 3.9) == {"match_quality": "not assessed: S/N below 4"}
    assert quality(*below, np.nan) == {"match_quality": "not assessed: no S/N"}


def test_one_part_alone_sets_the_match_undoubled_and_with_neither_it_is_not_assessed(model):
    fit, derived = model
    mjd, flux, error = (part[1:2] for part in make(1, 0))  # one spectrum: no light-curve score
    few = np.where(np.arange(70) < dm.MATCH_MIN_ROWS - 4, flux, np.nan)  # too few bins for a spectra score
    found = {}
    for name, values in (("one", flux), ("few", few)):
        prepared = fit.prepare(mjd, values, error)
        exposure = fit.exposure(prepared)
        free, tied = fit.key_scans(prepared, [TRUE_CELL])[:, 0]
        scores = derived.match_scores(prepared, 1, TRUE_CELL, exposure)
        found[name] = scores, (prepared, 1, TRUE_CELL, free, tied, exposure, 10.0)
    (spectra, light_curve_score), args = found["one"]
    assert np.isfinite(spectra) and np.isnan(light_curve_score)
    assert np.isnan(found["few"][0]).all()
    n = 100
    reference = {
        "spectra": np.linspace(-50, spectra - 1, n),  # all fit better
        "light_curve": np.linspace(-50, 50, n),
        "snr": np.full(n, 12.0),
        "group": np.full(n, "hydrogen-rich SN II"),
    }
    derived.reference = dm._reference(reference)
    try:
        out = derived.match_quality(*args)
        assert out == {
            "match_quality": "poor",
            "match_quality_p": pytest.approx(1 / 101),
            "match_quality_part": "spectra",
        }
        assert derived.match_quality(*found["few"][1]) == {"match_quality": "not assessed: insufficient coverage"}
    finally:
        derived.reference = None


def test_the_match_is_ranked_within_its_s_n_band_and_its_answer_s_class_group(model):
    fit, derived = model
    mjd, flux, error = make(1, 0)  # class 1 is IIP, of the group hydrogen-rich SN II
    prepared = fit.prepare(mjd, flux, error)
    exposure = fit.exposure(prepared)
    free, tied = fit.key_scans(prepared, [TRUE_CELL])[:, 0]
    spectra, _ = derived.match_scores(prepared, 1, TRUE_CELL, exposure)
    n = dm.MATCH_LEAST
    below, above = np.full(n, spectra - 5.0), np.full(n, spectra + 5.0)
    reference = {  # at S/N 12 the group's 50 all fit better and another group's all worse; at S/N 5, 10 of 50 worse
        "spectra": np.r_[below, above, below[:40], above[:10]],
        "light_curve": np.full(3 * n, np.nan),
        "snr": np.r_[np.full(2 * n, 12.0), np.full(n, 5.0)],
        "group": np.r_[np.full(n, "hydrogen-rich SN II"), np.full(n, "SN Ia"), np.full(n, "hydrogen-rich SN II")],
    }

    def p_value(reference, snr):
        derived.reference = dm._reference(reference)
        try:
            return derived.match_quality(prepared, 1, TRUE_CELL, free, tied, exposure, snr)["match_quality_p"]
        finally:
            derived.reference = None

    assert p_value(reference, 12.0) == pytest.approx(2 / (n + 1))  # among its own group in its band
    assert p_value(reference, 5.0) == pytest.approx(22 / (n + 1))  # in another band
    few = {key: value[40:] for key, value in reference.items()}  # 10 of its group: the whole band
    assert p_value(few, 12.0) == 1.0


def test_the_cell_scored_is_the_one_asked_for_and_the_outputs_are_plain_python(model, sn_ia):
    fit, derived = model
    mjd, flux, error = make(0, 1)
    prepared = fit.prepare(mjd, flux, error)
    result = fit.fit(mjd, flux, error)
    scans = fit.key_scans(prepared, [TRUE_CELL])[:, 0]
    keys = derived._keys(0)
    dates, templates = len(sf.TRIAL_PHASES), keys.stop - keys.start
    reduced = dm.logsumexp(scans[:, :, keys], (1, 2)) - np.log(dates * templates)
    assert np.allclose(reduced, result.log_ratio[:, 0, TRUE_CELL], rtol=1e-6, atol=0)  # summed in 32-bit floats
    for name, value in sn_ia.fields().items():
        for item in np.ravel(np.asarray(value, dtype=object)) if isinstance(value, (list, tuple)) else [value]:
            assert item is None or type(item) in (str, bool, float, int), (name, type(item))


def test_a_peak_date_prior_counts_in_full_in_the_peak_date(model):
    fit, derived = model
    sigma = 5 * (1 + float(GRID[TRUE_CELL]))
    mjd, flux, error = make(0, 1, snr=0.0, seed=7)  # noise alone: the date comes from the prior
    prepared = fit.prepare(mjd, flux, error, peak_prior=(PEAK, sigma))
    out, _ = derived(prepared, mjd, 0, TRUE_CELL, fit.exposure(prepared), 10.0)
    assert abs(out.peak_mjd - PEAK) < 0.5 * sigma
    assert (
        0.7 * sigma < (out.peak_mjd_err_high + out.peak_mjd_err_low) / 2 < 1.25 * sigma
    )  # weighted as B is, it would be about sigma / √0.35


def test_the_noise_scale_is_the_spectra_s_median_and_flags_errors_that_do_not_match(model):
    fit, derived = model
    for told, mismatch in ((1.0, False), (0.5, True)):
        mjd, flux, _ = make(0, 1, snr=3.0, seed=11)
        prepared = fit.prepare(mjd, flux, np.full_like(flux, told))
        free, tied = fit.key_scans(prepared, [TRUE_CELL])[:, 0]
        out = derived.noise_scale(prepared, 0, TRUE_CELL, free, tied, fit.exposure(prepared), 2.0)
        assert out["errors_mismatch"] == mismatch and (out["noise_scale"] > 1.5) == mismatch
    assert derived.noise_scale(prepared, 0, TRUE_CELL, free, tied, fit.exposure(prepared), np.nan) == {}
    assert derived.noise_scale(prepared, 2, TRUE_CELL, free, tied, fit.exposure(prepared), 2.0) == {}


def test_an_output_that_raises_is_not_measured_and_the_others_stand(model, monkeypatch):
    fit, derived = model
    mjd, flux, error = make(0, 1)
    prepared = fit.prepare(mjd, flux, error)

    def broken(*args):
        raise ValueError("no dust today (faked)")

    monkeypatch.setattr(derived, "sn_ia_readout", broken)
    out, failures = derived(prepared, mjd, 0, TRUE_CELL, fit.exposure(prepared), 10.0)
    assert failures == {"SN Ia stretch and colour": "ValueError: no dust today (faked)"}
    assert out.sn_ia_status == "not measured: error" and out.peak_mjd is not None and out.closest_templates
