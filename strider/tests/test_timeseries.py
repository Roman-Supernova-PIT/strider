"""The time-series network: small networks with random weights reading a small template similarity, and the rebinning
of one spectrum."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from strider import timeseries  # noqa: E402
from strider.preprocess import network_rows, rows, series_rows  # noqa: E402
from strider.tests.test_comparison import TRAINED, toy_comparison  # noqa: E402
from strider.tests.test_preprocess import PROFILE, gapped, spectra  # noqa: E402
from strider.timeseries import TimeSeries  # noqa: E402


def test_a_row_is_the_inverse_variance_mean_of_the_original_pixels_it_holds():
    edges = np.array([1.0, 2.0, 3.0, 4.0])
    wavelength = np.array([1.2, 1.8, 2.5, 3.1, 3.4, 3.9])
    flux, error = np.array([1.0, 3.0, 5.0, 2.0, 4.0, 6.0]), np.array([1.0, 1.0, 1.0, 1.0, 2.0, np.nan])
    f, e, w = series_rows(wavelength, flux, error, np.ones(6, bool), edges)
    assert f[0] == pytest.approx(2.0) and e[0] == pytest.approx(1 / np.sqrt(2)) and w[0] == pytest.approx(1.5)
    assert np.isnan(f[1])  # one pixel is too few
    assert f[2] == pytest.approx((2.0 + 4.0 / 4) / 1.25)  # the NaN error is left out


# the networks


def toy_network(seed, width=8, layers=1):
    torch.manual_seed(seed)
    network = timeseries._SeriesNetwork(
        inputs=210,
        hidden=16,
        width=width,
        layers=layers,
        heads=4,
        feedforward=16,
        head_width=16,
        channels=4,
        periods=9,
        trained=TRAINED,
    )
    with torch.no_grad():
        network.freq.copy_(torch.tensor(2 * np.pi / 2.0 ** np.arange(1, 10)))
        for parameter in (network.query, network.stack_type, network.weight.weight, *network.conv[-1].parameters()):
            parameter.normal_(0.0, 0.3)
    return network.state_dict()


def toy_priors(networks, seed=2):
    """Each network's training prior: random on the trained cells, with some of them empty."""
    rng = np.random.default_rng(seed)
    priors = rng.random((networks, *TRAINED.shape)) * TRAINED * (rng.random((networks, *TRAINED.shape)) > 0.2)
    return priors / priors.sum((1, 2), keepdims=True)


@pytest.fixture(scope="module")
def comparison():
    return toy_comparison()


@pytest.fixture(scope="module")
def networks(comparison):
    return TimeSeries([toy_network(seed) for seed in range(2)], toy_priors(2), comparison)


@pytest.fixture(scope="module")
def series_rows_of_a_transient():
    found = gapped()
    return (found.mjd, *network_rows(found, PROFILE))


def test_the_term_is_a_log_posterior_on_the_trained_cells_and_minus_infinity_elsewhere(
    networks, series_rows_of_a_transient
):
    term = networks.score(*series_rows_of_a_transient)
    assert term.shape == TRAINED.shape and term.dtype == np.float64
    assert np.isfinite(term[TRAINED]).all() and np.isneginf(term[~TRAINED]).all()
    assert np.exp(term[TRAINED]).sum() == pytest.approx(1.0, rel=1e-6)
    assert np.array_equal(term, networks.score(*series_rows_of_a_transient))


def test_the_term_is_the_log_of_the_networks_mean_probability_per_cell(
    comparison, networks, series_rows_of_a_transient
):
    alone = [
        TimeSeries([toy_network(seed)], toy_priors(2)[seed : seed + 1], comparison).score(*series_rows_of_a_transient)
        for seed in range(2)
    ]
    mean = np.log(0.5 * (np.exp(alone[0]) + np.exp(alone[1])))
    np.testing.assert_allclose(networks.score(*series_rows_of_a_transient)[TRAINED], mean[TRAINED], rtol=1e-6)


def test_a_network_that_answers_its_training_prior_gives_a_flat_term():
    prior = toy_priors(1)[0]
    out = np.where(TRAINED, np.log(np.where(prior > 0, prior, 1e-30)), -1e9).astype(np.float32)
    flat = timeseries._prior_divided(out, prior, TRAINED).reshape(TRAINED.shape)
    np.testing.assert_allclose(np.exp(flat[TRAINED]), 1.0 / TRAINED.sum(), rtol=1e-5)
    assert np.isneginf(flat[~TRAINED]).all()


def test_a_trained_cell_the_prior_leaves_empty_takes_its_class_value_between_its_neighbours():
    prior = np.where(TRAINED, 1.0, 0.0)
    prior[0, 2:5] = 0.0
    out = np.zeros(TRAINED.shape, np.float32)
    out[0] = np.arange(TRAINED.shape[1])  # the class's evidence rises by one per grid redshift
    divided = timeseries._prior_divided(out, prior / prior.sum(), TRAINED).reshape(TRAINED.shape)
    np.testing.assert_allclose(np.diff(divided[0]), 1.0, rtol=1e-6)


def test_the_term_does_not_depend_on_the_dates_origin_or_the_flux_unit(networks):
    found = rows(*spectra())
    reference = networks.score(found.mjd, *network_rows(found, PROFILE))
    np.testing.assert_array_equal(networks.score(found.mjd + 1000.0, *network_rows(found, PROFILE)), reference)
    scaled = rows(*spectra(unit=2.0**30))
    np.testing.assert_array_equal(networks.score(scaled.mjd, *network_rows(scaled, PROFILE)), reference)


def test_the_networks_sizes_are_read_from_their_weights(comparison, series_rows_of_a_transient):
    other = TimeSeries([toy_network(5, width=12, layers=2)], toy_priors(1), comparison)
    assert other.networks[0].query.shape[-1] == 12 and len(other.networks[0].across.layers) == 2
    assert np.isfinite(other.score(*series_rows_of_a_transient)[TRAINED]).all()


def test_networks_or_priors_for_other_cells_are_refused(comparison):
    state = toy_network(0)
    state["valid"] = torch.ones_like(state["valid"])
    with pytest.raises(ValueError, match="trained on other classes and redshifts"):
        TimeSeries([state], toy_priors(1), comparison)
    with pytest.raises(ValueError, match="time_series_priors.npy"):
        TimeSeries([toy_network(0)], toy_priors(2), comparison)
