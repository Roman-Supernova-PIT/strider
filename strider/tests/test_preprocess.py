import numpy as np
import pytest

from strider.preprocess import (
    ROW_EDGES,
    NoLevelError,
    Rows,
    fill_seed,
    network_rows,
    rows,
    series_rows,
    snr_per_100A,
    transient_level,
)

# the wavelength bins, the time-series network's input and the S/N per 100 Å

PROFILE = np.linspace(2.0, 1.0, 70)  # an error profile for the 70 wavelength bins


def spectra(levels=(1.0, 1.0, 0.5), unit=1.0, pixels=200, seed=0, red=17900.0):
    """Prism spectra from 7500 Å to ``red``, 5 days apart, the k-th with flux 3 (k + 1) and errors about
    ``levels[k]`` times the profile on the bins."""
    wavelength = np.geomspace(7500.0, red, pixels)
    shape = np.interp(wavelength, np.geomspace(7600.0, 17800.0, 70), PROFILE) * np.sqrt(2.8)
    parts = []
    for k, level in enumerate(levels):
        error = level * shape
        flux = 3.0 * (k + 1) + error * np.random.default_rng([seed, k]).normal(size=pixels)
        parts.append((wavelength, unit * flux, unit * error, 61000.0 + 5 * k))
    return [list(x) for x in zip(*parts)]


def gapped(levels=(1.0, 1.0, 0.5), unit=1.0, seed=0):
    wavelength, flux, error, mjd = spectra(levels, unit, seed=seed)
    gap = (wavelength[0] > 12000.0) & (wavelength[0] < 13000.0)
    return rows(wavelength, flux, error, mjd, [gap, None, None])


def test_a_spectrums_rows_are_its_series_rows_in_float32_and_spectra_come_in_date_order():
    wavelength, flux, error, mjd = spectra()
    order = [2, 0, 1]
    found = rows(*([part[i] for i in order] for part in (wavelength, flux, error, mjd)))
    assert found.mjd.tolist() == sorted(mjd) and found.used.tolist() == [1, 2, 0]
    expected = series_rows(wavelength[0], flux[0], error[0], np.ones(200, bool), ROW_EDGES)
    for got, want in zip((found.flux[0], found.error[0], found.wave[0]), expected):
        assert got.dtype == np.float32
        np.testing.assert_array_equal(got, want.astype(np.float32))


def test_a_spectrum_with_fewer_than_20_rows_is_dropped_and_reported():
    wavelength, flux, error, mjd = spectra()
    short = np.where(wavelength[1] < 9000.0, error[1], np.nan)
    found = rows(wavelength, flux, [error[0], short, error[2]], mjd)
    assert found.used.tolist() == [0, 2]
    assert found.dropped == {1: "fills fewer than 20 of the 70 wavelength bins from 7600 to 17800 Å"}
    wide = (
        r"no spectrum fills 20 of the 70 wavelength bins from 7600 to 17800 Å \(are the pixels wider than the bins\?\)"
    )
    with pytest.raises(ValueError, match=wide):
        rows([wavelength[1]], [flux[1]], [short], [mjd[1]])
    for unit in (1e-4, 1e4):  # microns, and Å read as microns
        with pytest.raises(ValueError, match=r"all outside that range: check their unit \(--wavelength-unit") as raised:
            rows([wavelength[0] * unit], [flux[0]], [error[0]], [mjd[0]])
        assert "pixels wider" not in str(raised.value)
    with pytest.raises(ValueError, match="errors are required"):
        rows(wavelength, flux, None, mjd)


def test_the_time_series_rows_do_not_depend_on_the_flux_unit():
    base = network_rows(rows(*spectra()), PROFILE)
    for unit in (2.0**-60, 2.0**40):  # powers of two, so every rescaled value is exact
        scaled = network_rows(rows(*spectra(unit=unit)), PROFILE)
        np.testing.assert_array_equal(scaled[0], base[0])
        np.testing.assert_array_equal(scaled[1], base[1])
    assert (base[1] == PROFILE).all()


def test_one_factor_for_the_transient_keeps_its_spectras_relative_brightness():
    found = rows(*spectra(levels=(1.0, 1.0, 0.5)))
    band = (found.wave >= 10000.0) & (found.wave <= 16000.0)
    levels = [np.median(e[b] / PROFILE[b]) for e, b in zip(found.error.astype(float), band)]
    assert levels[2] == pytest.approx(0.5 * levels[0], rel=1e-6)
    assert transient_level(found, PROFILE) == np.median(levels)
    flux, _ = network_rows(found, PROFILE)
    np.testing.assert_array_equal(flux, found.flux.astype(float) / np.median(levels))
    as_given, _ = network_rows(found, PROFILE, factor=1.0)
    np.testing.assert_array_equal(as_given, found.flux.astype(float))


def test_rows_without_a_value_are_filled_with_noise_at_the_profile_seeded_by_the_rows():
    found = gapped()
    empty = ~np.isfinite(found.flux)
    assert empty[0].sum() > 3 and not empty[1:].any()
    flux, error = network_rows(found, PROFILE, factor=1.0)
    assert np.isfinite(flux).all() and (error == PROFILE).all()
    np.testing.assert_array_equal(flux[~empty], found.flux[~empty].astype(float))
    noise = PROFILE * np.random.default_rng(found.seed).standard_normal(found.flux.shape)
    np.testing.assert_array_equal(flux[empty], noise[empty])
    np.testing.assert_array_equal(network_rows(gapped(), PROFILE, factor=1.0)[0], flux)
    assert gapped(levels=(1.0, 1.0, 0.6)).seed != found.seed


@pytest.mark.parametrize("unit", [1e-17, 3.0, 1e3])
def test_the_fill_does_not_depend_on_the_flux_unit(unit):
    """Not only for powers of two: the seed comes from the bins before they are rounded to float32."""
    for seed in range(20):
        found, scaled = gapped(seed=seed), gapped(unit=unit, seed=seed)
        assert scaled.seed == found.seed == fill_seed(found.mjd, *(x.astype(float) for x in (found.flux, found.error)))
        empty = ~np.isfinite(found.flux)
        flux, scaled_flux = network_rows(found, PROFILE)[0], network_rows(scaled, PROFILE)[0]
        np.testing.assert_array_equal(scaled_flux[empty], flux[empty])
        np.testing.assert_allclose(scaled_flux[~empty], flux[~empty], rtol=1e-6)


def test_the_fill_is_the_same_in_a_new_process():
    import subprocess
    import sys

    code = (
        "from strider.tests.test_preprocess import PROFILE, gapped; from strider.preprocess import network_rows; "
        "print(network_rows(gapped(), PROFILE)[0].tobytes().hex())"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == network_rows(gapped(), PROFILE)[0].tobytes().hex()


@pytest.mark.parametrize("mjd", [[61000.0, 61005.0, 61010.0], [-10.0, -3.0, 4.0]])
def test_a_row_with_a_vast_error_and_no_significant_flux_is_read_as_a_row_without_a_value(mjd):
    """Dates may be any days, such as days from peak."""
    wavelength, flux, error, _ = spectra()
    red = wavelength[0] > 17000.0
    found = rows(
        wavelength,
        [flux[0], np.where(red, 1e8 * error[1], flux[1]), flux[2]],
        [np.where(red, 1e7 * error[0], error[0]), np.where(red, 1e7 * error[1], error[1]), error[2]],
        mjd,
    )
    flux_rows, _ = network_rows(found, PROFILE, factor=1.0)
    replaced = found.error[0] > 10 * PROFILE
    assert replaced.sum() >= 2
    noise = PROFILE * np.random.default_rng(int(round(mjd[0] * 1e6)) % 2**64).standard_normal(70)
    np.testing.assert_array_equal(flux_rows[0][replaced], noise[replaced])
    kept = found.error[1] > 10 * PROFILE  # a bin with significant flux keeps it
    assert kept.sum() >= 2
    np.testing.assert_array_equal(flux_rows[1][kept], found.flux[1][kept].astype(float))


def test_the_snr_per_100A_is_the_band_integral_of_the_coadd_over_root_60():
    rng = np.random.default_rng(4)
    wavelength = np.geomspace(7400.0, 18300.0, 300)
    flux = [1.0 + 0.3 * rng.normal(size=300) for _ in range(3)]
    error = [0.5 + rng.random(300) for _ in range(3)]
    use = [np.ones(300, bool)] + [rng.random(300) > 0.1 for _ in range(2)]
    precision = sum(np.where(u, 1 / e**2, 0.0) for e, u in zip(error, use))
    weighted = sum(np.where(u, f / e**2, 0.0) for f, e, u in zip(flux, error, use))
    band = (wavelength >= 10000.0) & (wavelength <= 16000.0) & (precision > 0)
    d = np.gradient(wavelength)[band]
    integral = np.sum(d * weighted[band] / precision[band]) / np.sqrt(np.sum(d**2 / precision[band]))
    expected = integral / np.sqrt(60.0)
    assert snr_per_100A([wavelength] * 3, flux, error, use) == pytest.approx(expected, rel=1e-12)
    tiny = snr_per_100A([wavelength] * 3, [f * 1e-19 for f in flux], [e * 1e-19 for e in error], use)
    assert tiny == pytest.approx(expected, rel=1e-12)
    shifted = [wavelength, wavelength + 0.2 * np.gradient(wavelength), wavelength]
    assert snr_per_100A(shifted, flux, error, use) == pytest.approx(expected, rel=1e-12)
    assert np.isnan(snr_per_100A([wavelength] * 3, flux, error, [u & (wavelength < 12500.0) for u in use]))


def test_spectra_covering_less_than_90_percent_of_1_to_1_6_microns_have_no_snr_per_100A():
    rng = np.random.default_rng(5)
    wavelength = np.geomspace(7400.0, 18300.0, 300)
    flux, error = 2.0 + rng.normal(size=300), np.full(300, 1.0)
    blue, red = wavelength < 12000.0, wavelength >= 12000.0  # the blue part has more pixels
    whole = snr_per_100A([wavelength], [flux], [error], [np.ones(300, bool)])
    halves = [(wavelength[m], flux[m], error[m], np.ones(m.sum(), bool)) for m in (blue, red)]
    assert np.isnan(snr_per_100A(*zip(halves[0])))
    short = wavelength < 13000.0
    assert np.isnan(snr_per_100A([wavelength[short]], [flux[short]], [error[short]], [np.ones(short.sum(), bool)]))
    assert snr_per_100A(*zip(*halves)) == pytest.approx(whole, rel=1e-3)  # the red half's pixels are kept


def test_a_run_of_missing_pixels_is_a_gap_in_the_coverage_that_its_neighbours_do_not_bridge():
    rng = np.random.default_rng(6)
    wavelength = np.geomspace(7400.0, 18300.0, 300)
    flux, error = 2.0 + rng.normal(size=300), np.full(300, 1.0)
    kept = (wavelength < 11000.0) | (wavelength > 14000.0)  # half of 1.0-1.6 µm left out, not masked
    assert np.isfinite(snr_per_100A([wavelength], [flux], [error], [np.ones(300, bool)]))
    assert np.isnan(snr_per_100A([wavelength[kept]], [flux[kept]], [error[kept]], [np.ones(kept.sum(), bool)]))
    other = (wavelength < 12000.0) | (wavelength > 13000.0)  # another spectrum fills most of the gap
    both = [(wavelength[m], flux[m], error[m], np.ones(m.sum(), bool)) for m in (kept, other)]
    assert np.isnan(snr_per_100A(*zip(*both)))  # 1.2-1.3 µm is still missing: 85% of the bins covered
    other = wavelength > 10500.0
    both = [(wavelength[m], flux[m], error[m], np.ones(m.sum(), bool)) for m in (kept, other)]
    assert np.isfinite(snr_per_100A(*zip(*both)))


def test_the_rows_give_the_snr_per_100A_of_the_spectra_used():
    wavelength, flux, error, mjd = spectra()
    found = rows(wavelength, flux, error, mjd)
    assert found.snr_per_100A == snr_per_100A(wavelength, flux, error, [np.ones(200, bool)] * 3) > 0


def test_a_transient_without_a_row_from_1_to_1_6_microns_has_no_level_and_only_the_fit_can_read_it():
    found = rows(*spectra(red=9990.0, pixels=120))
    assert len(found.mjd) == 3 and np.isnan(found.snr_per_100A)
    with pytest.raises(NoLevelError, match="flux level is unknown"):
        transient_level(found, PROFILE)
    with pytest.raises(NoLevelError):
        network_rows(found, PROFILE)
    assert issubclass(NoLevelError, ValueError) and np.isfinite(network_rows(found, PROFILE, factor=1.0)[0]).all()
    wave = np.where(found.wave < 10000.0, found.wave, np.nan)
    with pytest.raises(NoLevelError):
        transient_level(Rows(found.mjd, found.flux, found.error, wave, found.used, found.seed), PROFILE)
