"""The joint spectral fit on a small synthetic library: its tables, its pieces against direct calculation, and a
transient made from one of its templates."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
integrate = pytest.importorskip("scipy.integrate")

from strider import spectral_fit as sf  # noqa: E402
from strider.tests.synthetic_package import prism  # noqa: E402

CLASSES = 3  # the third has no templates
GRID = np.expm1(np.linspace(0.0, np.log1p(1.5), 24)).astype(np.float32)
REST_GRID = np.arange(np.log(1500.0), np.log(25000.0), 0.003)
CENTRES = np.array([-20.0, -10.0, 0.0, 10.0, 20.0, 40.0, 70.0, 100.0])
EDGES = np.r_[-25.0, 0.5 * (CENTRES[1:] + CENTRES[:-1]), 115.0]
WAVE = np.sqrt(sf.ROW_EDGES[1:] * sf.ROW_EDGES[:-1])
DAYS = np.arange(-30.0, 200.0 + 1e-9)
TRUE_CLASS, TRUE_TEMPLATE, TRUE_CELL = 0, 1, 14


def spectrum(cls, template):
    lam, width = np.exp(REST_GRID), 250.0 + 150.0 * template
    bumps = sum(np.exp(-0.5 * ((lam - at) / width) ** 2) for at in ((5000.0, 6600.0), (5600.0, 8000.0))[cls])
    return (lam / 5000.0) ** (-1.0 + cls) * (1 + 0.6 * bumps)


def light_curve(cls, days):
    rise, fall = (12.0, 30.0)[cls], (18.0, 70.0)[cls]
    return np.where(days < 0, np.exp(-0.5 * (days / rise) ** 2), np.exp(-days / fall))


@pytest.fixture(scope="module")
def inputs():
    cls, template, knot, rest = [], [], [], []
    for c in range(2):
        for t in range(2):
            for b in range(len(CENTRES)):
                if (c, t, b) == (1, 0, 3):  # a template spectrum missing at a phase inside its range
                    continue
                cls.append(c), template.append(t), knot.append(b), rest.append(spectrum(c, t))
    templates = dict(
        cls=np.array(cls),
        template=np.array(template),
        bin=np.array(knot),
        rest=np.array(rest, np.float32),
        rest_grid=REST_GRID,
        centres=CENTRES,
        edges=EDGES,
        wave=WAVE,
    )
    nodes = np.linspace(0.0, np.log1p(2.0), 5)
    shape = np.array([light_curve(min(c, 1), DAYS) for c in range(CLASSES)])
    mean = np.broadcast_to(0.25 * shape[:, None, None], (CLASSES, 4, len(nodes), len(DAYS))).copy()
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
    errors = dict(f=np.full((CLASSES, len(CENTRES)), 0.05), colour=0.1)
    trained = np.ones((CLASSES, len(GRID)), bool)
    trained[:, :2] = False
    return templates, curves, errors, np.ones(len(WAVE)), GRID, trained


@pytest.fixture(scope="module")
def model(inputs):
    """The fit in 64-bit floats, for the checks of its maths."""
    return sf.JointFit(*inputs, dtype=torch.float64)


@pytest.fixture(scope="module")
def model32(inputs):
    return sf.JointFit(*inputs)


@pytest.fixture(scope="module")
def transient(inputs):
    """Five spectra of the true template at the true redshift, peaking at MJD 60003, at S/N about 40 per bin."""
    z = float(GRID[TRUE_CELL])
    rows = sf.template_rows(spectrum(TRUE_CLASS, TRUE_TEMPLATE)[None].astype(np.float32), REST_GRID, [z])[0, 0]
    rest_phase = np.array([-8.0, 0.0, 9.0, 21.0, 40.0])
    mjd = 60003.0 + rest_phase * (1 + z)
    rng = np.random.default_rng(5)
    clean = 40.0 * light_curve(TRUE_CLASS, rest_phase)[:, None] * rows[None]
    error = np.ones_like(clean)
    return mjd, clean + rng.standard_normal(clean.shape), error


@pytest.fixture(scope="module")
def result(model, transient):
    return model.fit(*transient)


@pytest.fixture(scope="module")
def result32(model32, transient):
    return model32.fit(*transient)


def near_top(evidence, other):
    """The largest |difference| of A and B from ``other`` within 20 nats of their top, where 32-bit floats keep
    within 0.2 nats; the same cells finite."""
    gaps = []
    for e, f in zip(evidence, other):
        finite = np.isfinite(e)
        assert np.array_equal(finite, np.isfinite(f))
        near = finite & (np.where(finite, e, -np.inf) >= e[finite].max() - 20)
        gaps.append(np.max(np.abs(e[near] - f[near])))
    return max(gaps)


def test_template_rows_average_each_row_and_drop_spectra_covering_too_few_rows():
    flat = np.ones((1, len(REST_GRID)), np.float32)
    rows = sf.template_rows(flat, REST_GRID, [0.0, 0.5])
    assert rows.shape == (2, 1, 70) and rows.dtype == np.float32
    assert np.all(rows == 1.0)
    short = np.where(REST_GRID < np.log(9000.0), 1.0, np.nan).astype(np.float32)[None]
    at_zero = sf.template_rows(short, REST_GRID, [0.0])[0, 0]
    assert np.isnan(at_zero).all()  # 9000 Å covers under 40% of the bins at z = 0
    at_half = sf.template_rows(short, REST_GRID, [0.5])[0, 0]
    assert np.isfinite(at_half[:40]).all() and np.isnan(at_half[-5:]).all()


def plain_rows(rest, rest_grid, redshifts):
    """`template_rows` without the prism's pixels and resolution as packages before 0.5.0 were made with it."""
    edges = np.log(sf.ROW_EDGES)
    points = edges[:-1, None] + np.diff(edges)[:, None] * (np.arange(sf.ROW_POINTS) + 0.5) / sf.ROW_POINTS
    out = np.empty((len(redshifts), len(rest), len(points)), np.float32)
    for at, z in enumerate(redshifts):
        x = (points - np.log1p(z)).ravel()
        i = (x - rest_grid[0]) / (rest_grid[1] - rest_grid[0])
        i0 = np.clip(np.floor(i).astype(int), 0, len(rest_grid) - 2)
        r = i - i0
        v = (1 - r) * rest[:, i0] + r * rest[:, i0 + 1]
        v = np.where((i >= 0) & (i <= len(rest_grid) - 1), v, np.nan)
        out[at] = v.reshape(len(rest), *points.shape).mean(-1)
    out[np.isfinite(out).mean(-1) < sf.COVERAGE] = np.nan
    return out


def test_template_rows_without_the_prisms_pixels_and_resolution_are_as_before(inputs):
    rest, rest_grid = inputs[0]["rest"], inputs[0]["rest_grid"]
    rest = np.where(np.arange(len(rest_grid)) % 97 == 0, np.nan, rest).astype(np.float32)
    assert np.array_equal(sf.template_rows(rest, rest_grid, GRID), plain_rows(rest, rest_grid, GRID), equal_nan=True)


PRISM_REST = np.arange(np.log(3000.0), np.log(20000.0), 0.0015)
PRISM_Z = [0.0, 0.35, 0.9, 1.6]


def prism_spectra():
    """Spectra with narrow features, one with a gap, one ending at 9000 Å, one without flux and one without flux in
    the blue."""
    lam = np.exp(PRISM_REST)
    lines = 1 + sum(0.8 * np.exp(-0.5 * ((lam - at) / 25.0) ** 2) for at in (4100.0, 5900.0, 6563.0, 7700.0))
    smooth = (lam / 5000.0) ** -1.5 * lines
    return np.array(
        [
            smooth,
            np.where((lam > 7000.0) & (lam < 7030.0), np.nan, smooth),
            np.where(lam < 9000.0, smooth, np.nan),
            np.zeros_like(lam),
            np.where(lam < 6000.0, 0.0, smooth),
        ],
        np.float32,
    )


def prism_by_steps(rest, rest_grid, z, native, resolution):
    """The wavelength bins as the prism sees them, step by step at one redshift: each spectrum blurred, the blurred
    spectrum averaged over each pixel's points and the pixels over each bin, NaN carried through every step."""
    x = rest_grid + np.log1p(z)
    sigma = 1 / (np.sqrt(8 * np.log(2)) * np.interp(np.exp(x), *resolution))
    blurred = np.empty(rest.shape)
    for j in range(len(x)):
        d = (x - x[j]) / sigma[j]
        near = np.abs(d) <= 3
        weight = np.exp(-0.5 * d[near] ** 2)
        blurred[:, j] = rest[:, near].astype(float) @ (weight / weight.sum())
    pixels = []
    for lo, hi in np.log(native).T:
        points = lo + (hi - lo) * (np.arange(sf.ROW_POINTS) + 0.5) / sf.ROW_POINTS - np.log1p(z)
        on = (points >= rest_grid[0]).all() and (points <= rest_grid[-1]).all()
        pixels.append([np.interp(points, rest_grid, b).mean() if on else np.nan for b in blurred])
    pixels, centres = np.array(pixels), native.mean(0)
    bins = np.array(
        [pixels[(centres >= lo) & (centres < hi)].mean(0) for lo, hi in zip(sf.ROW_EDGES[:-1], sf.ROW_EDGES[1:])]
    ).T
    bins[np.isfinite(bins).mean(-1) < sf.COVERAGE] = np.nan
    bins[~(np.abs(np.nan_to_num(bins)) > 0).any(-1)] = np.nan
    return bins


def test_template_rows_with_the_prisms_pixels_and_resolution_are_its_view_step_by_step():
    native, resolution = prism().values()
    rest = prism_spectra()
    rows = sf.template_rows(rest, PRISM_REST, PRISM_Z, native, resolution)
    assert rows.shape == (len(PRISM_Z), len(rest), 70) and rows.dtype == np.float32
    for at, z in enumerate(PRISM_Z):
        expected = prism_by_steps(rest, PRISM_REST, z, native, resolution)
        assert np.array_equal(np.isnan(rows[at]), np.isnan(expected))
        np.testing.assert_allclose(rows[at], expected, rtol=1e-5, atol=1e-6)
    assert not np.allclose(rows[1, 0], sf.template_rows(rest[:1], PRISM_REST, [0.35])[0, 0], rtol=0.01)


def test_the_prisms_bins_are_nan_where_its_blur_or_pixels_leave_the_spectrum_and_for_no_flux():
    native, resolution = prism().values()
    lam = np.exp(PRISM_REST)
    flat = np.ones((1, len(lam)), np.float32)

    def rows(rest, z, **prism):
        return sf.template_rows(rest.astype(np.float32), PRISM_REST, [z], **prism)[0, 0]

    np.testing.assert_allclose(rows(flat, 0.35, native=native, resolution=resolution), 1.0, rtol=1e-6)
    gap = np.where((lam > 7000.0) & (lam < 7030.0), np.nan, flat)  # at 9450-9490 Å observed
    blurred, points = rows(gap, 0.35, native=native, resolution=resolution), rows(gap, 0.35)
    nan = np.flatnonzero(np.isnan(blurred))
    assert np.searchsorted(sf.ROW_EDGES, 9470.0) - 1 in nan and np.all(np.diff(nan) == 1)
    assert set(np.flatnonzero(np.isnan(points))) < set(nan)  # the blur reaches further than the points
    far = (sf.ROW_EDGES[1:] < 9450.0 - 300) | (sf.ROW_EDGES[:-1] > 9490.0 + 300)
    np.testing.assert_allclose(blurred[far], 1.0, rtol=1e-6)
    blue = rows(flat, 1.6, native=native, resolution=resolution)  # 3000 Å is 7800 Å observed
    nan = np.flatnonzero(np.isnan(blue))
    assert nan.tolist() == list(range(len(nan))) and 1 <= len(nan) < 5
    np.testing.assert_allclose(blue[len(nan) :], 1.0, rtol=1e-6)
    short = np.where(lam < 8000.0, flat, np.nan)
    assert np.isnan(rows(short, 0.0, native=native, resolution=resolution)).all()  # under 40% of the bins
    red = rows(short, 0.9, native=native, resolution=resolution)  # to 15,200 Å observed
    assert np.isfinite(red[sf.ROW_EDGES[1:] < 14800.0]).all() and np.isnan(red[sf.ROW_EDGES[:-1] > 15200.0]).all()
    assert np.isnan(rows(0 * flat, 0.35, native=native, resolution=resolution)).all()  # no flux in any bin
    assert (rows(0 * flat, 0.35) == 0).all()
    half = rows(np.where(lam < 7000.0, 0.0, flat), 0.35, native=native, resolution=resolution)
    assert np.isfinite(half).all() and half[0] == 0 and half[-1] > 0


def test_a_library_with_the_prisms_pixels_and_resolution_is_read_as_the_prism_sees_it(inputs, model):
    templates, *others = inputs
    seen = sf.JointFit(templates | prism(), *others, dtype=torch.float64)
    cell, key = 10, 0
    entries = np.flatnonzero(templates["cls"] * 10**6 + templates["template"] == seen.keys[key])
    rows = sf.template_rows(templates["rest"][entries], REST_GRID, [GRID[cell]], **prism())[0]
    mu = seen.light_curve_template(cell, key)[:, templates["bin"][entries]].T
    np.testing.assert_allclose(mu / rows, mu[0, 0] / rows[0, 0], rtol=1e-6)
    assert not np.allclose(mu, model.light_curve_template(cell, key)[:, templates["bin"][entries]].T, rtol=1e-3)


def test_unknown_devices_and_64_bit_floats_on_a_macs_gpu_are_refused(inputs, monkeypatch):
    for unknown in ("meta", "gpu", 3.5):
        with pytest.raises(ValueError, match="'cpu', 'cuda' or 'mps', or one with an index such as 'cuda:1'"):
            sf.JointFit(*inputs, device=unknown)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    with pytest.raises(ValueError, match="no 64-bit floats"):
        sf.JointFit(*inputs, device="mps", dtype=torch.float64)


def test_a_device_index_is_taken_when_the_machine_has_that_device(monkeypatch):
    assert sf._device("cpu:0") == torch.device("cpu:0")
    with pytest.raises(ValueError, match="there is no device 'cpu:1'; use device='cpu'"):
        sf._device("cpu:1")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert sf._device("mps:0") == torch.device("mps:0")
    with pytest.raises(ValueError, match="there is no device 'mps:1'; use device='mps'"):
        sf._device("mps:1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert sf._device("cuda:1") == torch.device("cuda:1")
    with pytest.raises(ValueError, match="there is no device 'cuda:2'; PyTorch finds 2 CUDA GPUs, numbered from 0"):
        sf._device("cuda:2")


def test_a_gpu_the_machine_lacks_is_refused_plainly(inputs, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    for device in ("cuda", "cuda:0"):
        with pytest.raises(ValueError, match="device='cuda' needs a CUDA GPU, and PyTorch finds none here"):
            sf.JointFit(*inputs, device=device)
    with pytest.raises(ValueError, match="device='mps' needs a Mac's GPU, and PyTorch finds none here"):
        sf.JointFit(*inputs, device="mps")


def test_the_tables_are_32_bit_and_everything_handed_on_64_bit(model32, transient, result32):
    assert model32._mu.dtype == torch.float32 and model32._cov.dtype == torch.uint8
    for part in (result32.log_ratio, result32.centring, result32.peak_phase, result32.evidence):
        assert part.dtype == np.float64 and part.shape == (2, CLASSES, len(GRID))
    prepared = model32.prepare(*transient, peak_prior=(60003.0, 3.0))
    key = int(result32.template[0, TRUE_CLASS, TRUE_CELL])
    for out in (
        model32.key_scans(prepared, [TRUE_CELL]),
        model32.peak_prior_weights(prepared, [TRUE_CELL]),
        model32.noise_scales(prepared, TRUE_CELL, key, 15),
    ):
        assert out.dtype == np.float64


def test_32_bit_floats_give_the_64_bit_answer(model, transient, result, result32):
    """The best template and peak date may differ only between near ties, which 32-bit sums break differently from
    machine to machine: the 32-bit choice scores within 0.2 nats of the 64-bit best."""
    assert near_top(result32.evidence, result.evidence) < 0.2
    for part in (0, 1):
        assert np.argmax(result32.evidence[part]) == np.argmax(result.evidence[part])
    scans = model.key_scans(model.prepare(*transient), [TRUE_CELL])[:, 0]  # (2, dates, templates), 64-bit
    own = np.flatnonzero(model.key_classes == TRUE_CLASS)
    by_template = np.logaddexp.reduce(scans, axis=1)
    by_date = np.logaddexp.reduce(scans[:, :, own], axis=2)
    for part in (0, 1):
        k32, k64 = (int(r.template[part, TRUE_CLASS, TRUE_CELL]) for r in (result32, result))
        d32, d64 = (
            int(np.argmin(np.abs(sf.TRIAL_PHASES - r.peak_phase[part, TRUE_CLASS, TRUE_CELL])))
            for r in (result32, result)
        )
        assert by_template[part, k32] > by_template[part, k64] - 0.2
        assert by_date[part, d32] > by_date[part, d64] - 0.2
    assert result32.exposure == result.exposure


def test_scaling_the_tables_and_errors_near_1_changes_no_digit_and_keeps_32_bit_floats_finite(
    inputs, transient, monkeypatch
):
    templates, curves, errors, *rest = inputs
    templates = dict(templates, rest=templates["rest"] * np.float32(3e19))  # as the released model's are
    curves = dict(curves, mean=curves["mean"] * 1e-17, psi2=curves["psi2"] * 1e-34)
    mjd, flux, error = transient
    flux, error = flux * 1e-18, error * 1e-18  # errors in other units than the model's profile
    scaled = sf.JointFit(templates, curves, errors, *rest, dtype=torch.float64)
    with_scaling = scaled.fit(mjd, flux, error)
    in32 = sf.JointFit(templates, curves, errors, *rest).fit(mjd, flux, error)
    monkeypatch.setattr(sf, "_unit", lambda values: 1.0)
    unscaled = sf.JointFit(templates, curves, errors, *rest, dtype=torch.float64)
    assert float(scaled._mu.max()) < 1e3 < 1e18 < float(unscaled._mu.max())
    for a, b in zip(with_scaling, unscaled.fit(mjd, flux, error)):
        np.testing.assert_array_equal(a, b)
    assert near_top(in32.evidence, with_scaling.evidence) < 0.2
    with pytest.raises(ValueError, match="not finite"):
        sf.JointFit(templates, curves, errors, *rest).fit(mjd, flux, error)


def test_32_bit_floats_hold_for_a_very_bright_transient_with_many_spectra_on_one_side_of_the_prism(inputs):
    """At S/N 500 to 2000 per bin over 120 spectra the scores reach 1e8, and 32-bit sums keep to about 1e-6 of them:
    tens of nats, but under 0.01 once the fusion divides by 1 + I / I0 (a and I0 as the released model's). The
    templates stop at 11,000 Å in the rest frame, so at low redshift they miss most of the bins, and the spectra fill
    only the red 40."""
    templates, *rest = inputs
    short = np.where(np.exp(REST_GRID) <= 11000.0, templates["rest"], np.nan).astype(np.float32)
    pieces = (dict(templates, rest=short), *rest)
    rng = np.random.default_rng(3)
    z = float(GRID[TRUE_CELL])
    rows = sf.template_rows(spectrum(TRUE_CLASS, TRUE_TEMPLATE)[None].astype(np.float32), REST_GRID, [z])[0, 0]
    phase = np.sort(rng.uniform(-10.0, 90.0, 120))
    clean = rng.uniform(500.0, 2000.0, (120, 1)) * light_curve(TRUE_CLASS, phase)[:, None] * rows[None]
    flux = np.where(np.arange(70) >= 30, clean + rng.standard_normal(clean.shape), np.nan)
    data = (60003.0 + phase * (1 + z), flux, np.ones_like(flux))
    in32 = sf.JointFit(*pieces)
    r32, r64 = in32.fit(*data), sf.JointFit(*pieces, dtype=torch.float64).fit(*data)
    assert np.isfinite(in32.key_scans(in32.prepare(*data), [TRUE_CELL])).all()
    gap = near_top(r32.evidence, r64.evidence)
    assert gap < 1e-5 * max(e[np.isfinite(e)].max() for e in r64.evidence)
    assert gap * 0.35 / (1 + r64.exposure / 1e4) < 0.01
    for part in (0, 1):
        assert np.argmax(r32.evidence[part]) == np.argmax(r64.evidence[part])


def test_the_log_ratio_matches_its_log_ndtr_form_and_does_not_cancel_far_below_zero():
    x = torch.tensor(np.linspace(-60.0, 60.0, 2401), dtype=torch.float64)
    Q = torch.full_like(x, 4.0)
    N = x * torch.sqrt(Q * (1 + 1 / sf.AMPLITUDE_PRIOR**2))
    plain = sf.CONST - sf.NULL_CENTRE + 0.5 * x * x + torch.special.log_ndtr(x)
    assert np.allclose(sf._log_ratio(N, Q).numpy(), plain.numpy(), rtol=0, atol=1e-11)
    far = -1e4  # 0.5 x² + log Φ(x) -> -log(-x) - log √(2π) - 1/x²
    want = -np.log(-far) - 0.5 * np.log(2 * np.pi) - 1 / far**2
    one = torch.tensor([1 / (1 + 1 / sf.AMPLITUDE_PRIOR**2)], dtype=torch.float64)
    got = sf._log_ratio(torch.tensor([far], dtype=torch.float64), one)
    assert float(got[0]) - sf.CONST + sf.NULL_CENTRE == pytest.approx(want, abs=1e-12)
    assert float(sf._log_ratio(torch.tensor([3.0]), torch.tensor([0.0]))[0]) == 0.0


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a Mac's GPU")
def test_a_macs_gpu_gives_the_cpus_answer(inputs, transient, result32):
    on_gpu = sf.JointFit(*inputs, device="mps").fit(*transient)
    assert on_gpu.log_ratio.dtype == np.float64
    assert near_top(on_gpu.evidence, result32.evidence) < 0.2
    assert np.array_equal(on_gpu.template[:, TRUE_CLASS, TRUE_CELL], result32.template[:, TRUE_CLASS, TRUE_CELL])


def test_rows_with_errors_far_above_the_spectrum_level_or_without_a_value_are_not_used(model):
    flux, error = np.ones((2, 70)), np.ones((2, 70))
    error[0, 5], error[0, 6], flux[1, 7], error[1, 8] = 3.5, 2.9, np.nan, 0.0
    prepared = model.prepare([60000.0, 60010.0], flux, error)
    assert prepared.ok[0, 5] == 0 and prepared.ok[0, 6] == 1
    assert prepared.ok[1, 7] == 0 and prepared.ok[1, 8] == 0 and prepared.ok.sum() == 140 - 3
    assert prepared.y[0, 5] == 0 and prepared.w[0, 6] == pytest.approx(2.9)


def test_errors_far_below_the_spectrum_level_are_raised_to_a_third_of_it(model, transient, result):
    mjd, flux, error = transient
    low, third = error.copy(), error.copy()
    low[2, 40], third[2, 40] = 0.01, 1 / 3
    assert model.prepare(mjd, flux, low).w[2, 40] == 1 / 3
    for a, b in zip(model.fit(mjd, flux, low), model.fit(mjd, flux, third)):
        np.testing.assert_array_equal(a, b)
    assert np.array_equal(model.fit(mjd, flux, error).log_ratio, result.log_ratio)  # errors above the floor stay


def test_a_transient_without_usable_rows_or_with_a_date_that_is_not_finite_is_refused(model, transient):
    mjd, flux, error = transient
    with pytest.raises(ValueError, match="no usable wavelength bins"):
        model.fit(mjd, np.full_like(flux, np.nan), error)
    with pytest.raises(ValueError, match="no usable wavelength bins"):
        model.fit(mjd, flux, np.zeros_like(error))
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError, match="finite date"):
            model.fit(np.r_[mjd[:2], bad, mjd[3:]], flux, error)


def test_the_exposure_sums_each_spectrums_squared_s_n_and_counts_negative_as_zero(model):
    flux = np.stack([np.full(70, 2.0), np.full(70, -1.0)])
    prepared = model.prepare([60000.0, 60010.0], flux, np.ones((2, 70)))
    assert model.exposure(prepared) == pytest.approx((2.0 * np.sqrt(70)) ** 2)


def test_the_amplitude_integral_and_its_null_centre_match_direct_integration():
    w = sf.AMPLITUDE_PRIOR

    def direct(x0):
        prior = lambda t: 2 / (np.sqrt(2 * np.pi) * w) * np.exp(-0.5 * (t / w) ** 2)  # noqa: E731
        return np.log(integrate.quad(lambda t: prior(t) * np.exp(t * x0 - 0.5 * t * t), 0, np.inf)[0])

    for N, Q in ((3.0, 1.0), (-2.0, 4.0), (40.0, 25.0)):
        got = sf._log_ratio(torch.tensor([N], dtype=torch.float64), torch.tensor([Q], dtype=torch.float64))
        assert float(got[0]) + sf.NULL_CENTRE == pytest.approx(direct(N / np.sqrt(Q)), abs=1e-9)
    noise = integrate.quad(lambda x: np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi) * direct(x), -12, 12)[0]
    assert sf.NULL_CENTRE == pytest.approx(noise, abs=1e-7)


def test_the_noise_scale_is_integrated_out_exactly_for_a_and_maximised_for_b():
    rng = np.random.default_rng(1)
    mu, y = 1 + rng.random(70), 1.7 * rng.standard_normal(70) + 0.5
    mu = mu * np.r_[np.ones(60), np.zeros(10)]  # 10 bins the template does not cover
    hA, gAA, chi0, npix = (y * mu).sum(), (mu * mu).sum(), (y * y * (mu > 0)).sum(), (mu > 0).sum()
    t = lambda v: torch.tensor(v, dtype=torch.float64).reshape(1, 1, 1)  # noqa: E731
    zero = t(0.0)
    h = torch.stack([t(hA), zero, zero], 1)
    G = torch.stack([t(gAA), zero, zero, zero, zero, zero], 1)
    every = (torch.tensor([(y * y).sum()], dtype=torch.float64), torch.tensor([70.0], dtype=torch.float64))
    n, q, c, a, marginal = sf._noise_scaled(h, G, t(chi0), t(float(npix)), every, 0.0, 0.0)
    prior = -0.5 * (np.log(sf.NOISE_SCALES) / sf.NOISE_SCALE_WIDTH) ** 2
    source, null = [], []
    for s, p in zip(sf.NOISE_SCALES, prior):
        no_source = p - 70 * np.log(s) - 0.5 * (y * y).sum() * (1 / s**2 - 1)
        amp = gAA / s**2
        level = (hA / gAA) ** 2 * amp / npix
        unknown = -0.5 * 10 * np.log1p(level) + 0.5 * level / (1 + level) * (y * y * (mu == 0)).sum() / s**2
        ratio = float(sf._log_ratio(torch.tensor(hA / s**2), torch.tensor(amp)))
        source.append(no_source + ratio + unknown), null.append(no_source)
    want = np.logaddexp.reduce(source) - np.logaddexp.reduce(null)
    assert float(marginal) == pytest.approx(want, abs=1e-12)
    best = int(np.argmax(source))
    assert float(n) == pytest.approx(hA / sf.NOISE_SCALES[best] ** 2, rel=1e-14)
    assert float(q) == pytest.approx(gAA / sf.NOISE_SCALES[best] ** 2, rel=1e-14)
    assert float(a) == pytest.approx(hA / gAA, rel=1e-14)


def test_a_transient_made_from_a_template_is_found_at_its_class_redshift_and_peak_date(model, result, transient):
    evidence = result.evidence[1]
    cls, cell = np.unravel_index(np.argmax(evidence), evidence.shape)
    assert cls == TRUE_CLASS and abs(cell - TRUE_CELL) <= 1
    assert abs(result.peak_phase[1, TRUE_CLASS, TRUE_CELL]) <= 2.0
    assert result.anchor_mjd == transient[0][1]
    assert model.keys[result.template[1, TRUE_CLASS, TRUE_CELL]] == TRUE_CLASS * 10**6 + TRUE_TEMPLATE
    assert result.exposure > 0


def test_a_class_without_templates_scores_zero_and_untrained_cells_minus_infinity(inputs, result):
    trained = inputs[-1]
    assert np.all(result.log_ratio[:, 2][:, trained[2]] == 0) and np.all(result.centring[:, 2] == 0)
    assert np.isneginf(result.evidence[:, ~trained]).all()
    assert np.isfinite(result.evidence[:, trained]).all()


def test_a_class_without_templates_and_untrained_cells_have_no_template_or_peak_phase(inputs, result):
    fitted = inputs[-1].copy()
    fitted[2] = False
    assert np.all(result.template[:, ~fitted] == -1) and np.isnan(result.peak_phase[:, ~fitted]).all()
    assert np.all(result.template[:, fitted] >= 0) and np.isfinite(result.peak_phase[:, fitted]).all()


def test_the_fit_is_deterministic_and_its_null_copies_depend_on_the_dates(model, transient, result):
    again = model.fit(*transient)
    for a, b in zip(result, again):
        np.testing.assert_array_equal(a, b)
    mjd, flux, error = transient
    moved = model.fit(mjd + np.r_[0.0, 0.0, 0.0, 0.0, 1.0], flux, error)
    assert not np.array_equal(moved.centring, result.centring)


def test_key_scans_reduce_to_the_fit_and_a_unit_factor_changes_nothing(model, transient, result):
    prepared = model.prepare(*transient)
    cells = np.array([3, TRUE_CELL, 20])
    scans = model.key_scans(prepared, cells)
    assert scans.shape == (2, 3, len(sf.TRIAL_PHASES), len(model.keys))
    assert np.array_equal(model.key_scans(prepared, cells, factor=np.ones((len(GRID), 70))), scans)
    for k, ks in model._class_keys:
        per_date = torch.logsumexp(torch.from_numpy(scans[..., ks]), -1) - np.log(ks.stop - ks.start)
        score = (torch.logsumexp(per_date, -1) - np.log(len(sf.TRIAL_PHASES))).numpy()
        assert np.allclose(score, result.log_ratio[:, k, cells], rtol=0, atol=1e-12)
    half = model.key_scans(prepared, cells, factor=np.full((len(GRID), 70), 0.5))
    assert np.allclose(half, scans, rtol=1e-12, atol=0)  # a constant factor is absorbed by the brightness
    tilt = np.broadcast_to(1 + 0.3 * np.linspace(-1, 1, 70), (len(GRID), 70))
    assert not np.allclose(model.key_scans(prepared, cells, factor=tilt), scans)


def test_key_scans_read_the_cells_asked_for_in_any_order(model, transient):
    prepared = model.prepare(*transient)
    cells = np.arange(len(GRID))
    scans = model.key_scans(prepared, cells)
    assert np.array_equal(model.key_scans(prepared, cells[::-1]), scans[:, ::-1])
    repeated = np.full(len(GRID), TRUE_CELL)
    assert np.array_equal(model.key_scans(prepared, repeated), scans[:, repeated])
    with pytest.raises(ValueError, match="outside the model's grid"):
        model.key_scans(prepared, [-1])


def test_flux_units_do_not_matter(model, model32, transient, result, result32):
    mjd, flux, error = transient
    for fit, plain in ((model, result), (model32, result32)):
        scaled = fit.fit(mjd, flux * 2.0**60, error * 2.0**60)
        for a, b in zip(plain, scaled):
            np.testing.assert_array_equal(a, b)


def test_a_single_spectrum_is_fitted(model, transient):
    mjd, flux, error = transient
    one = model.fit(mjd[1:2], flux[1:2], error[1:2])
    assert np.isfinite(one.evidence[:, one.log_ratio[0] > -np.inf]).all()


def test_without_a_peak_date_prior_nothing_changes(model, transient, result):
    for a, b in zip(model.fit(*transient, peak_prior=None), result):
        np.testing.assert_array_equal(a, b)


def test_a_very_broad_peak_date_prior_changes_nothing(model, transient, result):
    broad = model.fit(*transient, peak_prior=(60003.0, 1e7))
    finite = np.isfinite(result.evidence)
    assert np.max(np.abs(broad.evidence[finite] - result.evidence[finite])) < 1e-6
    np.testing.assert_array_equal(broad.centring, result.centring)
    assert broad.peak_phase[1, TRUE_CLASS, TRUE_CELL] == result.peak_phase[1, TRUE_CLASS, TRUE_CELL]


def class_lead(evidence):
    per_class = np.logaddexp.reduce(np.where(np.isfinite(evidence), evidence, -np.inf), -1)
    return per_class[TRUE_CLASS] - np.delete(per_class, TRUE_CLASS).max()


def test_a_tight_peak_date_prior_at_the_true_date_gives_that_date_and_keeps_the_answer(model, transient, result):
    tight = model.fit(*transient, peak_prior=(60003.0, 1.0))
    z1 = 1 + float(GRID[TRUE_CELL])
    peak = tight.anchor_mjd - tight.peak_phase[1, TRUE_CLASS, TRUE_CELL] * z1
    assert abs(peak - 60003.0) <= z1  # within half a trial step
    cls, cell = np.unravel_index(np.argmax(tight.evidence[1]), tight.evidence[1].shape)
    assert cls == TRUE_CLASS and abs(cell - TRUE_CELL) <= 1
    for part in (0, 1):  # the prior moves any class by at most log(dates tried), so the lead of 298 nats holds
        assert class_lead(tight.evidence[part]) > class_lead(result.evidence[part]) - 1.0


def test_a_peak_date_prior_far_off_lowers_the_evidence_without_failing(inputs, model, transient, result):
    trained = inputs[-1]
    z1 = 1 + float(GRID[TRUE_CELL])
    for date in (60003.0 + 30 * z1, 90000.0):
        off = model.fit(*transient, peak_prior=(date, 3.0))
        assert np.isfinite(off.evidence[:, trained]).all()
        assert off.log_ratio[1, TRUE_CLASS, TRUE_CELL] < result.log_ratio[1, TRUE_CLASS, TRUE_CELL]
        np.testing.assert_array_equal(off.centring, result.centring)


def test_the_peak_date_prior_weighs_the_dates_tried_at_each_redshift_and_key_scans_carry_it(model, transient):
    plain, prior = model.prepare(*transient), model.prepare(*transient, peak_prior=(60003.0, 2.0))
    cells = [5, TRUE_CELL]
    weights = model.peak_prior_weights(prior, cells)
    assert np.all(model.peak_prior_weights(plain, cells) == 0)
    assert np.allclose(np.exp(weights).mean(1), 1.0, rtol=0, atol=1e-12)  # normalised over the dates tried
    assert np.argmax(weights[1]) == np.argmin(np.abs(sf.TRIAL_PHASES))  # the prior's date at the true redshift
    beyond = model.peak_prior_weights(model.prepare(*transient, peak_prior=(1e6, 2.0)), cells)
    assert np.isfinite(beyond).all() and np.all(np.argmax(beyond, 1) == 0)  # far beyond: the nearest date tried
    with_prior = model.key_scans(prior, cells)
    assert np.allclose(with_prior, model.key_scans(plain, cells) + weights[None, :, :, None], rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    "bad",
    [(np.nan, 3.0), (60000.0, 0.0), (60000.0, -1.0), (60000.0, np.inf), "soon", (1, 2, 3, 4)]
    + [(60000.0, 3.0, wrong) for wrong in (-0.1, 1.0, np.nan)],
)
def test_a_peak_date_prior_that_is_not_a_date_and_an_error_above_zero_is_refused(model, transient, bad):
    with pytest.raises(ValueError, match="peak-date prior|peak date is wrong|peak_mjd_error .--peak-date's DAYS."):
        model.prepare(*transient, peak_prior=bad)


def test_a_peak_date_needs_its_error_and_takes_the_default_chance_it_is_wrong(model, transient):
    for alone in (60003.0, (60003.0,), (60003.0, None), (60003.0, None, 0.1)):
        with pytest.raises(ValueError, match="needs its error. Give the peak date's error"):
            model.prepare(*transient, peak_prior=alone)
    given = model.prepare(*transient, peak_prior=(60003.0, 3.0))
    assert given.peak_prior[0] == 60003.0 - transient[0][given.anchor] and given.peak_prior[1] == 3.0
    assert given.peak_prior[2] == sf.PEAK_PRIOR_WRONG == 0.05


def test_a_peak_date_prior_that_cannot_be_wrong_is_the_normalised_gaussian_and_a_chance_sets_a_floor(model, transient):
    cells = [5, TRUE_CELL]
    sure = model.prepare(*transient, peak_prior=(60003.0, 2.0, 0.0))
    z1 = torch.tensor(1 + GRID[cells].astype(float), dtype=torch.float64)[:, None]
    u = torch.tensor(sf.TRIAL_PHASES)[None]
    a, b = ((-(u + side) * z1 - sure.peak_prior[0]) / 2.0 for side in (1.0, -1.0))
    mass = sf._log_mass(a, b)
    gaussian = (mass - torch.logsumexp(mass, 1, keepdim=True) + np.log(len(sf.TRIAL_PHASES))).numpy()
    assert np.array_equal(model.peak_prior_weights(sure, cells), gaussian)
    mixed = model.peak_prior_weights(model.prepare(*transient, peak_prior=(60003.0, 2.0)), cells)
    assert np.allclose(np.exp(mixed), 0.95 * np.exp(gaussian) + 0.05, rtol=1e-12, atol=0)
    assert mixed.min() >= np.log(0.05) - 1e-12


def test_noise_scales_read_the_scatter_over_the_errors_at_a_template_and_date(model):
    z = float(GRID[TRUE_CELL])
    rows = sf.template_rows(spectrum(TRUE_CLASS, TRUE_TEMPLATE)[None].astype(np.float32), REST_GRID, [z])[0, 0]
    phases = np.array([-8.0, 0.0, 9.0, 21.0, 40.0, 130.0])  # the last beyond the template's phases
    mjd = 60003.0 + phases * (1 + z)
    clean = 3.0 * light_curve(TRUE_CLASS, phases)[:, None] * rows[None]
    noise = np.random.default_rng(2).standard_normal(clean.shape)
    key = int(np.flatnonzero(model.keys == TRUE_CLASS * 10**6 + TRUE_TEMPLATE)[0])
    date = int(np.argmin(np.abs(sf.TRIAL_PHASES)))
    for true, told in ((1.0, 1.0), (2.0, 1.0)):
        prepared = model.prepare(mjd, clean + true * noise, np.full_like(clean, told))
        scales = model.noise_scales(prepared, TRUE_CELL, key, date)
        assert np.isnan(scales[-1]) and np.nanmedian(scales) == pytest.approx(true, rel=0.15)


@pytest.mark.parametrize("bad", [("61950", 3.0), (True, 3.0), (60003.0, "3"), (60003.0, 3.0, False)])
def test_a_peak_date_prior_must_be_numbers(model, transient, bad):
    with pytest.raises(ValueError, match="peak-date prior"):
        model.prepare(*transient, peak_prior=bad)


@pytest.fixture(scope="module")
def short(inputs):
    """The library with class 1's templates only from -10 to +20 days, the spectra at their other phases left out."""
    templates, *rest = inputs
    keep = (templates["cls"] != 1) | ((templates["bin"] >= 1) & (templates["bin"] <= 4))
    cut = {key: value[keep] if key in ("cls", "template", "bin", "rest") else value for key, value in templates.items()}
    return (cut, *rest)


def test_with_no_class_without_an_edge_or_only_classes_covering_every_phase_nothing_changes(
    inputs, short, model, transient, result
):
    assert model.no_edge == () and model._use_mask is None and model._uses.all()
    covering = sf.JointFit(*inputs, dtype=torch.float64, no_edge=[0, 1, 2])  # all phases, or no templates
    assert covering._use_mask is None
    for a, b in zip(covering.fit(*transient), result):
        np.testing.assert_array_equal(a, b)
    plain, listed = (sf.JointFit(*short, dtype=torch.float64, no_edge=no_edge) for no_edge in ((), [0, 2]))
    assert plain._use_mask is None and listed._use_mask is None
    for a, b in zip(plain.fit(*transient), listed.fit(*transient)):
        np.testing.assert_array_equal(a, b)


def test_a_class_without_an_edge_counts_a_spectrum_only_at_its_templates_own_phases(short, transient):
    """One spectrum, so each trial date puts it at that rest phase: class 1's templates cover -10 to +20 days."""
    plain, listed = (sf.JointFit(*short, dtype=torch.float64, no_edge=no_edge) for no_edge in ((), [1]))
    assert not listed._uses[:, listed.key_classes == 1][[0, 5, 6, 7]].any() and listed._uses[[1, 2, 3, 4]].all()
    mjd, flux, error = (part[1:2] for part in transient)
    prepared = plain.prepare(mjd, flux, error)
    cells = np.array([5, TRUE_CELL, 20])
    edge, own = plain.key_scans(prepared, cells), listed.key_scans(prepared, cells)
    ones = listed.key_classes == 1
    np.testing.assert_array_equal(own[0], edge[0])  # A reads only the templates' own phases either way
    np.testing.assert_array_equal(own[1][..., ~ones], edge[1][..., ~ones])  # the other class keeps its edges
    inside = (sf.TRIAL_PHASES >= -10) & (sf.TRIAL_PHASES <= 20)
    beyond = ((sf.TRIAL_PHASES >= -24) & (sf.TRIAL_PHASES <= -20)) | (sf.TRIAL_PHASES >= 40)
    np.testing.assert_array_equal(own[1][:, inside][..., ones], edge[1][:, inside][..., ones])
    assert (own[1][:, beyond][..., ones] == 0).all()  # beyond its phases the spectrum counts for nothing
    assert (edge[1][:, beyond][..., ones] != 0).all()  # where the edge spectrum stands in for it
    key = int(np.flatnonzero(ones)[0])
    template, extended = listed.light_curve_template(TRUE_CELL, key), plain.light_curve_template(TRUE_CELL, key)
    assert not template[:, [0, 5, 6, 7]].any() and np.array_equal(template[:, 1:5], extended[:, 1:5])
    assert np.array_equal(extended[:, 5], extended[:, 4]) and np.array_equal(extended[:, 0], extended[:, 1])
