"""The template similarity, on a small encoder with random weights and smooth random templates."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from strider import comparison  # noqa: E402
from strider.comparison import TemplateComparison  # noqa: E402
from strider.preprocess import ROW_EDGES  # noqa: E402

GRID = np.linspace(0.2, 2.0, 8)
WAVE = np.sqrt(ROW_EDGES[1:] * ROW_EDGES[:-1])
TRAINED = np.ones((3, len(GRID)), bool)
TRAINED[2, :3] = TRAINED[1, -1] = False
REST = np.exp(np.log(comparison.REST_START) + comparison.REST_STEP * np.arange(1165))  # Å


def toy_templates(seed=0):
    """Two templates in two phase bins for each of the toy classes 0, 1 and 2; the last measured only above 5976 Å."""
    rng = np.random.default_rng(seed)
    cls, template, phase = np.repeat(np.arange(3), 4), np.tile([0, 0, 1, 1], 3), np.tile([0, 1], 6)
    lines = rng.uniform(3000.0, 15000.0, (12, 6))
    rest = 1.0 + 0.3 * np.sin(REST / rng.uniform(400.0, 900.0, (12, 1)) + rng.uniform(0, 6, (12, 1)))
    rest += (rng.uniform(-1, 2, (12, 6, 1)) * np.exp(-0.5 * ((REST - lines[..., None]) / 80.0) ** 2)).sum(1)
    rest[-1, :600] = np.nan
    edges = [-10.0, 0.0, 20.0]
    return dict(rest=rest.astype(np.float32), cls=cls, template=template, bin=phase, edges=edges, wave=WAVE)


def toy_state(seed=0):
    torch.manual_seed(seed)
    module = torch.nn.Module()
    module.encoder = comparison._Encoder(pixels=70, hidden=16, gate=8, tokens=10, size=7, local=8, width=4)
    module.log_scale = torch.nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))
    with torch.no_grad():
        module.encoder.position.normal_(0.0, 0.3)
    return {key: value.clone() for key, value in module.state_dict().items()}


def toy_comparison(seed=0):
    return TemplateComparison(toy_state(seed), toy_templates(seed), GRID, TRAINED)


def toy_rows(spectra=5, seed=1):
    rng = np.random.default_rng(seed)
    flux = 1.0 + np.sin(WAVE / rng.uniform(300.0, 600.0, (spectra, 1))) + rng.normal(size=(spectra, 70))
    error = np.ones((spectra, 70))
    error[0, 60:] = np.nan  # bins without a value
    return np.where(np.isfinite(error), flux, np.nan), error


@pytest.fixture(scope="module")
def toy():
    return toy_comparison()


def test_the_visit_support_is_finite_and_a_cell_no_template_reaches_takes_the_spectrums_mean(toy):
    support, snr = toy.support(*toy_rows())
    assert support.shape == (5, 3, len(GRID)) and snr.shape == (5, 2)
    assert torch.isfinite(support).all()
    reached = toy.valid[0].to(torch.float32) @ torch.tensor(np.eye(3)[toy_templates()["cls"]], dtype=torch.float32)
    unreached = (reached == 0).T  # (classes, z)
    assert unreached[2, :3].all() and unreached.sum() == 4
    mean = support[:, ~unreached].mean(1)
    torch.testing.assert_close(support[:, unreached], mean[:, None].expand(-1, int(unreached.sum())))


def test_the_support_does_not_depend_on_how_many_spectra_are_scored_together(toy):
    flux, error = toy_rows(spectra=60)
    together, snr = toy.support(flux, error)
    alone = torch.cat([toy.support(flux[i : i + 1], error[i : i + 1])[0] for i in range(60)])
    torch.testing.assert_close(alone, together, rtol=1e-6, atol=1e-6)


def test_building_the_template_vectors_a_cell_at_a_time_gives_the_same_vectors(toy, monkeypatch):
    monkeypatch.setattr(comparison, "CELLS", 1)
    one = toy_comparison()
    for name in ("vectors", "weights", "norms"):
        torch.testing.assert_close(getattr(one, name), getattr(toy, name), rtol=1e-6, atol=1e-7)
    assert torch.equal(one.valid, toy.valid)


def test_a_template_is_left_out_where_fewer_than_40_percent_of_its_rows_are_measured(toy):
    templates = toy_templates()
    rest = templates["rest"]
    points = comparison._row_points(WAVE)
    measured = np.array([np.isfinite(comparison._template_rows(rest, points, z)).mean(-1) for z in GRID])
    expected = (measured >= comparison.COVERAGE) & TRAINED[templates["cls"]].T
    np.testing.assert_array_equal(toy.valid[0].cpu().numpy(), expected)
    assert expected[3, -1] and not expected[-1, -1]  # the red template drops out at high redshift


def test_a_template_row_is_its_mean_over_the_rows_points():
    rest = (0.5 + 0.1 * np.log(REST))[None].astype(np.float32)  # linear in ln λ
    rows = comparison._template_rows(rest, comparison._row_points(WAVE), 1.0)
    lw = np.log(WAVE)
    middle = 0.5 * (lw[1:] + lw[:-1])
    edges = np.r_[2 * lw[0] - middle[0], middle, 2 * lw[-1] - middle[-1]]
    np.testing.assert_allclose(rows[0], 0.5 + 0.1 * (0.5 * (edges[1:] + edges[:-1]) - np.log(2.0)), rtol=1e-6)


def test_a_spectrum_of_any_flux_unit_has_the_same_support(toy):
    flux, error = toy_rows()
    reference = toy.support(flux, error)[0]
    torch.testing.assert_close(toy.support(flux * 2.0**40, error * 2.0**40)[0], reference, rtol=0, atol=0)


def test_templates_for_other_rows_or_classes_are_refused():
    with pytest.raises(ValueError, match="classes and wavelength bins"):
        TemplateComparison(toy_state(), toy_templates() | {"wave": WAVE[:60]}, GRID, TRAINED)
    with pytest.raises(ValueError, match="classes and wavelength bins"):
        TemplateComparison(toy_state(), toy_templates() | {"cls": np.repeat(np.arange(1, 4), 4)}, GRID, TRAINED)
    with pytest.raises(ValueError, match="redshift grid"):
        TemplateComparison(toy_state(), toy_templates(), GRID[:-1], TRAINED)


def test_weights_the_support_does_not_use_are_ignored(toy):
    state = toy_state() | {"encoder.vector.weight": torch.zeros(8, 16), "encoder.vector.bias": torch.zeros(8)}
    other = TemplateComparison(state, toy_templates(), GRID, TRAINED)
    assert torch.equal(other.support(*toy_rows())[0], toy.support(*toy_rows())[0])
