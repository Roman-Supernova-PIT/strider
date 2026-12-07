"""The figure of a result, and of a result with how it built up as the spectra arrived, drawn with the synthetic
package."""

import hashlib
import logging
import json
import textwrap
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("matplotlib")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import same_color  # noqa: E402

import strider  # noqa: E402
from strider import plot  # noqa: E402
from strider.model import _steps  # noqa: E402
from strider.tests.synthetic_package import ARCHIVE, CLASSES  # noqa: E402

TRUE_REDSHIFT, TRUE_PEAK = 0.868, 61942.2


@pytest.fixture(scope="module")
def model():
    return strider.load_model(ARCHIVE)


@pytest.fixture(scope="module")
def result(model):
    return model.classify(strider.load_example())


@pytest.fixture(scope="module")
def steps(model):
    return model.classify_first(strider.load_example(), steps="all")


@pytest.fixture(autouse=True)
def closed():
    yield
    plt.close("all")


def with_source(changed, result):
    """A changed copy of a result that can still draw its figure."""
    changed._source = result._source
    return changed


def panel(figure, tag):
    return next(ax for ax in figure.axes if ax.get_title(loc="left").startswith(plot._small_caps(tag)))


def texts(figure):
    return [text.get_text() for text in figure.texts]


def test_the_header_gives_the_result(result, tmp_path):
    figure = result.plot(tmp_path / "result.png", name="sn_ia")
    found = texts(figure)
    assert found[:2] == ["test", "sn_ia"] and result.model == "strider-synthetic-test-2.0"  # the name it loads by
    labels = ("Class", "Group", "Redshift", "Peak date", "Confidence", "Data")
    assert found[2:20:3] == [plot._small_caps(label) for label in labels]
    assert found[3:20:3] == [
        f"IIP {round(100 * result.top_probability)}%",
        f"SN II {round(100 * result.group_probability)}%",
        result._redshift()[0],
        result._peak()[0],
        result.class_confidence.capitalize(),
        "11 spectra",
    ]
    assert found[4] == "Next: SN Ia 10%" and found[7] == "Next: SN Ia 10%"  # the next class, and the next group
    assert found[10] == result._redshift()[1] and found[13] == result._peak()[1] and found[13].endswith(" days)")
    assert found[16] == "Runner-up: SN Ia"  # the closest match is the top class, IIP
    assert found[19] == f"over {result.days_observed:.0f} days\nS/N {result.snr_per_100A:.1f}"
    notes = result._notes()
    assert found[20:-1] == (["Notes: " + "; ".join(notes)] if notes else [])
    assert found[-1] == "\n".join(textwrap.wrap(plot._key(result), 125))  # the key under the panels
    assert plot._key(result) == (
        "Probabilities allow for how common each class is. Confidence: how clearly the spectra separate the closest "
        "match from the runner-up, before allowing for how common each class is."
    )
    assert "68%" not in " ".join(found)
    assert (tmp_path / "result.png").stat().st_size > 10_000


def test_each_tile_holds_two_lines_and_the_group_tile_gives_the_next_group(model, result):
    def details(found):
        tiles = plot._tiles(found)
        assert all(len(plot._wrapped(detail, label)) <= plot.DETAIL_LINES for label, *_, detail in tiles)
        return {label: detail for label, *_, detail in tiles}

    faint = model.classify(strider.load_example(batch=True)["a_masked_block"])  # SN Ia 37%, closest match IIP
    assert (faint.top_class, faint.closest_match[0], faint.runner_up_class) == ("Ia", "IIP", "Ia")
    assert (faint.group, faint.closest_match_group) == ("SN Ia", "SN II")
    found = details(faint)
    assert (found["Class"], found["Confidence"]) == ("Next: IIP 24%", "Closest match: IIP")  # SN Ia is the top
    assert found["Group"] == f"Next: SN II {round(100 * faint.group_probabilities['SN II'])}%"
    assert found["Data"] == "over 3 days\nS/N: none"  # its spectra cover too little of 1.0-1.6 µm
    warned = replace(faint, warnings=["SN Ia classified reliably only from S/N 1 per 100 Å in simulations"])
    assert plot._warning_lines(warned)[0].startswith("Warnings: SN Ia classified reliably only from S/N 1 per 100 Å")
    apart = replace(result, closest_match=("IIL", 0.7), runner_up_class="IIn")  # neither the top class, IIP
    assert details(apart)["Confidence"] == "Closest match: IIL\nRunner-up: IIn"
    for probabilities, group, following in (
        ({"Iax": 0.6, "91bg": 0.3, "Ia": 0.1}, "Pec. Ia 90%", "Next: SN Ia 10%"),
        ({"Ib": 0.98, "Ic": 0.02}, "Stripped >99%", "Others <1%"),
        ({"Ia": 0.6, "Ib": 0.4}, "SN Ia 60%", "Next: Stripped 40%"),  # a long name shortened, as the value's
    ):
        changed = replace(result, class_probabilities=probabilities)
        assert plot._tiles(changed)[1][1] == group and details(changed)["Group"] == following
    alone = replace(result, runner_up_class=None, group_confidence="not assessed", class_confidence="not assessed")
    assert details(alone)["Confidence"] == "Only class allowed" and details(alone)["Group"] == "Next: SN Ia 10%"
    assert details(replace(result, class_probabilities={"Ia": 0.995, "IIP": 0.005}))["Class"] == "Others <1%"
    figure = faint.plot()
    assert "Closest match: IIP" in texts(figure) and overlaps(figure) == []


def test_the_data_tile_says_how_many_were_observed_when_not_all_were_used(result):
    chosen = replace(result, selection={"start": None, "end": None, "spectra_given": 16})
    assert plot._tiles(chosen)[-1][1:] == ("11 of 16", plot.INK, plot._tiles(result)[-1][3])


def test_the_confidence_tile_says_why_it_is_not_assessed(result):
    few = replace(result, class_confidence="not assessed", flags=result.flags | {"few_classes_trained": True})
    assert plot._tiles(few)[4][1::2] == ("Not assessed", "Few classes trained at this redshift")
    assert plot._wrapped(plot._tiles(few)[4][3], "Confidence") == ["Few classes trained", "at this redshift"]


def test_the_key_says_what_the_probabilities_allow_for(model):
    prior = dict.fromkeys(model.classes, 1.0)
    given = model.classify(strider.load_example(), class_prior=prior)
    assert plot._key(given) == (
        "Probabilities allow for the class probabilities given. Confidence: how clearly the spectra separate the "
        "closest match from the runner-up, before allowing for how common each class is."
    )
    assert plot._key(model.classify(strider.load_example())).startswith("Probabilities allow for how common each class")


def test_the_figure_has_five_panels_and_a_sixth_with_the_first_spectra(result, steps):
    titles = [ax.get_title(loc="left") for ax in result.plot().axes if ax.get_title(loc="left")]
    tags = ["Spectra and best fit", "Match and runner-up", "Light curve", "Class and redshift", "Class probabilities"]
    tagged = [f"({letter}) {tag}" for letter, tag in zip("abcde", tags)]
    assert titles == [plot._small_caps(tag) for tag in [*tagged, "Redshift probability"]]
    titles = [ax.get_title(loc="left") for ax in plot.figure(result, steps=steps).axes if ax.get_title(loc="left")]
    assert titles[-1] == plot._small_caps("(f) Spectrum by spectrum")


def test_with_four_spectra_or_more_the_spectra_run_down_two_rows_and_one_spectrum_has_no_build_up(model, result, steps):
    assert panel(plot.figure(result, steps=steps), "(a)").get_subplotspec().rowspan == range(0, 2)
    three = model.classify(by_date(strider.load_example(), 3))
    built = plot.figure(three, "three", model.classify_first(by_date(strider.load_example(), 3)))
    assert panel(built, "(a)").get_subplotspec().rowspan == range(0, 1) and panel(built, "(f)") is not None
    one = model.classify(by_date(strider.load_example(), 1))
    drawn = plot.figure(one, "one", {1: one})
    assert not any(ax.get_title(loc="left").startswith(plot._small_caps("(f)")) for ax in drawn.axes)
    assert drawn.get_figheight() < built.get_figheight()


def test_the_match_and_runner_up_are_drawn_on_the_spectrum_where_they_differ_most(result):
    ax = panel(result.plot(), "(b)")
    legend = ax.get_legend()
    assert legend.get_title().get_text().startswith("Spectrum ") and legend.get_title().get_text().endswith(" of 11")
    labels = [text.get_text() for text in legend.get_texts()]
    assert [label.split(",")[0] for label in labels] == ["IIP", "SN Ia"]
    model_lines = [line for line in ax.get_lines() if line.get_color() in (plot._colour("IIP"), plot._colour("Ia"))]
    assert len(model_lines) == 2
    one = replace(result, runner_up_class=None)  # only one class allowed: the match alone
    one._source = result._source
    assert [text.get_text().split(",")[0] for text in panel(one.plot(), "(b)").get_legend().get_texts()] == ["IIP"]


def test_the_match_and_runner_up_compare_shapes_and_a_class_without_a_prediction_is_named(model, result, monkeypatch):
    def drawn(found):
        ax = panel(found.plot(), "(b)")
        lines = {line.get_color(): line.get_ydata() for line in ax.get_lines()[1:]}  # after the data's
        return ax.get_legend(), lines

    legend, lines = drawn(result)
    title = legend.get_title().get_text()
    hypothesis = plot._hypothesis

    def faint(found, label=None, cell=None):  # the match's model 1e-20 as bright, as a light curve far from its peak
        h = hypothesis(found, label, cell)
        return h if h is None or label != "IIP" else h | {"model": h["model"] * 1e-20}

    monkeypatch.setattr(plot, "_hypothesis", faint)
    scaled_legend, scaled = drawn(result)  # each model scaled to the spectrum: the same panel
    assert scaled_legend.get_title().get_text() == title and scaled.keys() == lines.keys()
    assert all(np.allclose(scaled[colour], lines[colour], equal_nan=True) for colour in lines)

    def unpredicted(found, label=None, cell=None):  # the runner-up's best date outside its light curve
        h = hypothesis(found, label, cell)
        return h if h is None or label != "Ia" else h | {"model": np.full_like(h["model"], np.nan)}

    monkeypatch.setattr(plot, "_hypothesis", unpredicted)
    legend, lines = drawn(result)
    assert [text.get_text() for text in legend.get_texts()][1] == "SN Ia: no prediction at its best date"
    assert list(lines) == [plot._colour("IIP")]  # the match alone, on the spectrum it predicts brightest
    monkeypatch.undo()
    legend, lines = drawn(model.classify(strider.load_example(), classes=["IIP", "TDE"]))
    assert [text.get_text() for text in legend.get_texts()][1] == "TDE: no template" and len(lines) == 1


def test_a_negligible_model_is_drawn_on_the_data_s_scale(result):
    data = np.array([0.5, 2.0, -1.0])
    assert plot._scale(np.array([1.0, 4.0, np.nan]), data) == 4.0
    assert plot._scale(np.array([1e-20, 9.5e-20, 0.0]), data) == 2.0  # negligible: the data's
    assert plot._scale(np.full(3, np.nan), data) == 2.0 and plot._scale(np.zeros(3), np.zeros(3)) == 1.0
    h = plot._hypothesis(result)
    _, ax = plt.subplots()
    plot._spectra(ax, result, h | {"model": h["model"] * 1e-20})
    spectra = [line.get_ydata() for line in ax.get_lines() if same_color(line.get_color(), plot._tone(0.5))]
    tops = [values.max() - 1.25 * (len(spectra) - 1 - row) for row, values in enumerate(spectra)]
    assert len(spectra) == plot.SHOWN and max(tops) <= 1.0 + 1e-9  # at most the data's own peak, never clipped


def test_a_model_with_one_class_has_no_next_class(result):
    alone = replace(result, class_probabilities={"Ia": 1.0}, closest_match=("Ia", 0.5), runner_up_class=None)
    assert plot._tiles(alone)[0][1:] == ("SN Ia >99%", plot.TIER["green"], "Others <1%")


def overlaps(figure, gap=plot.GAP):
    """The layout check: any two texts or legends closer than ``gap`` points; any text or legend within gap / 2 of a
    panel it is not placed in; any text or legend placed in a panel within gap / 2 of its lines, bars or fills (colour
    meshes excepted) or across its edge; any header text within gap / 2 of the header's rules. One line each."""
    from matplotlib.legend import Legend
    from matplotlib.transforms import Bbox

    figure.canvas.draw()
    renderer, pad = figure.canvas.get_renderer(), gap / 2 * figure.dpi / 72
    axes = [a for ax in figure.axes for a in (ax, *ax.child_axes) if a.get_visible()]
    found = []

    def add(artist, ax, what):
        text = artist.get_text().split("\n")[0][:40] if hasattr(artist, "get_text") else ""
        if not artist.get_visible() or (hasattr(artist, "get_text") and not text.strip()):
            return
        legend = isinstance(artist, Legend)
        box = artist._legend_box.get_window_extent(renderer) if legend else artist.get_window_extent(renderer)
        if getattr(artist, "get_bbox_patch", lambda: None)() is not None:
            box = Bbox.union([box, artist.get_bbox_patch().get_window_extent(renderer)])
        placed = ax is not None and what in ("text", "legend") and box.overlaps(ax.bbox)
        found.append((f"{name(ax) if ax else 'header'}: {what} '{text}'", box.padded(pad), ax, placed))

    for text in figure.texts:
        add(text, None, "text")
    for ax in axes:
        for title in (ax.title, ax._left_title, ax._right_title):
            add(title, ax, "title")
        for text in ax.texts:
            add(text, ax, "text")
        for axis in (ax.xaxis, ax.yaxis):
            if ax.axison and axis.get_visible():
                add(axis.label, ax, "axis label")
                add(axis.get_offset_text(), ax, "axis label")
                for tick in axis._update_ticks():
                    for label in (tick.label1, tick.label2):
                        add(label, ax, "tick label")
        if ax.get_legend():
            add(ax.get_legend(), ax, "legend")
    out = [f"{a} / {c}" for i, (a, b, *_) in enumerate(found) for c, d, *_ in found[i + 1 :] if b.overlaps(d)]
    areas = [a for a in axes if a.bbox.width > 1 and a.bbox.height > 1]
    for what, box, ax, placed in found:
        out += [
            f"{what} crosses '{name(a)}'"
            for a in areas
            if box.overlaps(a.bbox) and not (placed and a.bbox.bounds == ax.bbox.bounds)
        ]
        edge = ax.bbox if ax is not None else None
        if placed and not (edge.x0 <= box.x0 and box.x1 <= edge.x1 and edge.y0 <= box.y0 and box.y1 <= edge.y1):
            out.append(f"{what} crosses the edge of its panel")
        drawn = [*ax.lines, *ax.collections, *ax.patches] if placed else figure.artists if ax is None else []
        hit = hits(box, drawn, figure.dpi)
        if hit is not None:
            out.append(f"{what} touches {type(hit).__name__} {hit.get_label() or ''}".rstrip())
    return out


def name(ax):
    for text in (ax._left_title, ax.title, ax._right_title, ax.yaxis.label, ax.xaxis.label):
        if text.get_text():
            return text.get_text().split("\n")[0][:30]
    return "a colour bar" if ax.get_label() == "<colorbar>" else "a panel"


def hits(box, artists, dpi):
    """The first of ``artists`` whose drawn lines or markers enter ``box`` (display units), colour meshes excepted."""
    from matplotlib.collections import QuadMesh
    from matplotlib.path import Path

    for artist in artists:
        if not artist.get_visible() or isinstance(artist, QuadMesh):
            continue
        if hasattr(artist, "get_xydata"):
            xy = artist.get_transform().transform(artist.get_xydata())
            if artist.get_marker() not in ("None", "", " ", None):
                r = artist.get_markersize() * dpi / 144
                near = (xy[:, 0] > box.x0 - r) & (xy[:, 0] < box.x1 + r)
                if (near & (xy[:, 1] > box.y0 - r) & (xy[:, 1] < box.y1 + r)).any():
                    return artist
            if artist.get_linestyle() not in ("None", "", " "):
                for run in np.split(xy, np.flatnonzero(~np.isfinite(xy).all(1))):
                    run = run[np.isfinite(run).all(1)]
                    if len(run) > 1 and Path(run).intersects_bbox(box, filled=False):
                        return artist
        else:
            paths = artist.get_paths() if hasattr(artist, "get_paths") else [artist.get_path()]
            if any(artist.get_transform().transform_path(p).intersects_bbox(box, filled=False) for p in paths):
                return artist
    return None


def by_date(transient, k):
    """The transient's first ``k`` spectra by MJD."""
    return replace(transient, spectra=sorted(transient.spectra, key=lambda spectrum: spectrum.mjd)[:k])


def test_no_text_overlaps_another_or_the_data(model, result, steps):
    warned = [f"a long warning about something odd, number {n}" for n in range(6)]
    many = with_source(replace(result, warnings=warned), result)
    one = model.classify(by_date(strider.load_example(), 1))
    untemplated = model.classify(strider.load_example(), classes=["TDE", "SLSN"])
    drawn = {
        "result": result.plot(name="sn_ia"),
        "first spectra": plot.figure(result, "sn_ia", steps, TRUE_REDSHIFT, TRUE_PEAK),
        "many warnings": many.plot(name="a transient with a rather long name, as some surveys give them"),
        "one spectrum": plot.figure(one, "one", {1: one}),
        "no template": untemplated.plot(),
    }
    assert {key: overlaps(figure) for key, figure in drawn.items()} == dict.fromkeys(drawn, [])


def test_without_the_joint_fit_the_spectra_and_a_note_are_drawn(model, monkeypatch):
    def broken(*args):
        raise ValueError("no usable wavelength bins")

    monkeypatch.setattr(model.joint_fit, "fit", broken)
    with pytest.warns(UserWarning, match="the joint spectral fit could not be used"):
        result = model.classify(strider.load_example())
    figure = result.plot()
    assert "No light curve:\nthe joint fit failed" in [text.get_text() for text in panel(figure, "(c)").texts]
    assert "No fit to compare:\nthe joint fit failed" in [text.get_text() for text in panel(figure, "(b)").texts]
    assert texts(figure)[12] == "Not measured"  # the peak date
    assert overlaps(figure) == []


def test_the_spectra_are_drawn_against_the_template_at_their_phases(result):
    ax = panel(result.plot(), "(a)")  # a tall panel, with room for all 11
    templates = [line for line in ax.get_lines() if same_color(line.get_color(), plot._colour(result.top_class))]
    assert len(templates) == 11
    labels = [text.get_text() for text in ax.texts]
    assert labels[-1] == f"{plot._name(result.top_class)} at z = {plot._hypothesis(result)['z']:.2f}"
    assert labels[:-1] == [f"{round(phase):+d} d".replace("-", "−") for phase in result.phase]
    _, ax = plt.subplots()  # a panel of one row shows the eight the template predicts brightest
    plot._spectra(ax, result, plot._hypothesis(result))
    labels = [text.get_text() for text in ax.texts]
    assert labels[-1].endswith(f"{plot.SHOWN} of 11 spectra shown") and len(labels) == plot.SHOWN + 1
    _, ax = plt.subplots()
    plot._spectra(ax, replace(result, phase=[-0.3] * 11), plot._hypothesis(result))
    assert {text.get_text() for text in ax.texts[:-1]} == {"+0 d"}  # rounded first, never −0


def test_a_broad_posterior_s_template_is_drawn_where_the_derived_outputs_are_read(model):
    masked = model.classify(strider.load_example(batch=True)["a_masked_block"])
    top = CLASSES.index(masked.top_class)
    assert masked.derived_redshift != masked.redshift_grid[np.nanargmax(masked.class_redshift_posterior[top])]
    assert plot._hypothesis(masked)["z"] == masked.derived_redshift


def test_the_light_curve_is_named_clear_of_the_peak_date_s_range_and_no_spectrum_is_ringed(model, result):
    def label(found):
        ax = panel(found.plot(), "(c)")
        rings = [line for line in ax.get_lines() if line.get_markerfacecolor() == "none"]
        assert ax.get_legend() is None and rings == []
        (text,) = ax.texts
        return text.get_text(), text.xy, text.get_va()

    assert label(result) == ("IIP light curve", (1, 1), "top")  # the range ends left of the middle: the corner
    wide = replace(result, peak_mjd_err_high=200.0)  # it reaches the right half: above the panel, at the left
    wide._source = result._source
    assert label(wide) == ("IIP light curve", (0, 1), "bottom") and overlaps(wide.plot()) == []
    example = strider.load_example()
    bright = sorted(example.spectra, key=lambda spectrum: spectrum.mjd)
    bright[-2] = replace(bright[-2], flux=6 * bright[-2].flux, error=6 * bright[-2].error)
    label(model.classify(replace(example, spectra=bright)))  # one far from the curve: drawn as it is, unmarked


def test_the_main_redshift_is_ringed_on_the_map(result):
    ax = panel(result.plot(), "(d)")
    (ring,) = ax.get_lines()
    cell = int(np.abs(result.redshift_grid - result.redshift).argmin())
    assert ring.get_xdata()[0] == result.redshift
    assert ring.get_ydata()[0] == int(np.argmax(plot._joint(result)[:, cell]))


def test_the_rows_of_the_first_spectra_follow_their_results(result, steps):
    figure = plot.figure(result, steps=steps)
    rows = [ax for ax in figure.axes if ax.get_ylabel() in ("Class\nprobability", "Redshift", "Day of peak")]
    first = result.spectrum_mjd[0]
    points = {ax.get_ylabel(): ax.get_lines()[0].get_ydata() for ax in rows[1:]}
    np.testing.assert_allclose(points["Redshift"], [r.redshift for r in steps.values()])
    np.testing.assert_allclose(points["Day of peak"], [r.peak_mjd - first for r in steps.values()])
    np.testing.assert_allclose(rows[1].get_lines()[0].get_xdata(), [r.spectrum_mjd[-1] - first for r in steps.values()])
    assert all(len(ax.get_lines()) == 1 for ax in rows[1:2])  # no true value given, none drawn
    keys = [text.get_text() for text in rows[1].get_legend().get_texts()]
    assert keys == ["Estimate,\n68% range"]
    stacked = [patch for patch in rows[0].collections]
    assert len(stacked) == 4
    top = stacked[-1].get_paths()[0].vertices[:, 1]
    assert np.allclose(top[np.isfinite(top)].max(), 1.0)


def test_the_true_values_are_dashed_lines_only_when_given(result, steps):
    figure = plot.figure(result, steps=steps, true_redshift=TRUE_REDSHIFT, true_peak_mjd=TRUE_PEAK)
    rows = {ax.get_ylabel(): ax for ax in figure.axes if ax.get_ylabel() in ("Redshift", "Day of peak")}
    true = {
        key: [line.get_ydata()[0] for line in ax.get_lines() if line.get_linestyle() == "--"]
        for key, ax in rows.items()
    }
    assert true == {"Redshift": [TRUE_REDSHIFT], "Day of peak": [TRUE_PEAK - result.spectrum_mjd[0]]}
    keys = [text.get_text() for text in rows["Redshift"].get_legend().get_texts()]
    assert keys == ["Estimate,\n68% range", "True value"]


def test_the_ninety_percent_mark_says_at_or_by(result, steps):
    top = result.top_class
    reached = next(k for k, r in steps.items() if r.class_probabilities[top] >= 0.9)
    title = [ax.get_title(loc="right") for ax in plot.figure(result, steps=steps).axes if ax.get_title(loc="right")]
    assert title == [f"$\\blacktriangledown$ {plot._name(top)} probability reaches 90% at spectrum {reached}"]
    sparse = {k: steps[k] for k in (1, reached)}
    title = [ax.get_title(loc="right") for ax in plot.figure(result, steps=sparse).axes if ax.get_title(loc="right")]
    word = "at" if reached <= 2 else "by"
    assert title == [f"$\\blacktriangledown$ {plot._name(top)} probability reaches 90% {word} spectrum {reached}"]
    later = {k: replace(r, spectra_used=[i + 3 for i in r.spectra_used]) for k, r in steps.items()}
    title = [ax.get_title(loc="right") for ax in plot.figure(result, steps=later).axes if ax.get_title(loc="right")]
    assert title[0].endswith(f"at spectrum {reached + 3}")  # by its number in the input


def test_a_result_without_its_spectra_has_no_figure(result):
    with pytest.raises(ValueError, match="this result has no figure"):
        replace(result).plot()


@pytest.mark.parametrize("workers", [1, 2])
def test_a_batch_saves_each_figure_and_keeps_none(model, tmp_path, workers):
    objects = strider.load_example(batch=True)
    objects["a/b c"] = objects["sn_ia"]
    results = model.classify_many(objects, plots=tmp_path / "figures", workers=workers)
    altered = "a_b_c-" + hashlib.sha256(b"a/b c").hexdigest()[:8] + ".png"  # 'a_b_c' itself stays free
    assert sorted(path.name for path in (tmp_path / "figures").iterdir()) == sorted(
        [altered, *(f"{key}.png" for key in objects if key != "a/b c")]
    )
    with pytest.raises(ValueError, match="this result has no figure"):
        results["sn_ia"].plot()


def test_a_figure_that_cannot_be_saved_is_logged_and_the_batch_goes_on(model, tmp_path, monkeypatch, caplog):
    from strider import model as module

    def broken(*args):
        raise OSError("disk full")

    monkeypatch.setattr(module, "_save_figure", broken)
    with caplog.at_level(logging.WARNING, logger="strider"):
        results = model.classify_many(
            strider.load_example(batch=True), tmp_path / "results.parquet", plots=tmp_path / "figures"
        )
    assert any("the figure could not be saved (OSError: disk full)" in r.getMessage() for r in caplog.records)
    assert all(not isinstance(result, str) for result in results.values())
    assert (tmp_path / "results.parquet").stat().st_size > 0


def test_drawing_the_figure_changes_no_number(result, steps):
    before = json.dumps(result.to_dict())
    plot.figure(result, steps=steps)
    assert json.dumps(result.to_dict()) == before


def same(result, expected):
    """Whether two results agree in every field but ``spectra_used``."""
    first, second = result.to_dict(), expected.to_dict()
    del first["spectra_used"], second["spectra_used"]
    return json.dumps(first) == json.dumps(second)


def test_the_accumulation_figure_classifies_every_number_of_spectra(model, tmp_path, monkeypatch):
    drawn = {}

    def figure(result, name, steps, true_redshift, true_peak_mjd):
        drawn.update(result=result, name=name, steps=steps, truth=(true_redshift, true_peak_mjd))
        return plt.figure()

    monkeypatch.setattr(plot, "figure", figure)
    model.plot_accumulation(strider.load_example(), name="sn_ia", true_redshift=0.5, true_peak_mjd=61940.0)
    assert list(drawn["steps"]) == list(range(1, 12)) and drawn["result"] is drawn["steps"][11]
    assert same(drawn["result"], model.classify(strider.load_example()))
    assert drawn["name"] == "sn_ia" and drawn["truth"] == (0.5, 61940.0)


def test_the_accumulation_figure_is_saved(model, tmp_path):
    figure = model.plot_accumulation(strider.load_example(), steps=[1, 4, 11], path=tmp_path / "arrival.png")
    assert panel(figure, "(f)") is not None
    assert (tmp_path / "arrival.png").stat().st_size > 10_000


def test_each_step_is_classify_of_the_first_spectra_by_date(model):
    example = strider.load_example()
    order = np.random.default_rng(1).permutation(len(example.spectra))
    spectra = [example.spectra[i] for i in order]
    arrays = [[getattr(spectrum, name) for spectrum in spectra] for name in ("wavelength", "flux", "error", "mjd")]
    results = model.classify_first(*arrays, steps=[1, 2, 4, 11])
    assert list(results) == [1, 2, 4, 11]
    for k, result in results.items():
        assert same(result, model.classify(by_date(example, k)))
        assert result.spectra_used == np.argsort(arrays[3])[:k].tolist()


def test_a_spectrum_left_out_is_skipped(model):
    example = strider.load_example()
    earliest = example.spectra[0]
    short = replace(earliest, wavelength=earliest.wavelength[:30], flux=earliest.flux[:30], error=earliest.error[:30])
    transient = replace(example, spectra=[short, *example.spectra[1:]])
    results = model.classify_first(transient)
    assert list(results) == [1, 2, 3, 5, 10]
    assert results[1].spectra_used == [1] and 0 in results[10].spectra_dropped
    with pytest.raises(ValueError, match="steps go up to 11 spectra, but this transient has 10 that can be used"):
        model.classify_first(transient, steps=[2, 11])


@pytest.mark.parametrize(
    "priors",
    [
        {"host_redshift": 0.5, "host_redshift_error": 0.05},
        {"class_prior": dict.fromkeys(CLASSES, 1.0) | {"Ia": 5.0}},
        {"redshift_range": (0.3, 1.5)},
        {"classes": ["Ia", "IIP", "Ic"]},
    ],
)
def test_classify_first_passes_the_priors_on(model, priors):
    example = strider.load_example()
    result = model.classify_first(example, steps=[3], **priors)[3]
    assert same(result, model.classify(by_date(example, 3), **priors))
    assert not same(result, model.classify(by_date(example, 3)))


def test_classify_first_uses_the_host_a_transient_carries(model):
    example = strider.load_example()
    hosted = replace(example, host_redshift=0.5, host_redshift_error=0.05)
    result = model.classify_first(hosted, steps=[3])[3]
    assert same(result, model.classify(by_date(hosted, 3)))
    assert not same(result, model.classify(by_date(example, 3)))


@pytest.mark.parametrize(
    ("count", "steps"),
    [
        (1, [1]),
        (2, [1, 2]),
        (6, [1, 2, 3, 5, 6]),
        (20, [1, 2, 3, 5, 10, 20]),
        (21, [1, 3, 5, 10, 20, 21]),
    ],
)
def test_the_default_steps(count, steps):
    assert _steps(None, count) == steps
    assert _steps("all", count) == list(range(1, count + 1))


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"steps": [2, 12]}, "steps go up to 12 spectra, but this transient has 11"),
        ({"steps": [3, 2]}, "in increasing order"),
        ({"steps": [0, 2]}, "at least 1"),
        ({"steps": [True]}, "whole and at least 1"),
        ({"steps": 5}, "must be a sequence of numbers of spectra"),
        ({"steps": "some"}, "must be a sequence of numbers of spectra"),
        ({"true_redshift": 7.0}, "true_redshift 7.0 must be a number within the model's redshifts"),
        ({"true_peak_mjd": float("nan")}, "true_peak_mjd nan must be a finite number"),
    ],
)
def test_the_accumulation_figure_refuses_what_it_cannot_draw(model, options, message):
    with pytest.raises(ValueError, match=message):
        model.plot_accumulation(strider.load_example(), **options)
