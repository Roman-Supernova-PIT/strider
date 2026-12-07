"""Classifying with the synthetic package: one transient, its two parts, a batch, and the batch tables."""

import json
import logging
import sys
import warnings
from dataclasses import replace
from importlib.resources import files

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pq = pytest.importorskip("pyarrow.parquet")

import strider  # noqa: E402
from strider import posterior  # noqa: E402
from strider.io import FLAGS, Spectrum, Transient, _name, _percent, read_spectra, write_spectra  # noqa: E402
from strider.preprocess import network_rows, rows, transient_level  # noqa: E402
from strider.tests.synthetic_package import ARCHIVE, CLASSES, package_files, write_directory  # noqa: E402

EXAMPLE = files("strider") / "data" / "example.parquet"


@pytest.fixture(scope="module")
def model():
    return strider.load_model(ARCHIVE)


def lists(transient):
    return [
        [getattr(spectrum, name) for spectrum in transient.spectra] for name in ("wavelength", "flux", "error", "mjd")
    ]


def test_the_classes_are_the_package_s_own_names_and_their_groups(model):
    assert model.classes == CLASSES and model.groups[3:7] == ["SN II"] * 3 + ["Stripped-envelope"]
    assert model.groups[:3] == ["SN Ia", "Peculiar Ia", "Peculiar Ia"] and model.groups[-1] == "Rare"
    assert model.training_start[CLASSES.index("IIn")] == pytest.approx(
        model.redshift_grid[model.redshift_grid >= 0.5][0]
    )
    assert model.training_start[0] == 0.0


def test_one_transient(model):
    data = lists(read_spectra(EXAMPLE)["sn_ia"])
    result = model.classify(*data)
    assert sum(result.class_probabilities.values()) == pytest.approx(1.0)
    assert sum(result.equal_prior_probabilities.values()) == pytest.approx(1.0)
    assert result.p_ia == result.class_probabilities["Ia"]
    assert result.redshift_posterior.sum() == pytest.approx(1.0)
    assert result.redshift_cell_widths.sum() == pytest.approx(result.redshift_grid[-1] - result.redshift_grid[0])
    low, high = result.redshift - result.redshift_err_low, result.redshift + result.redshift_err_high
    assert (low, high) == pytest.approx(posterior.central_interval(result.redshift_grid, result.redshift_posterior))
    low95, high95 = posterior.central_interval(result.redshift_grid, result.redshift_posterior, 0.95)
    assert low95 <= low <= high <= high95
    assert (result.redshift, result.redshift_probability) == result.redshift_peaks[0]
    assert [p for _, p in result.redshift_peaks] == sorted((p for _, p in result.redshift_peaks), reverse=True)
    assert ("second_redshift" in result.warning_codes) == (len(result.redshift_peaks) > 1)
    assert not result.flags["low_coverage"] and np.isfinite(result.error_scale)
    assert result.class_redshifts["Ia"] == result.redshift_given("Ia").redshift
    assert result.log_evidence.shape == result.class_redshift_posterior.shape
    assert result.days_observed > 0 and np.isfinite(result.snr_per_100A)
    assert list(result.flags) == list(FLAGS) and result.status == "ok"
    assert not result.flags["fit_failed"] and not result.flags["time_series_failed"]
    assert result.fit_failure is None and result.time_series_failure is None
    assert set(result.trained_classes) <= set(model.classes)
    assert result.spectra_used == list(range(11)) and result.spectra_dropped == {}
    assert result.spectrum_mjd == sorted(result.spectrum_mjd) and len(result.spectrum_mjd) == 11
    json.dumps(result.to_dict(), allow_nan=False)

    host = float(model.redshift_grid[8])
    hosted = model.classify(*data, host_redshift=host, host_redshift_error=0.01, host_redshift_outlier=0.0)
    assert hosted.redshift_posterior[8] > 0.9
    plain = model.classify(*data)
    doubted = model.classify(*data, host_redshift=host, host_redshift_error=0.01)  # 5% left for a wrong host
    assert plain.redshift_posterior[8] < doubted.redshift_posterior[8] < hosted.redshift_posterior[8]
    with pytest.raises(ValueError, match="together"):
        model.classify(*data, host_redshift=host)
    with pytest.raises(ValueError, match="must be numbers"):
        model.classify(*data, host_redshift="0.5", host_redshift_error=0.01)
    with pytest.raises(ValueError, match="more than 5 errors outside the model's redshift range"):
        model.classify(*data, host_redshift=3.06, host_redshift_error=0.01)
    trusted = model.classify(*data, host_redshift=3.04, host_redshift_error=0.01, host_redshift_outlier=0.0)
    assert trusted.redshift_posterior[-1] > 0.9
    with pytest.raises(ValueError, match="from 0 up to 1"):
        model.classify(*data, host_redshift=0.5, host_redshift_error=0.01, host_redshift_outlier=1.0)


def test_the_result_fuses_the_fit_and_the_time_series_as_the_posterior_module_does(model):
    """The probability map is a E + w L on the trained classes and redshifts, up to a constant, and -inf elsewhere,
    with E the fit's two parts as `strider.posterior.fit_parts` weighs them and L the time-series network's score of
    the bins divided by the transient's level."""
    transient = strider.load_example()
    found = rows(*lists(transient))
    output = model._evaluate(found)
    trained = np.isfinite(model.prior["training"])
    fit = model.joint_fit.fit(found.mjd, found.flux, found.error)
    np.testing.assert_array_equal(output["fit"].evidence, fit.evidence)
    level = transient_level(found, model.series_profile)
    series = model.time_series.score(found.mjd, *network_rows(found, model.series_profile, level))
    np.testing.assert_array_equal(output["time_series"], series)
    free, tied = posterior.fit_parts(*fit.evidence, fit.exposure, *model.fit_settings)
    a, w = model.weights
    result = model.classify(transient)
    difference = result.log_evidence[trained] - (a * (free + tied) + w * series)[trained]
    assert np.ptp(difference) < 1e-9 and np.isneginf(result.log_evidence[~trained]).all()
    as_trained = model._evaluate(found, factor=1.0)["time_series"]  # the flux in its given unit, not the training's
    assert not np.array_equal(as_trained, series)


def test_a_part_that_fails_leaves_the_other_and_says_why(model, monkeypatch, tmp_path):
    transient = strider.load_example()
    found = rows(*lists(transient))
    trained = np.isfinite(model.prior["training"])

    def refuse(*args):
        raise ValueError("no row is usable (faked)")

    monkeypatch.setattr(model.joint_fit, "fit", refuse)
    with pytest.warns(
        UserWarning, match=r"the joint spectral fit could not be used .*; the result uses only the time-series network"
    ):
        alone = model.classify(transient)
    series = model._evaluate(found)["time_series"]
    assert alone.flags["fit_failed"] and alone.fit_failure == "ValueError: no row is usable (faked)"
    assert alone.status == "time_series_only" and "fit_failed" in alone.warning_codes
    assert np.ptp(alone.log_evidence[trained] - model.weights[1] * series[trained]) < 1e-9
    assert "joint fit failed" in alone.summary().splitlines()[-1]
    monkeypatch.undo()

    # a transient without bins from 1.0 to 1.6 µm has no level: the networks cannot read it, the fit can
    blue = [np.where(w < 9800.0, e, np.nan) for w, e in zip(lists(transient)[0], lists(transient)[2])]
    with pytest.warns(UserWarning, match="the time-series network could not be used"):
        fit_only = model.classify(lists(transient)[0], lists(transient)[1], blue, lists(transient)[3])
    assert fit_only.flags["time_series_failed"] and fit_only.time_series_failure.startswith("NoLevelError: ")
    assert fit_only.status == "fit_only" and not fit_only.flags["fit_failed"]
    assert np.isnan(fit_only.snr_per_100A) and fit_only.to_dict()["snr_per_100A"] is None

    monkeypatch.setattr(model.joint_fit, "fit", refuse)
    failed = model.classify_many({"blue": Transient([replace(v, error=e) for v, e in zip(transient.spectra, blue)])})
    assert failed["blue"].startswith("ValueError: neither part could be used: the joint spectral fit (ValueError")
    assert "NoLevelError" in failed["blue"]


def test_a_batch_survives_a_bad_object_and_its_tables_round_trip(model, tmp_path):
    objects = read_spectra(EXAMPLE)
    host = float(model.redshift_grid[8])
    objects["hosted"] = Transient(objects["sn_ia"].spectra, host, 0.01)
    objects["short"] = Transient([Spectrum(np.geomspace(8000.0, 9000.0, 50), np.ones(50), np.ones(50), 60000.0)])
    write_spectra(objects, tmp_path / "spectra.parquet")
    found = read_spectra(tmp_path / "spectra.parquet")
    assert list(found) == list(objects)
    assert (found["hosted"].host_redshift, found["hosted"].host_redshift_error) == (host, 0.01)

    results = model.classify_many(found, tmp_path / "results.parquet", host_redshift_outlier=0.0)
    assert results["short"].startswith("ValueError: no spectrum fills 20 of the 70 wavelength bins")
    alone = model.classify(*lists(objects["sn_ia"]), host_redshift_outlier=0.0)
    assert results["sn_ia"].class_probabilities == alone.class_probabilities
    assert results["hosted"].redshift_posterior[8] > 0.9
    table = pq.read_table(tmp_path / "results.parquet")
    by_id = {row["object_id"]: row for row in table.to_pylist()}
    assert by_id["short"]["failure"].startswith("ValueError") and by_id["short"]["p_ia"] is None
    assert by_id["sn_ia"]["p_ia"] == alone.p_ia and by_id["sn_ia"]["failure"] is None
    assert by_id["sn_ia"]["status"] == "ok" and by_id["sn_ia"]["group"] == alone.group
    assert by_id["hosted"]["fingerprint"] == model.fingerprint
    assert len(json.loads(table.schema.metadata[b"redshift_grid"])) == len(model.redshift_grid)


def test_a_survey_prior_without_some_class_refuses_the_package(tmp_path):
    def without_kn(priors):
        priors["survey"]["class_fraction"]["KN"] = 0.0
        return priors

    path = write_directory(tmp_path / "package", package_files(), **{"priors.json": without_kn})
    with pytest.raises(ValueError, match=f"model package {path}: priors.json gives KN no share"):
        strider.load_model(path)


def test_a_missing_gpu_and_a_wrong_thread_count_are_refused(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(ValueError, match="needs a CUDA GPU"):
        strider.load_model(ARCHIVE, device="cuda")
    with pytest.raises(ValueError, match="needs a Mac's GPU"):
        strider.load_model(ARCHIVE, device="mps")
    with pytest.raises(ValueError, match="threads must be a whole number of at least 1"):
        strider.load_model(ARCHIVE, threads=0)


def test_a_device_the_joint_fit_cannot_run_on_is_refused_at_load_and_an_index_is_taken(monkeypatch):
    for device, reason in (("cpu:1", "there is no device 'cpu:1'"), ("tpu", "the device is 'cpu', 'cuda' or 'mps'")):
        with pytest.raises(ValueError, match=reason):
            strider.load_model(ARCHIVE, device=device)
    indexed = strider.load_model(ARCHIVE, device="cpu:0")
    result = indexed.classify(strider.load_example())
    assert result.status == "ok" and result.fit_failure is None


def test_a_part_that_cannot_be_built_stops_a_batch_rather_than_failing_each_transient(monkeypatch):
    from strider import spectral_fit

    model, calls = strider.load_model(ARCHIVE), []

    def broken(*args, **kwargs):
        calls.append(1)
        raise ValueError("the tables could not be built (faked)")

    monkeypatch.setattr(spectral_fit.JointFit, "__init__", broken)
    with pytest.raises(ValueError, match="could not be built"):
        model.classify(strider.load_example())
    calls.clear()
    with pytest.raises(ValueError, match="could not be built"):
        model.classify_many(read_spectra(EXAMPLE))
    assert calls == [1]


def test_neither_the_flux_unit_nor_the_order_of_spectra_on_one_date_changes_the_result(model):
    wavelength, flux, error, mjd = lists(read_spectra(EXAMPLE)["sn_ia"])
    base = model.classify(wavelength, flux, error, mjd)
    unit = 2.0**40  # a power of two, so that every rescaled value is exact
    scaled = model.classify(wavelength, [f * unit for f in flux], [e * unit for e in error], mjd)
    assert scaled.class_probabilities == base.class_probabilities
    assert np.array_equal(scaled.redshift_posterior, base.redshift_posterior)
    for unit in (3.0, 1e17):
        scaled = model.classify(wavelength, [f * unit for f in flux], [e * unit for e in error], mjd)
        np.testing.assert_allclose(
            list(scaled.class_probabilities.values()), list(base.class_probabilities.values()), rtol=0, atol=1e-4
        )  # the joint fit runs in 32-bit floats
        assert scaled.flags == base.flags and scaled.spectra_used == base.spectra_used

    same_date = list(mjd)
    same_date[3] = same_date[4]
    swap = [0, 1, 2, 4, 3, 5, 6, 7, 8, 9, 10]
    first = model.classify(wavelength, flux, error, same_date)
    second = model.classify(*([values[i] for i in swap] for values in (wavelength, flux, error, same_date)))
    assert second.class_probabilities == first.class_probabilities
    assert np.array_equal(second.redshift_posterior, first.redshift_posterior)
    assert [swap[i] for i in second.spectra_used] == first.spectra_used


def test_a_worker_refuses_a_package_whose_files_changed_though_its_fingerprint_did_not(tmp_path, monkeypatch):
    import hashlib

    from strider import model as module

    first = write_directory(tmp_path / "first", package_files())
    loaded = strider.load_model(first)
    changed = write_directory(tmp_path / "changed", package_files())
    (changed / "MODEL_CARD.md").write_text("another card")  # outside the fingerprint
    sums = "".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
        for path in sorted(changed.iterdir())
        if path.name != "SHA256SUMS"
    )
    (changed / "SHA256SUMS").write_text(sums)
    assert strider.load_model(changed).fingerprint == loaded.fingerprint
    monkeypatch.setattr(torch, "set_num_threads", lambda count: None)  # as a worker would, but not here
    monkeypatch.setattr(module, "_worker_model", None)
    module._start_worker(first, loaded.files_sha256, False)
    with pytest.raises(RuntimeError, match="changed after it was loaded"):
        module._start_worker(changed, loaded.files_sha256, False)


def test_workers_give_the_results_of_one_process_in_order(model):
    objects = read_spectra(EXAMPLE)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # as each worker runs
    try:
        alone = model.classify_many(objects)
    finally:
        torch.set_num_threads(threads)
    together = model.classify_many(objects, workers=2)
    assert list(together) == list(objects)
    for key, result in alone.items():
        assert together[key].class_probabilities == result.class_probabilities
        assert np.array_equal(together[key].redshift_posterior, result.redshift_posterior)
    with pytest.raises(ValueError, match="workers"):
        model.classify_many(objects, workers=0)
    for chunk in (0, 2.5, None):
        with pytest.raises(ValueError, match=f"chunk must be a whole number of at least 1, not {chunk!r}"):
            model.classify_many(objects, chunk=chunk)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a Mac's GPU")
def test_a_macs_gpu_gives_the_cpus_answer(model):
    objects = read_spectra(EXAMPLE)
    on_cpu, on_gpu = model.classify_many(objects), strider.load_model(ARCHIVE, device="mps").classify_many(objects)
    for key, cpu in on_cpu.items():
        gpu = on_gpu[key]
        assert gpu.top_class == cpu.top_class and gpu.redshift == pytest.approx(cpu.redshift, abs=1e-4)
        for name, p in cpu.class_probabilities.items():
            assert gpu.class_probabilities[name] == pytest.approx(p, abs=1e-4)
        assert gpu.peak_mjd == pytest.approx(cpu.peak_mjd, abs=5e-3)


def test_on_a_gpu_each_transient_s_gpu_memory_is_measured(monkeypatch):
    from strider.model import _gpu_peak_memory_mb, _reset_gpu_peak

    calls = []
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: calls.append(("reset", device)))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: calls.append(("peak", device)) or 2.1e9)
    _reset_gpu_peak("cuda:0")
    assert _gpu_peak_memory_mb("cuda:0") == pytest.approx(2100.0) and calls == [("reset", "cuda:0"), ("peak", "cuda:0")]
    _reset_gpu_peak("cpu")
    assert _gpu_peak_memory_mb("cpu") is None and len(calls) == 2


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a Mac's GPU")
def test_on_a_macs_gpu_each_row_gives_the_gpu_s_memory(tmp_path):
    on_gpu = strider.load_model(ARCHIVE, device="mps")
    on_gpu.classify_many(read_spectra(EXAMPLE), tmp_path / "gpu.parquet")
    found = pq.read_table(tmp_path / "gpu.parquet").column("gpu_peak_memory_mb").to_pylist()
    assert all(mb > 0 for mb in found)


def test_on_a_gpu_the_networks_run_without_tf32():
    from strider.model import _exact_float32

    saved = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        with _exact_float32("cuda:0"):
            assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
        assert torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32
        with _exact_float32("cpu"):
            assert torch.backends.cuda.matmul.allow_tf32
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


def test_a_stop_during_one_file_s_write_writes_no_transient_twice(model, tmp_path, monkeypatch):
    pytest.importorskip("h5py")
    from strider import io

    objects, write = strider.load_example(batch=True), io.ProbabilityMapsFile.write

    def stopped(self, results):  # the scheduler's stop lands in the probability-map write, after the results'
        monkeypatch.setattr(io.ProbabilityMapsFile, "write", write)
        raise SystemExit(143)

    monkeypatch.setattr(io.ProbabilityMapsFile, "write", stopped)
    with pytest.raises(SystemExit):
        model.classify_many(objects, tmp_path / "out.parquet", probability_maps=tmp_path / "maps.h5", chunk=3)
    assert not (tmp_path / "out.parquet").exists()  # a stopped run keeps its parts, to resume
    assert pq.read_table(tmp_path / "out.parquet.parts").column("object_id").to_pylist() == list(objects)


def test_a_batch_that_stops_first_writes_the_transients_done(model, tmp_path, monkeypatch):
    objects, each = read_spectra(EXAMPLE), model._each

    def stopped(*args):
        for n, found in enumerate(each(*args)):
            if n == 2:
                raise KeyboardInterrupt
            yield found

    monkeypatch.setattr(model, "_each", stopped)
    with pytest.raises(KeyboardInterrupt):
        model.classify_many(objects, tmp_path / "out.parquet", chunk=5)
    assert pq.read_table(tmp_path / "out.parquet.parts").column("object_id").to_pylist() == list(objects)[:2]
    monkeypatch.undo()
    with pytest.raises(ValueError, match="is left from a run that stopped: resume it"):
        model.classify_many(objects, tmp_path / "out.parquet")
    found = model.classify_many(objects, tmp_path / "out.parquet", resume=True)
    assert list(found) == list(objects)[2:]  # the two saved are skipped
    assert pq.read_table(tmp_path / "out.parquet").column("object_id").to_pylist() == list(objects)
    assert not (tmp_path / "out.parquet.parts").exists()


def test_a_resumed_run_gives_the_rows_of_one_run(model, tmp_path, monkeypatch):
    """Stopped after two transients and resumed; the time and memory each took aside."""
    objects = read_spectra(EXAMPLE)
    model.classify_many(objects, tmp_path / "whole.parquet")
    each = model._each

    def stopped(*args):
        for n, found in enumerate(each(*args)):
            if n == 2:
                raise KeyboardInterrupt
            yield found

    monkeypatch.setattr(model, "_each", stopped)
    with pytest.raises(KeyboardInterrupt):
        model.classify_many(objects, tmp_path / "resumed.parquet", chunk=1)
    monkeypatch.undo()
    model.classify_many(objects, tmp_path / "resumed.parquet", resume=True)
    taken = ("seconds", "cpu_seconds", "peak_memory_mb")
    whole, resumed = (pq.read_table(tmp_path / f"{name}.parquet").drop(list(taken)) for name in ("whole", "resumed"))
    assert resumed.to_pylist() == whole.to_pylist()


def test_every_batch_gives_one_schema_with_the_grid(model, tmp_path):
    import pyarrow as pa

    objects = read_spectra(EXAMPLE)
    short = Transient([Spectrum(np.geomspace(8000.0, 9000.0, 50), np.ones(50), np.ones(50), 60000.0)])
    tables = []
    for name, batch in (("mixed", objects | {"short": short}), ("failing", {"short": short}), ("empty", {})):
        model.classify_many(batch, tmp_path / f"{name}.parquet", chunk=2)
        tables.append(pq.read_table(tmp_path / f"{name}.parquet"))
    assert [table.num_rows for table in tables] == [4, 1, 0]
    assert all(table.schema.equals(tables[0].schema) for table in tables)  # each run's record differs
    metadata = tables[2].schema.metadata
    np.testing.assert_allclose(json.loads(metadata[b"redshift_grid"]), model.redshift_grid)
    np.testing.assert_allclose(json.loads(metadata[b"redshift_cell_widths"]), model.widths)
    combined = pa.concat_tables(tables)
    assert combined.num_rows == 5 and combined.schema.field("failure").type == pa.string()


def test_a_transient_or_a_table_gives_the_result_of_its_arrays_and_prints_its_report(model):
    transient = read_spectra(EXAMPLE)["sn_ia"]
    alone = model.classify(*lists(transient))
    found = model.classify(Transient(transient.spectra))
    assert found.class_probabilities == alone.class_probabilities
    assert np.array_equal(found.redshift_posterior, alone.redshift_posterior)
    ranked = sorted(found.class_probabilities.items(), key=lambda item: -item[1])
    assert (found.top_class, found.top_probability, found.second_class) == (*ranked[0], ranked[1][0])
    report = found.report("my transient").splitlines()
    assert str(found) == found.summary()
    assert all(len(line) <= 80 for line in report) and report[0] == "my transient"
    labels = ["Class", "Group", "Redshift", "Peak date", "Confidence", "Data"]
    assert [line[:17].strip() for line in report[1:8] if line[:17].strip()] == labels
    data = f"  Data           11 spectra      over 100 days observed, S/N {found.snr_per_100A:.1f} per 100 A"
    assert data in report
    assert repr(found) == f"<Classification {ranked[0][0]} {100 * ranked[0][1]:.0f}%, z {found.redshift:.2f}>"
    with pytest.raises(ValueError, match="give a table with one row per pixel"):
        model.classify(lists(transient)[0])
    hosted = model.classify(Transient(transient.spectra, float(model.redshift_grid[8]), 0.01), host_redshift_outlier=0)
    assert hosted.redshift_posterior[8] > 0.9
    given = model.classify(
        Transient(transient.spectra, 0.1, 0.01),
        host_redshift=float(model.redshift_grid[8]),
        host_redshift_error=0.01,
        host_redshift_outlier=0,
    )
    assert given.class_probabilities == hosted.class_probabilities


def test_the_class_confidence_and_its_group_are_read_before_any_prior(model):
    transient = strider.load_example()
    result = model.classify(transient)
    output = model._evaluate(rows(*lists(transient)))
    free, tied = posterior.fit_parts(*output["fit"].evidence, output["fit"].exposure, *model.fit_settings)
    a, w = model.weights
    score = np.where(np.isfinite(model.prior["training"]), a * (free + tied) + w * output["time_series"], -np.inf)
    top = score.max(1)
    best = int(np.argmax(top))
    assert result.closest_match[0] == CLASSES[best]
    assert result.confidence_gap == pytest.approx(top[best] - np.delete(top, best).max(), abs=1e-9)
    outside = [n for n, group in enumerate(model.groups) if group != model.groups[best]]
    assert result.group_confidence_gap == pytest.approx(top[best] - top[outside].max(), abs=1e-9)
    assert result.group_confidence_gap >= result.confidence_gap
    level = "high" if result.group_confidence_gap >= 5 else "medium" if result.group_confidence_gap >= 2 else "low"
    assert result.group_confidence == level
    inside = np.isfinite(posterior.redshift_range_log_prior(model.redshift_grid, 0.9, 1.5))
    ranged = model.classify(transient, classes=["Ia", "91bg", "IIL", "Ib"], redshift_range=(0.9, 1.5))
    kept = np.where(np.isin(CLASSES, ["Ia", "91bg", "IIL", "Ib"])[:, None] & inside, score, -np.inf).max(1)
    best = int(np.argmax(kept))
    outside = [n for n, group in enumerate(model.groups) if group != model.groups[best]]
    assert ranged.closest_match[0] == CLASSES[best]
    assert ranged.group_confidence_gap == pytest.approx(kept[best] - kept[outside].max(), abs=1e-9)
    one = model.classify(transient, classes=["IIP"])
    assert one.runner_up_class is None and np.isnan(one.confidence_gap) and np.isnan(one.group_confidence_gap)
    assert one.class_confidence == one.group_confidence == "not assessed"
    json.dumps(one.to_dict(), allow_nan=False)
    sn2 = model.classify(transient, classes=["IIP", "IIL", "IIn"])
    assert sn2.group == "SN II" and sn2.group_probability == pytest.approx(1.0) and np.isnan(sn2.group_confidence_gap)
    assert sn2.group_confidence == "not assessed"


def test_each_score_prefers_its_own_best_class_where_its_part_was_used(model, monkeypatch):
    transient = strider.load_example()
    output = model._evaluate(rows(*lists(transient)))
    free, tied = posterior.fit_parts(*output["fit"].evidence, output["fit"].exposure, *model.fit_settings)
    inside = np.isfinite(posterior.redshift_range_log_prior(model.redshift_grid, 0.9, 1.5))

    def best(score, allowed=True):  # each class at its own best redshift, on the trained cells allowed
        kept = np.where(np.isfinite(model.prior["training"]) & allowed, score, -np.inf)
        return CLASSES[int(np.argmax(kept.max(1)))]

    result = model.classify(transient)
    found = (result.network_class, result.shape_class, result.light_curve_class)
    assert found == (best(output["time_series"]), best(free), best(tied))
    chosen = ["Ia", "91bg", "IIL", "Ib"]
    allowed = np.isin(CLASSES, chosen)[:, None] & inside
    ranged = model.classify(
        transient,
        classes=chosen,
        redshift_range=(0.9, 1.5),
        class_prior={"Ia": 1.0, "91bg": 1.0, "IIL": 1.0, "Ib": 1e6},
    )
    found = (ranged.network_class, ranged.shape_class, ranged.light_curve_class)
    assert found == (best(output["time_series"], allowed), best(free, allowed), best(tied, allowed))  # no prior

    def refuse(*args):
        raise ValueError("no row is usable (faked)")

    monkeypatch.setattr(model.joint_fit, "fit", refuse)
    with pytest.warns(UserWarning, match="the joint spectral fit could not be used"):
        alone = model.classify(transient)
    assert (alone.network_class, alone.shape_class, alone.light_curve_class) == (result.network_class, None, None)
    assert "  Scores         Network         Shape           Light curve" in alone.report().splitlines()
    assert (
        alone.report().splitlines().count(f"                 {_name(result.network_class):<16}not used        not used")
        == 1
    )


def test_the_group_probabilities_sum_the_class_probabilities(model):
    result = model.classify(strider.load_example(batch=True)["a_masked_block"])
    assert list(result.group_probabilities) == ["SN Ia", "Peculiar Ia", "SN II", "Stripped-envelope", "Rare"]
    for group, probability in result.group_probabilities.items():
        members = [p for p, name in zip(result.class_probabilities.values(), model.groups) if name == group]
        assert probability == pytest.approx(sum(members), rel=1e-12)
    assert sum(result.group_probabilities.values()) == pytest.approx(1.0)
    assert result.group == max(result.group_probabilities, key=result.group_probabilities.get)
    assert result.group_probability == result.group_probabilities[result.group]
    assert result.group != model.groups[CLASSES.index(result.closest_match[0])]  # SN Ia most likely, IIP the closest
    assert result.summary().splitlines()[2] == f"  Group          SN Ia           {_percent(result.group_probability)}"
    assert f"most likely overall: {_name(result.top_class)}" in result.summary()


def test_a_top_class_below_its_working_s_n_or_with_none_is_warned_of(model, tmp_path, monkeypatch):
    from strider import model as module
    from strider.package import _read_files

    batch = strider.load_example(batch=True)
    unmeasured = model.classify(batch["a_masked_block"])  # its spectra cover too little of 1.0-1.6 µm
    assert np.isnan(unmeasured.snr_per_100A) and "below_working_snr" not in unmeasured.warning_codes
    assert "over 3 days observed, S/N not measured" in unmeasured.summary()
    measured = module.rows
    monkeypatch.setattr(module, "rows", lambda *args: replace(measured(*args), snr_per_100A=0.0))
    faint = model.classify(batch["a_masked_block"])  # SN Ia at S/N 0.0, below its 1
    assert faint.top_class == "Ia" and faint.snr_per_100A < model.working_snr["Ia"] == 1.0
    assert "SN Ia classified reliably only from S/N 1 per 100 Å in simulations" in faint.warnings
    assert "below_working_snr" in faint.warning_codes and "no_working_snr" not in faint.warning_codes
    joined = " ".join(line.strip() for line in faint.summary().splitlines())  # the warning wraps
    assert "SN Ia classified reliably only from S/N 1 per 100 A in simulations" in joined
    for given in (["Ia"], ["SLSN"]):  # one class allowed: given, so not warned of
        found = model.classify(batch["a_masked_block"], classes=given)
        assert not {"below_working_snr", "no_working_snr"} & set(found.warning_codes)
    model.classify_many({"faint": batch["a_masked_block"]}, tmp_path / "results.parquet")
    (row,) = pq.read_table(tmp_path / "results.parquet").to_pylist()
    assert row["warnings"] == faint.warnings and "below_working_snr" in row["warning_codes"]
    monkeypatch.undo()
    bright = model.classify(batch["sn_ia"])  # IIP at S/N 6.4, above its 2
    assert bright.top_class == "IIP" and not {"below_working_snr", "no_working_snr"} & set(bright.warning_codes)
    rare = model.classify(batch["sn_ia"], classes=["SLSN", "TDE"])
    assert f"{rare.top_class}: no S/N at which it was shown to be classified reliably in simulations" in rare.warnings
    assert "no_working_snr" in rare.warning_codes and "below_working_snr" not in rare.warning_codes
    drop = {"package.json": lambda info: {key: value for key, value in info.items() if key != "working_snr"}}
    bare = strider.load_model(write_directory(tmp_path / "bare", _read_files(ARCHIVE), **drop))
    assert bare.working_snr == {}
    for found in (bare.classify(batch["a_masked_block"]), bare.classify(batch["sn_ia"], classes=["SLSN", "TDE"])):
        assert not {"below_working_snr", "no_working_snr"} & set(found.warning_codes)


def test_the_working_s_n_is_reached_at_equality_and_each_class_keeps_its_own_values(model, tmp_path):
    from strider.package import _read_files
    from strider.tests.synthetic_package import WORKING_SNR

    example = strider.load_example()
    plain = model.classify(example)  # IIP at S/N 6.4
    snr = plain.snr_per_100A

    def changed(folder, config=None, **working):
        changes = {"package.json": lambda info: info | {"working_snr": WORKING_SNR | working}}
        if config is not None:
            changes["model_config.json"] = config
        return strider.load_model(write_directory(tmp_path / folder, _read_files(ARCHIVE), **changes))

    assert (
        plain.top_class == "IIP"
        and "below_working_snr" not in changed("equal", IIP=snr).classify(example).warning_codes
    )
    assert "below_working_snr" in changed("above", IIP=float(np.nextafter(snr, np.inf))).classify(example).warning_codes
    no_edge = lambda config: config | {"fit": config["fit"] | {"no_edge": ["IIL"]}}  # noqa: E731
    named = changed("named", no_edge, IIL=50.0, IIb=0.0, IIn=None)  # the three whose names were once rotated
    assert named.joint_fit.no_edge == (CLASSES.index("IIL"),) and (
        named.working_snr["IIL"],
        named.working_snr["IIn"],
    ) == (50.0, None)
    expected = {
        "IIL": ["IIL classified reliably only from S/N 50 per 100 Å in simulations"],
        "IIb": [],
        "IIn": ["IIn: no S/N at which it was shown to be classified reliably in simulations"],
    }
    for name, warned in expected.items():
        found = named.classify(example, classes=[name, "TDE"], class_prior={name: 1000.0, "TDE": 1.0})
        assert found.top_class == name and [w for w in found.warnings if "S/N" in w] == warned, name


def test_the_classes_the_package_lists_without_an_edge_change_only_their_own_light_curve_score(tmp_path):
    from strider.tests import synthetic_package

    iip = CLASSES.index("IIP")
    library = synthetic_package.fit_templates()
    keep = (library["cls"] != iip) | (library["bin"] <= 4)  # IIP's templates up to +20 days only
    library = {
        key: value[keep] if key in ("cls", "template", "bin", "rest") else value for key, value in library.items()
    }
    files = package_files() | {"fit_templates.npz": synthetic_package._npz_bytes(library)}
    listed = {"model_config.json": lambda config: config | {"fit": config["fit"] | {"no_edge": ["IIP"]}}}
    plain = strider.load_model(write_directory(tmp_path / "plain", files))
    edged = strider.load_model(write_directory(tmp_path / "listed", files, **listed))
    assert plain.joint_fit.no_edge == () and edged.joint_fit.no_edge == (iip,)
    found = rows(*lists(strider.load_example()))
    before, after = (model._evaluate(found)["fit"].log_ratio for model in (plain, edged))
    others = np.arange(len(CLASSES)) != iip
    np.testing.assert_array_equal(after[0], before[0])
    np.testing.assert_array_equal(after[1, others], before[1, others])
    assert not np.array_equal(after[1, iip], before[1, iip])
    result = edged.classify(strider.load_example(), classes=["IIP"])  # its derived outputs read the same templates
    assert result.derived_class == "IIP" and result.peak_mjd is not None and result.match_quality in ("good", "poor")


def test_a_main_redshift_below_the_top_class_s_training_range_is_warned_of(model):
    transient = strider.load_example()
    start = model.training_start[CLASSES.index("IIP")]
    low = model.classify(transient, classes=["IIP"], redshift_range=(0.1, 0.4))
    assert low.redshift < start and "below_training_range" in low.warning_codes
    assert f"z below the IIP training range (z ≥ {start:.2f})" in low.warnings
    assert f"z below the IIP training range (z >= {start:.2f})" in low.summary()  # plain ASCII
    high = model.classify(transient, classes=["IIP"], redshift_range=(0.6, 1.5))
    assert "below_training_range" not in high.warning_codes
    ia = model.classify(transient, classes=["Ia"], redshift_range=(0.1, 0.4))
    assert "below_training_range" not in ia.warning_codes  # SN Ia trained from z 0


def test_a_class_left_out_keeps_its_redshift_posterior_and_one_without_any_has_none(model):
    """KN has no training transients below z 1."""
    result = model.classify(strider.load_example(), classes=["Ia", "IIP"], redshift_range=(0.0, 0.8))
    by_class = dict(zip(model.classes, result.class_redshift_posterior))
    assert result.class_probabilities["Ib"] == 0.0 and by_class["Ib"].sum() == pytest.approx(1.0)
    assert np.isnan(by_class["KN"]).all() and np.isnan(result.class_redshifts["KN"])


def test_the_redshift_given_a_class_is_its_own_posterior(model):
    result = model.classify(strider.load_example())
    conditional = result.class_redshift_posterior
    np.testing.assert_allclose(conditional.sum(axis=1), 1.0, rtol=1e-12)
    np.testing.assert_allclose(
        np.array(list(result.class_probabilities.values())) @ conditional,
        result.redshift_posterior,
        rtol=1e-9,
        atol=1e-15,
    )
    ia = result.redshift_given("Ia")
    assert np.array_equal(ia.redshift_posterior, conditional[0])
    low, high = posterior.central_interval(result.redshift_grid, ia.redshift_posterior)
    assert (ia.redshift_err_high, ia.redshift_err_low) == pytest.approx((high - ia.redshift, ia.redshift - low))
    with pytest.raises(ValueError, match="unknown class 'Ib/c'"):
        result.redshift_given("Ib/c")


def test_priors_given_by_the_user(model):
    transient = strider.load_example()
    base = model.classify(transient)
    assert model.classify(transient, classes=model.classes).class_probabilities == base.class_probabilities
    open_ended = model.classify(transient, redshift_range=(-np.inf, np.inf))
    assert np.array_equal(open_ended.redshift_posterior, base.redshift_posterior)
    assert open_ended.redshift_range == (0.0, 3.0)  # an open end is the grid's, never infinite

    kept = model.classify(transient, classes=["Ia", "Iax", "91bg"])
    shares = np.array([base.class_probabilities[name] for name in ("Ia", "Iax", "91bg")])
    np.testing.assert_allclose(
        [kept.class_probabilities[name] for name in ("Ia", "Iax", "91bg")], shares / shares.sum(), rtol=1e-12
    )
    assert sum(value for name, value in kept.class_probabilities.items() if name not in ("Ia", "Iax", "91bg")) == 0
    assert kept.closest_match[0] in ("Ia", "Iax", "91bg") and kept.runner_up_class in ("Ia", "Iax", "91bg")

    weights = dict.fromkeys(model.classes, 1.0)
    equal = model.classify(transient, class_prior=weights)
    np.testing.assert_allclose(
        list(equal.class_probabilities.values()), list(base.equal_prior_probabilities.values()), rtol=1e-12
    )
    ranged = model.classify(transient, redshift_range=(0.5, 1.5))
    edges = np.concatenate([[0.0], 0.5 * (model.redshift_grid[1:] + model.redshift_grid[:-1]), [3.0]])
    assert ranged.redshift_posterior[(edges[1:] <= 0.5) | (edges[:-1] >= 1.5)].sum() == 0.0
    assert 0.5 <= ranged.redshift <= 1.5 and 0.5 <= ranged.closest_match[1] <= 1.5
    density = np.exp(-0.5 * ((model.redshift_grid - 1.0) / 0.2) ** 2)
    expected = base.redshift_posterior * density
    np.testing.assert_allclose(
        model.classify(transient, redshift_prior=density).redshift_posterior,
        expected / expected.sum(),
        rtol=1e-9,
        atol=1e-15,
    )

    for priors, message in [
        ({"classes": ["Ia", "Iz"]}, "must be some of this model's classes: Ia, 91bg"),
        ({"class_prior": {"Ia": 0.9}}, "class_prior must give a value for each class allowed"),
        ({"classes": ["Ia"], "class_prior": {"Ia": 0.0}}, "with some above 0"),
        ({"redshift_range": (1.5, 0.5)}, "lowest first"),
        ({"redshift_range": (5.0, 6.0)}, "outside the model's redshifts, 0 to 3"),
        ({"redshift_prior": np.ones(3)}, f"at each of the {len(model.redshift_grid)} redshifts"),
    ]:
        with pytest.raises(ValueError, match=message):
            model.classify(transient, **priors)
    with pytest.raises(ValueError, match="must be some of this model's classes"):
        model.classify_many({"one": transient}, classes=["Iz"])
    batch = model.classify_many({"one": transient}, classes=["Ia", "Iax", "91bg"])
    assert batch["one"].class_probabilities == kept.class_probabilities


def test_the_test_model_is_named(model):
    assert strider.load_model("test").fingerprint == model.fingerprint


def test_classify_many_refuses_two_outputs_in_one_file(model, tmp_path):
    same = tmp_path / "out.json"
    with pytest.raises(ValueError, match="different files"):
        model.classify_many(read_spectra(EXAMPLE), same, probability_maps=same)
    assert not same.exists()


def test_a_killed_batch_keeps_its_parquet_rows_and_a_finished_one_joins_them(model, tmp_path):
    from strider.io import ResultsFile

    objects = read_spectra(EXAMPLE)
    results = model.classify_many(objects, keep=True)
    path = tmp_path / "out.parquet"
    writer = ResultsFile(path, model)
    for key, result in results.items():
        writer.write({key: result})  # a batch killed now has no close(): its rows are in the parts
    assert pq.read_table(path.with_name("out.parquet.parts")).num_rows == len(objects)
    writer.close()
    assert pq.read_table(path).column("object_id").to_pylist() == list(objects)
    assert not path.with_name("out.parquet.parts").exists()


def test_keep_false_returns_only_the_failures(model, tmp_path):
    results = model.classify_many(read_spectra(EXAMPLE), tmp_path / "out.csv", keep=False)
    assert all(isinstance(result, str) for result in results.values())


def test_a_package_file_can_be_pinned_by_its_sha256(tmp_path):
    import hashlib as h

    digest = h.sha256(ARCHIVE.read_bytes()).hexdigest()
    assert strider.load_model(ARCHIVE, sha256=digest).files_sha256
    with pytest.raises(ValueError, match="not the"):
        strider.load_model(ARCHIVE, sha256="0" * 64)


@pytest.mark.parametrize("bounds", [(0.5, 0.52), (0.3, 0.6), (1.0, 1.003)])
def test_a_redshift_range_keeps_every_redshift_summary_inside_it(model, bounds):
    result = model.classify(strider.load_example(), redshift_range=bounds)
    low, high = bounds
    ia = result.redshift_given("Ia")
    values = [z for found in (result, ia) for z in (found.redshift, *_ends(found))]
    values += [*(z for z, _ in result.redshift_peaks), result.closest_match[1]]
    assert all(low - 1e-12 <= v <= high + 1e-12 for v in values if np.isfinite(v)), (bounds, values)
    assert result.redshift_range == bounds


def _ends(found):
    """The ends of a redshift's central 68% interval, from its errors."""
    return found.redshift - found.redshift_err_low, found.redshift + found.redshift_err_high


def test_without_a_range_the_summaries_are_unchanged(model):
    result = model.classify(strider.load_example())
    grid, mass = result.redshift_grid, result.redshift_posterior
    assert result.redshift_range is None
    assert _ends(result) == pytest.approx(posterior.central_interval(grid, mass, 0.68))


def test_a_class_restriction_keeps_its_redshift_interval_where_it_has_probability(model):
    result = model.classify(strider.load_example(), classes=["IIP"])
    grid, mass = result.redshift_grid, result.redshift_posterior
    support = grid[mass > 0]
    low, high = _ends(result)
    assert support.min() - 0.01 <= low <= high <= support.max() + 0.01


def test_the_first_spectra_follow_the_order_of_spectra_on_one_date(model):
    transient = read_spectra(EXAMPLE)["sn_ia"]
    spectra = list(transient.spectra)
    spectra[4] = replace(spectra[4], mjd=spectra[3].mjd)
    shuffled = replace(transient, spectra=[spectra[4], *spectra[:4], *spectra[5:]])
    full = model.classify(shuffled)
    first = model.classify_first(shuffled, steps=[4, 5, 11])
    assert first[11].class_probabilities == full.class_probabilities and first[11].spectra_used == full.spectra_used
    assert first[5].spectra_used == full.spectra_used[:5] and first[4].spectra_used == full.spectra_used[:4]
    part = model.classify(replace(shuffled, spectra=[shuffled.spectra[i] for i in full.spectra_used[:5]]))
    assert first[5].class_probabilities == part.class_probabilities


def test_spectra_chosen_from_more_keep_their_positions_in_the_input(model):
    transient = strider.load_example()
    dates = sorted(spectrum.mjd for spectrum in transient.spectra)
    chosen = strider.select(transient, start=dates[3])
    result = model.classify(chosen)
    assert result.spectra_used == list(range(3, 11)) and result.selection == chosen.selection
    assert result.class_probabilities == model.classify(replace(chosen, selection=None)).class_probabilities
    steps = model.classify_first(chosen, steps=[2, 8])
    assert steps[2].spectra_used == [3, 4] and steps[8].spectra_used == result.spectra_used
    assert steps[2].selection == chosen.selection
    capped = model.classify(chosen, max_spectra=2)
    assert capped.spectra_used == [3, 4] and list(capped.spectra_dropped) == list(range(5, 11))


def test_the_first_spectra_check_priors_before_the_spectra(model):
    unusable = Transient([Spectrum(np.geomspace(7400, 18300, 20), np.full(20, np.nan), np.ones(20), 60000.0)])
    with pytest.raises(ValueError, match="host"):
        model.classify_first(unusable, host_redshift=0.5)


def test_a_batch_takes_transients_one_at_a_time_and_keeps_the_input_order(model, tmp_path):
    from strider.io import iter_spectra

    objects = read_spectra(EXAMPLE)
    alone = model.classify_many(objects)
    assert model.classify_many(iter_spectra(EXAMPLE)).keys() == alone.keys()
    pairs = [("unreadable", "ValueError: a spectrum has no finite mjd"), *reversed(objects.items())]
    for workers in (1, 2):
        found = model.classify_many(iter(pairs), tmp_path / f"{workers}.parquet", workers=workers)
        assert list(found) == [key for key, _ in pairs] and found["unreadable"] == pairs[0][1]
        for key in objects:
            assert found[key].p_ia == pytest.approx(alone[key].p_ia, abs=1e-6)
        by_id = {row["object_id"]: row for row in pq.read_table(tmp_path / f"{workers}.parquet").to_pylist()}
        assert by_id.keys() == found.keys() and by_id["unreadable"]["status"] == "failed"
        assert by_id["unreadable"]["input_fingerprint"] is None and by_id["unreadable"]["seconds"] is None
    with pytest.raises(ValueError, match="two transients have the id 'sn_ia'; give each a distinct id"):
        model.classify_many(iter([*objects.items(), ("sn_ia", objects["sn_ia"])]))


def test_max_spectra_uses_the_first_spectra_in_time_order_and_says_which_were_left(model, tmp_path):
    from strider.runs import read_record

    objects = read_spectra(EXAMPLE)
    transient = objects["sn_ia"]
    capped = model.classify(transient, max_spectra=3)
    first = model.classify_first(transient, steps=[3])[3]
    assert capped.class_probabilities == first.class_probabilities and capped.spectra_used == first.spectra_used
    assert len(capped.spectra_used) == 3 and len(capped.spectra_dropped) == 8
    assert set(capped.spectra_dropped.values()) == {"after the first 3 spectra (--max-spectra)"}
    assert sorted([*capped.spectra_used, *capped.spectra_dropped]) == list(range(11))
    assert capped.spectrum_mjd == [transient.spectra[i].mjd for i in capped.spectra_used]
    every = model.classify(transient)
    assert model.classify(transient, max_spectra=11).class_probabilities == every.class_probabilities
    alone = {key: model.classify(t, max_spectra=1) for key, t in objects.items()}
    for workers in (1, 2):
        many = model.classify_many(objects, workers=workers, max_spectra=1)
        for key, result in alone.items():
            assert many[key].p_ia == pytest.approx(result.p_ia, abs=1e-6)
            assert many[key].spectra_used == result.spectra_used
    for wrong in (0, 2.5, "3"):
        with pytest.raises(ValueError, match="max_spectra must be a whole number of at least 1"):
            model.classify(transient, max_spectra=wrong)
    model.classify_many(objects, tmp_path / "out.parquet", max_spectra=2)
    assert read_record(tmp_path / "out.parquet")["settings"]["max_spectra"] == 2


def test_the_command_line_classifies_the_example_file(model, tmp_path, monkeypatch, capsys):
    from strider import registry, terminal
    from strider.cli import main

    monkeypatch.setattr(registry, "fetch", lambda name=None: ARCHIVE)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "my_transient.csv").write_bytes((files("strider") / "data" / "example.csv").read_bytes())
    main(["classify", "my_transient.csv"])
    expected = terminal.report(model.classify(strider.load_example()), "my_transient", terminal.Style(sys.stdout))
    assert capsys.readouterr().out.splitlines() == expected.splitlines()


def own_cell(model, result):
    """The grid redshift nearest the top class's own redshift."""
    return int(np.argmin(np.abs(model.redshift_grid - result.class_redshifts[result.top_class])))


def test_the_derived_outputs_are_read_at_the_top_class_s_own_redshift(model, monkeypatch):
    transient = strider.load_example()
    result = model.classify(transient)
    top, cell = CLASSES.index(result.top_class), own_cell(model, result)
    found = rows(*lists(transient))
    fit = model.joint_fit.fit(found.mjd, found.flux, found.error)
    prepared = model.joint_fit.prepare(found.mjd, found.flux, found.error)
    expected, failures = model.derived(prepared, found.mjd, top, cell, fit.exposure, found.snr_per_100A)
    assert not failures
    assert result.derived_class == result.top_class and result.derived_redshift == model.redshift_grid[cell]
    assert {name: getattr(result, name) for name in expected.fields()} == expected.fields()
    assert len(result.phase) == len(result.spectra_used) and result.peak_mjd is not None
    for flag, raised in expected.flags.items():
        assert result.flags[flag] == raised and (flag in result.warning_codes) == raised

    def refuse(*args):
        raise ValueError("no row is usable (faked)")

    monkeypatch.setattr(model.joint_fit, "fit", refuse)
    with pytest.warns(UserWarning):
        alone = model.classify(transient)
    assert alone.derived_class is None and alone.peak_mjd is None and alone.phase is None
    assert alone.match_quality == "not assessed: joint fit failed"


def test_a_broad_posterior_s_derived_outputs_are_read_at_the_top_class_s_own_redshift_not_its_widest_cell(model):
    """Cells widen with z, so a broad posterior's highest cell can lie far from its main peak; the report and each
    step of the build-up read the peak."""
    transient = read_spectra(EXAMPLE)["a_masked_block"]
    result = model.classify(transient)
    top, cell = CLASSES.index(result.top_class), own_cell(model, result)
    edges = posterior._cell_edges(model.redshift_grid)
    assert edges[cell] <= result.class_redshifts[result.top_class] <= edges[cell + 1]
    assert cell != int(np.nanargmax(result.class_redshift_posterior[top]))  # the cell the outputs were read at before
    assert result.derived_redshift == model.redshift_grid[cell] and result.peak_mjd is not None
    assert f"Report: {_name(result.top_class)} at z {model.redshift_grid[cell]:.2f}" in result.report()
    for step in model.classify_first(transient, steps="all").values():
        assert step.derived_redshift == model.redshift_grid[own_cell(model, step)]


def test_a_derived_output_that_fails_is_not_measured_and_the_class_and_redshift_stand(model, monkeypatch):
    transient = strider.load_example()
    plain = model.classify(transient)

    def broken(*args):
        raise ValueError("not today (faked)")

    monkeypatch.setattr(model.derived, "match_quality", broken)
    monkeypatch.setattr(model.derived, "noise_scale", broken)
    with pytest.warns(UserWarning, match=r"the error scale could not be measured \(ValueError: not today"):
        found = model.classify(transient)
    assert found.class_probabilities == plain.class_probabilities and found.redshift == plain.redshift
    assert found.peak_mjd == plain.peak_mjd and found.closest_templates == plain.closest_templates
    assert found.match_quality == "not assessed: error" and found.error_scale is None
    assert found.derived_failures == {
        "match quality": "ValueError: not today (faked)",
        "error scale": "ValueError: not today (faked)",
    }
    assert (
        found.flags["derived_failed"] and "derived_failed" in found.warning_codes and not plain.flags["derived_failed"]
    )
    assert "not measured after an error: match quality, error scale" in " ".join(found.report().split())
    json.dumps(found.to_dict(), allow_nan=False)
    monkeypatch.undo()

    monkeypatch.setattr(model.joint_fit, "key_scans", broken)  # what the peak date, templates and match read
    with pytest.warns(UserWarning, match="the peak date could not be measured"):
        scanned = model.classify(transient)
    assert scanned.class_probabilities == plain.class_probabilities and scanned.peak_mjd is None
    assert scanned.closest_templates == [] and scanned.match_quality == "not assessed: error"
    assert list(scanned.derived_failures)[:3] == ["peak date", "closest templates", "match quality"]


def test_where_few_classes_are_trained_the_confidence_is_not_assessed(model, monkeypatch, tmp_path):
    """As below z 0.5 in the released model, where only SN Ia, Iax and KN have training transients."""
    transient = strider.load_example()
    plain = model.classify(transient)
    summarise = posterior.summarise

    def few(*args, **kwargs):
        found = summarise(*args, **kwargs)
        return found | {"trained_here": np.isin(CLASSES, ["Ia", "Iax", "KN"]), "flags": {"few_classes_trained": True}}

    monkeypatch.setattr(posterior, "summarise", few)
    result = model.classify(transient)
    assert plain.class_confidence != "not assessed" and plain.group_confidence != "not assessed"
    assert result.class_confidence == result.group_confidence == "not assessed"
    assert result.confidence_gap == plain.confidence_gap and result.runner_up_class == plain.runner_up_class
    line = "  Confidence     Not assessed    few classes trained at this redshift"
    assert result.summary().splitlines()[5] == line and result.report().splitlines()[5] == line
    note = "  Notes          only SN Ia, Iax, KN trained here; P(Ia) compares these only"
    assert note in result.summary().splitlines() and "few_classes_trained" in result.warning_codes
    found = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert found["class_confidence"] == found["group_confidence"] == "not assessed"
    assert found["flags"]["few_classes_trained"] and "few_classes_trained" in found["warning_codes"]
    model.classify_many({"near": transient}, tmp_path / "results.parquet")
    (row,) = pq.read_table(tmp_path / "results.parquet").to_pylist()
    assert row["class_confidence"] == row["group_confidence"] == "not assessed"
    assert row["few_classes_trained"] and "few_classes_trained" in row["warning_codes"]


def test_a_second_redshift_peak_is_warned_of_with_its_probability(model, monkeypatch):
    monkeypatch.setattr(posterior, "redshift_peaks", lambda *args, **kwargs: [(0.5, 0.7), (1.8, 0.2)])
    result = model.classify(read_spectra(EXAMPLE)["sn_ia"])
    assert "second redshift near z 1.80 (20%)" in result.warnings and "second_redshift" in result.warning_codes


def test_spectra_holding_too_few_rows_have_low_coverage_even_when_the_fit_fails(model, monkeypatch):
    transient = read_spectra(EXAMPLE)["sn_ia"]
    blanked = []
    for spectrum in transient.spectra:
        keep = spectrum.wavelength < 15000.0  # about a fifth of the bins lost
        blanked.append(replace(spectrum, flux=np.where(keep, spectrum.flux, np.nan)))
    blanked = replace(transient, spectra=blanked)
    result = model.classify(blanked)
    assert result.flags["low_coverage"] and "low_coverage" in result.warning_codes

    def fails(*args, **kwargs):
        raise ValueError("no row is usable (faked)")

    monkeypatch.setattr(model.joint_fit, "fit", fails)
    with pytest.warns(UserWarning, match="joint spectral fit could not be used"):
        failed = model.classify(blanked)
    assert failed.flags["fit_failed"] and failed.flags["low_coverage"] and failed.error_scale is None


def test_a_peak_date_far_from_every_spectrum_is_refused_and_the_first_spectra_take_one():
    model = strider.load_model(ARCHIVE)
    transient = strider.load_example()
    jd = transient.spectra[0].mjd + 2400000.5
    with pytest.raises(ValueError, match="looks like a JD, not an MJD; give MJD = JD − 2400000.5, here 61929.4881"):
        model.classify(transient, peak_mjd=jd, peak_mjd_error=3.0)
    with pytest.raises(ValueError, match="more than 365 days from every spectrum"):
        model.classify(transient, peak_mjd=transient.spectra[0].mjd - 1000.0, peak_mjd_error=3.0)
    needed = "peak_mjd needs its peak_mjd_error. Give the peak date's error"
    for call in (model.classify, model.classify_first):
        with pytest.raises(ValueError, match=needed):
            call(transient, peak_mjd=transient.spectra[0].mjd)
    with pytest.raises(ValueError, match=needed):
        model.classify_many({"one": transient}, peak_mjd=transient.spectra[0].mjd)
    with pytest.raises(ValueError, match="the redshift range from 9 up is outside the model's redshifts, 0 to 3"):
        model.classify(transient, redshift_range=(9.0, np.inf))
    for bad in ("61950", True):
        with pytest.raises(ValueError, match="peak-date prior"):
            model.classify(transient, peak_mjd=bad, peak_mjd_error=3.0)
    peak = model.classify(transient).peak_mjd
    first = model.classify_first(transient, steps=[2], peak_mjd=peak + 15, peak_mjd_error=1.0, peak_mjd_wrong=0.0)
    assert first[2].peak_mjd != model.classify_first(transient, steps=[2])[2].peak_mjd


def test_a_batch_logs_each_warning_with_its_transient_s_name(model, monkeypatch, caplog):
    def refuse(*args, **kwargs):
        raise ValueError("no row is usable (faked)")

    monkeypatch.setattr(model.joint_fit, "fit", refuse)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # none reaches the caller as a warning
        with caplog.at_level(logging.WARNING, logger="strider"):
            model.classify_many({"sn1": strider.load_example()})
    assert any(r.getMessage().startswith("sn1: the joint spectral fit could not be used") for r in caplog.records)


def test_figure_names_differ_where_file_names_ignore_case():
    from strider.model import figure_name

    assert figure_name("sn1") == "sn1.png" and figure_name("SN1").lower() != figure_name("sn1").lower()
    assert figure_name("a/b") != figure_name("a_b")


def test_the_parts_are_built_when_first_used_so_a_batch_s_main_process_holds_none():
    model = strider.load_model(ARCHIVE)
    assert not {"joint_fit", "time_series", "derived"} & set(vars(model))
    model.classify_many({"sn_ia": strider.load_example()}, workers=2)
    assert not {"joint_fit", "time_series", "derived"} & set(vars(model))
    model.classify(strider.load_example())
    assert {"joint_fit", "time_series", "derived"} <= set(vars(model))


def test_what_was_given_besides_the_spectra_is_kept_and_said(model):
    transient = strider.load_example()
    peak = model.classify(transient).peak_mjd
    result = model.classify(
        transient,
        classes=["Ia", "IIP"],
        host_redshift=0.5,
        host_redshift_error=0.05,
        peak_mjd=peak,
        peak_mjd_error=3.0,
        max_spectra=5,
    )
    assert result.given == {
        "classes": ["Ia", "IIP"],
        "host_redshift": (0.5, 0.05),
        "peak_mjd": (peak, 3.0),
        "max_spectra": 5,
    }
    text = " ".join(result.summary().split())  # the Given line may wrap
    given = f"Given classes SN Ia, IIP; host z 0.500 (+/- 0.050); peak date MJD {peak:.1f} (+/- 3.0 days); first 5"
    assert given in text
    assert model.classify(transient).given == {}
    below = model.classify(transient, redshift_range=(-np.inf, 0.3))
    assert below.given == {"redshift_range": (None, 0.3)} and "Given          z <= 0.3" in below.summary()
    wrong = model.classify(transient, host_redshift=2.9, host_redshift_error=0.01)
    assert "host redshift 2.900 overruled by the spectra" in wrong.summary()
    assert wrong.flags["host_redshift_overruled"] and "host_redshift_overruled" in wrong.warning_codes
    assert not result.flags["host_redshift_overruled"]
