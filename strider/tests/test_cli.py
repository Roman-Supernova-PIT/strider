import json
import signal
import sys

import pytest

from strider import cli, registry
from strider.cli import main
from strider.tests.report_cases import CASES, Model, result
from strider.tests.synthetic_package import ARCHIVE


@pytest.fixture
def stand_in(monkeypatch):
    """The stand-in model, which ``strider`` loads whatever model is named."""
    model = Model()
    monkeypatch.setattr(cli, "load", lambda name, device="cpu": model)
    monkeypatch.setattr(cli, "package_classes", lambda name: list(model.classes))
    return model


@pytest.mark.parametrize("argv", [[], ["classify"], ["models"], ["check"]])
def test_help(argv, capsys):
    with pytest.raises(SystemExit) as excinfo:
        main([*argv, "--help"])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert "usage: strider" in out
    if not argv:  # rerun works, but is not listed
        assert "{classify,merge,info,models,check}" in out and "rerun" not in out
    if argv == ["classify"]:
        assert "each on one CPU core (each worker needs about 7 GB of memory); with GPUs, use one run per GPU" in (
            " ".join(out.split())
        )


def test_models(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("STRIDER_MODEL_DIR", str(tmp_path))
    main(["models"])
    assert "strider-15class" in capsys.readouterr().out
    import hashlib

    (tmp_path / "m-1.0.tar.gz").write_bytes(b"a package")
    sha256 = hashlib.sha256(b"a package").hexdigest()
    monkeypatch.setitem(registry.MODELS, "m", {"url": "https://example.org/m-1.0.tar.gz", "sha256": sha256, "size": 9})
    monkeypatch.setitem(
        registry.MODELS, "n", {"url": "https://example.org/n-1.0.tar.gz", "sha256": sha256, "size": 2.4e8}
    )
    main(["models"])
    out = capsys.readouterr().out
    assert "m  cached" in out and "n  not downloaded (240 MB)" in out
    (tmp_path / "m-1.0.tar.gz").write_bytes(b"another release's package, under the same name")
    main(["models"])
    assert "m  not downloaded" in capsys.readouterr().out  # cached only when it is the release named


@pytest.mark.parametrize(
    "model, message",
    [("./no/such/package.tar.gz", "no model package at"), ("no-such-model", "unknown model 'no-such-model'")],
)
def test_a_missing_model_is_a_short_error(model, message):
    pytest.importorskip("torch")
    with pytest.raises(SystemExit, match=message):
        main(["check", "--model", model])


def test_check_prints_versions_and_timing_and_compares_the_stored_results(stand_in, monkeypatch, tmp_path, capsys):
    pytest.importorskip("torch")
    changed = tmp_path / "expected.json"
    changed.write_text("{}")
    monkeypatch.setattr(cli, "EXPECTED", changed)
    main(["check"])
    out = capsys.readouterr().out
    assert "PyTorch" in out and "s per transient" in out and "only the timing is checked" in out
    assert f"{stand_in.name} ({stand_in.fingerprint[:12]}) on CPU: " in out
    stored = cli.example_results(stand_in.classify_many(cli.read_spectra(cli.EXAMPLE)))
    assert set(stored["sn_ia"]) >= {"snr_per_100A", "peak_mjd", "flags", "class_probabilities"}
    changed.write_text(json.dumps({stand_in.fingerprint: {"model": stand_in.name} | stored}))
    main(["check"])
    assert "The example matches the expected results." in capsys.readouterr().out
    stored["sn_ia"]["peak_mjd"][0] += 0.01
    changed.write_text(json.dumps({stand_in.fingerprint: {"model": stand_in.name} | stored}))
    with pytest.raises(SystemExit) as excinfo:
        main(["check"])
    assert excinfo.value.code == 1 and "sn_ia: peak_mjd" in capsys.readouterr().out
    del stored["sn_ia"]["peak_mjd"]
    changed.write_text(json.dumps({stand_in.fingerprint: {"model": stand_in.name} | stored}))
    with pytest.raises(SystemExit) as excinfo:
        main(["check"])
    assert excinfo.value.code == 1 and "sn_ia: no stored peak_mjd" in capsys.readouterr().out


def test_people_read_the_model_by_the_name_it_loads_by_and_results_keep_its_package(
    stand_in, monkeypatch, tmp_path, capsys
):
    pytest.importorskip("torch")
    from strider import __version__, terminal
    from strider.runs import read_record

    released = {"url": "https://example.org/strider-test-1.0.tar.gz", "sha256": "0" * 64, "size": 1}
    monkeypatch.setitem(registry.MODELS, "strider-test", released)
    assert stand_in.name == "strider-test-1.0" and registry.name_of(stand_in.name) == "strider-test"
    main(["check"])
    assert f"\nstrider-test ({stand_in.fingerprint[:12]}) on CPU: " in capsys.readouterr().out
    monkeypatch.setattr(terminal, "interactive", lambda: True)
    output = tmp_path / "out.parquet"
    main(["classify", str(cli.EXAMPLE), "-o", str(output)])
    assert capsys.readouterr().err.startswith(f"STRIDER {__version__}, strider-test, CPU\n")  # the banner
    pq = pytest.importorskip("pyarrow.parquet")
    assert set(pq.read_table(output).column("model").to_pylist()) == {"strider-test-1.0"}
    assert read_record(output)["settings"]["model"] == "strider-test-1.0"
    main(["info", str(output)])
    assert capsys.readouterr().out.startswith(f"Complete run of strider-test ({stand_in.fingerprint[:12]}) by STRIDER ")
    main(["info", str(output), "--json"])
    assert json.loads(capsys.readouterr().out)["settings"]["model"] == "strider-test-1.0"  # the package, as stored


def test_check_passes_on_the_bundled_test_model(capsys):
    main(["check", "--model", str(ARCHIVE)])
    assert "The example matches the expected results." in capsys.readouterr().out


def test_check_runs_on_the_device_given_and_refuses_one_the_machine_lacks(stand_in, monkeypatch, capsys):
    pytest.importorskip("torch")
    devices = []
    monkeypatch.setattr(cli, "load", lambda name, device="cpu": devices.append(device) or stand_in)
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: False)
    with pytest.raises(SystemExit, match="--device mps needs a Mac's GPU, and PyTorch finds none here"):
        main(["check", "--device", "mps"])
    with pytest.raises(SystemExit) as excinfo:
        main(["check", "--device", "cuda:1"])
    assert (
        excinfo.value.code == 2 and "not 'cuda:1'; to choose a GPU, set CUDA_VISIBLE_DEVICES" in capsys.readouterr().err
    )
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: True)
    main(["check", "--device", "mps"])
    assert devices == ["mps"] and f"({stand_in.fingerprint[:12]}) on Mac GPU: " in capsys.readouterr().out


def test_classify_writes_one_row_per_object(tmp_path, capsys):
    pq = pytest.importorskip("pyarrow.parquet")
    pytest.importorskip("torch")
    output = tmp_path / "results.parquet"
    main(["classify", str(cli.EXAMPLE), "-o", str(output), "--model", str(ARCHIVE)])
    assert "Classified 3 of 3 transients" in capsys.readouterr().out
    assert pq.read_table(output).num_rows == 3 and set(pq.read_table(output).column("schema_version").to_pylist()) == {
        5
    }
    with pytest.raises(SystemExit, match="results.parquet exists already; write to another file"):
        main(["classify", str(cli.EXAMPLE), "-o", str(output), "--model", str(ARCHIVE)])
    stop = signal.signal(signal.SIGTERM, signal.SIG_DFL)  # classify set it: a scheduler's stop exits through Python
    with pytest.raises(SystemExit, match="143"):
        stop(signal.SIGTERM, None)


def test_classify_checks_its_input_and_output_first_and_fails_when_nothing_is_classified(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    pytest.importorskip("torch")
    with pytest.raises(SystemExit, match="cannot write .*nowhere"):
        main(["classify", str(cli.EXAMPLE), "-o", str(tmp_path / "nowhere" / "out.parquet"), "--model", str(ARCHIVE)])
    rows = [
        row | {"wavelength": row["wavelength"][:20], "flux": row["flux"][:20], "error": row["error"][:20], "mask": None}
        for row in pq.read_table(cli.EXAMPLE).to_pylist()
    ]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "short.parquet")
    with pytest.raises(SystemExit, match="no transient could be classified"):
        main(
            ["classify", str(tmp_path / "short.parquet"), "-o", str(tmp_path / "out.parquet"), "--model", str(ARCHIVE)]
        )
    assert pq.read_table(tmp_path / "out.parquet").num_rows == 3


def test_a_download_failure_gives_a_hint(monkeypatch, tmp_path):
    pytest.importorskip("torch")

    def offline(name=None):
        raise ConnectionError("no route to host")

    monkeypatch.setitem(registry.MODELS, "m", {"url": "", "sha256": ""})
    monkeypatch.setattr(registry, "fetch", offline)
    with pytest.raises(SystemExit, match="no route to host. Check the network connection"):
        main(["check", "--model", "m"])

    def missing(name=None):
        raise FileNotFoundError("the model file is not at https://example.org/m.tar.gz")

    monkeypatch.setattr(registry, "fetch", missing)  # a missing file is not a network problem
    with pytest.raises(SystemExit, match=r"^strider: the model file is not at https://example.org/m.tar.gz$"):
        main(["check", "--model", "m"])
    with pytest.raises(SystemExit, match=r"^strider: the model file is not at https://example.org/m.tar.gz$"):
        main(["models", "--card", "m"])


def test_models_prints_a_card(capsys):
    main(["models", "--card", str(ARCHIVE)])
    assert capsys.readouterr().out.startswith("# strider-synthetic-test (version 2.0)")


def test_classify_one_transient_prints_its_report_and_takes_the_priors(tmp_path, capsys):
    pq = pytest.importorskip("pyarrow.parquet")
    pytest.importorskip("torch")
    import strider
    from strider.io import read_transient

    csv = cli.EXAMPLE.parent / "example.csv"
    model = strider.load_model("test")
    from strider import terminal

    main(["classify", str(csv), "--model", "test"])
    result = model.classify(read_transient(csv))
    report = terminal.report(result, "example", terminal.Style(sys.stdout))
    assert capsys.readouterr().out == report + "\n"
    assert "\033[" not in report and result.report().splitlines()[1] in report  # plain
    main(
        [
            "classify",
            str(csv),
            "--model",
            "test",
            "--class",
            "sn ia,IAX",
            "--zmin",
            "0.5",
            "-o",
            str(tmp_path / "out.json"),
        ]
    )
    assert "Classified 1 of 1 transients" in capsys.readouterr().out
    found = json.loads((tmp_path / "out.json").read_text())["example"]
    expected = model.classify(read_transient(csv), classes=["Ia", "Iax"], redshift_range=(0.5, float("inf")))
    assert found["class_probabilities"] == expected.class_probabilities
    main(["classify", str(cli.EXAMPLE), "--model", "test", "-o", str(tmp_path / "out.parquet"), "--zmax", "1"])
    row = pq.read_table(tmp_path / "out.parquet").to_pylist()[0]
    assert row["redshift"] + row["redshift_err_high"] <= 1.2
    with pytest.raises(SystemExit, match="give -o a folder, or a file ending in .parquet, .csv, .json"):
        main(["classify", str(csv), "--model", "test", "-o", str(tmp_path / "out.txt")])


def test_classify_prints_each_report_and_writes_figures_and_probability_maps(tmp_path, capsys):
    pytest.importorskip("torch")
    pytest.importorskip("matplotlib")
    h5py = pytest.importorskip("h5py")
    import matplotlib

    matplotlib.use("Agg")
    main(
        [
            "classify",
            str(cli.EXAMPLE),
            "--model",
            "test",
            "--plot",
            str(tmp_path / "figures"),
            "--probability-maps",
            str(tmp_path / "evidence.h5"),
        ]
    )
    out = capsys.readouterr().out
    assert out.count("\n  Class          ") == 3 and "\n\nmasked_and_bad_pixels\n" in out
    assert out.count(f"  Figure         {tmp_path / 'figures'}/") == 3 and "Figures saved in" not in out  # on each
    assert f"Probability maps in {tmp_path / 'evidence.h5'}" in out
    assert len(list((tmp_path / "figures").glob("*.png"))) == 3
    with h5py.File(tmp_path / "evidence.h5") as found:
        assert found["log_evidence"].shape[0] == 3
    with pytest.raises(SystemExit, match="--probability-maps would overwrite the input"):
        main(["classify", str(cli.EXAMPLE), "--model", "test", "--probability-maps", str(cli.EXAMPLE)])


def test_classify_refuses_two_outputs_in_one_file(tmp_path):
    pytest.importorskip("torch")
    same = tmp_path / "out.json"
    with pytest.raises(SystemExit, match="different files"):
        main(["classify", str(cli.EXAMPLE), "-o", str(same), "--probability-maps", str(same), "--model", str(ARCHIVE)])
    assert not same.exists()


def test_classify_reads_a_table_with_its_own_column_names_and_units(tmp_path, capsys):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    pytest.importorskip("torch")
    rows = [
        {"SNID": row["object_id"], **row, "wavelength": [w / 1e4 for w in row["wavelength"]]}
        for row in pq.read_table(cli.EXAMPLE).to_pylist()
    ]
    pq.write_table(
        pa.Table.from_pylist([{k: v for k, v in row.items() if k != "object_id"} for row in rows]),
        tmp_path / "own.parquet",
    )
    main(["classify", str(cli.EXAMPLE), "-o", str(tmp_path / "plain.parquet"), "--model", str(ARCHIVE)])
    own = ["--columns", "object_id=SNID", "--wavelength-unit", "micron"]
    main(
        [
            "classify",
            str(tmp_path / "own.parquet"),
            "-o",
            str(tmp_path / "own_out.parquet"),
            "--model",
            str(ARCHIVE),
            *own,
        ]
    )
    assert "Classified 3 of 3 transients" in capsys.readouterr().out
    plain, found = (pq.read_table(tmp_path / name).to_pylist() for name in ("plain.parquet", "own_out.parquet"))
    assert [row["object_id"] for row in found] == [row["object_id"] for row in plain]
    assert [row["p_ia"] for row in found] == pytest.approx([row["p_ia"] for row in plain], abs=1e-9)
    microns = tmp_path / "microns.csv"  # one transient in microns: refused, then read with its unit
    lines = cli.EXAMPLE.with_suffix(".csv").read_text().splitlines()
    rows = [line.split(",") for line in lines[1:]]
    microns.write_text(
        "\n".join([lines[0], *(",".join([row[0], repr(float(row[1]) / 1e4), *row[2:]]) for row in rows)])
    )
    with pytest.raises(SystemExit, match="the wavelengths look like microns"):
        main(["classify", str(microns), "--model", str(ARCHIVE)])
    capsys.readouterr()
    main(["classify", str(microns), "--model", str(ARCHIVE), *own])
    in_microns = capsys.readouterr().out.splitlines()
    main(["classify", str(cli.EXAMPLE.with_suffix(".csv")), "--model", str(ARCHIVE)])
    assert in_microns[1:] == capsys.readouterr().out.splitlines()[1:]
    with pytest.raises(SystemExit, match="has no column for object_id=SNID"):
        main(["classify", str(cli.EXAMPLE), "--model", str(ARCHIVE), "--columns", "object_id=SNID"])


def test_jobs_of_one_input_resume_and_merge_on_the_command_line(tmp_path, capsys):
    pq = pytest.importorskip("pyarrow.parquet")
    pytest.importorskip("torch")
    base = ["classify", str(cli.EXAMPLE), "--model", str(ARCHIVE)]
    with pytest.raises(SystemExit, match="--job and --resume need a results file"):
        main([*base, "--job", "0/2"])
    with pytest.raises(SystemExit, match="a job K/N needs N of at least 1 and K from 0 to N - 1, not 2/2"):
        main([*base, "-o", str(tmp_path / "bad.parquet"), "--job", "2/2"])
    for k in (0, 1):
        main([*base, "-o", str(tmp_path / f"job{k}.parquet"), "--job", f"{k}/2"])
    jobs = [str(tmp_path / f"job{k}.parquet") for k in (0, 1)]
    main(["merge", *jobs, "-o", str(tmp_path / "all.parquet")])
    assert "Joined 2 files" in capsys.readouterr().out
    assert pq.read_table(tmp_path / "all.parquet").num_rows == 3
    record = json.loads(pq.read_schema(tmp_path / "all.parquet").metadata[b"strider_run"])
    assert record["input"]["path"] == str(cli.EXAMPLE.resolve()) and len(record["input"]["sha256"]) == 64
    with pytest.raises(SystemExit, match="job 1/2 is missing: add it, or join what there is with --partial"):
        main(["merge", jobs[0], "-o", str(tmp_path / "half.parquet")])


def test_info_describes_the_install_and_the_run_behind_a_results_file(stand_in, tmp_path, capsys, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setitem(CASES["dusty"], "warning_codes", ["second_redshift"])
    main(["info"])
    shown = capsys.readouterr().out
    assert shown.startswith("STRIDER ") and "Packages: numpy " in shown and "Models in " in shown
    main(["info", "--json"])
    assert set(json.loads(capsys.readouterr().out)["packages"]) >= {"numpy", "torch", "scipy", "pyarrow"}
    output = tmp_path / "out.parquet"
    main(["classify", str(cli.EXAMPLE), "-o", str(output)])
    assert "Classified 3 of 3 transients" in capsys.readouterr().out
    main(["info", str(output)])
    shown = capsys.readouterr().out.splitlines()
    assert shown[0].startswith(f"Complete run of {stand_in.name} ({stand_in.fingerprint[:12]}) by STRIDER ")
    path = str(cli.EXAMPLE.resolve())
    assert any(path in line for line in shown) and all(len(line) <= 80 or path in line for line in shown)  # whole
    first = shown.index("Transients: 3 (3 classified)")
    assert shown[first : first + 4] == [  # the stand-in gives the cases in turn
        "Transients: 3 (3 classified)",
        "SN Ia with a probability of 90% or more: 1 of 3 classified (33%)",
        "Most likely class: IIL 2, SN Ia 1",
        "Warnings and notes: second redshift 1",
    ]
    main(["info", str(output), "--json"])
    found = json.loads(capsys.readouterr().out)
    assert found["summary"]["objects"] == 3 and found["settings"]["schema_version"] == 5
    assert found["summary"]["status"] == {"ok": 3} and found["summary"]["p_ia_at_least_0.9"] == 1
    assert found["summary"]["top_class"] == {"IIL": 2, "Ia": 1}
    assert found["summary"]["warning_codes"] == {"second_redshift": 1}


def test_info_keeps_its_lines_within_80_columns_and_a_path_whole():
    path = "/a/folder with spaces/" + "deep/" * 20 + "spectra.parquet"
    assert cli.fitted(f"Input: {path} (sha256 0123456789ab)", path) == [
        "Input:",
        f"  {path}",
        "  (sha256 0123456789ab)",
    ]
    head = "Complete run of strider-15class (81fda17b9bee) by STRIDER 0.5.0, started 2026-12-07T07:44:55+00:00"
    assert cli.fitted(head + ", finished 2026-12-07T07:45:36+00:00") == [
        "Complete run of strider-15class (81fda17b9bee) by STRIDER 0.5.0, started",
        "  2026-12-07T07:44:55+00:00, finished 2026-12-07T07:45:36+00:00",
    ]


def test_info_gives_the_time_and_memory_a_run_took():
    done = {
        "objects": 40,
        "status": {"ok": 37, "failed": 1, "fit_only": 2},
        "p_ia_at_least_0.9": 12,
        "top_class": {"IIP": 20, "Ia": 15, "Ib": 4},
        "warning_codes": {"below_working_snr": 3, "peak_unreliable": 5},
        "seconds_per_object": {"measured": 40, "total": 700.0, "median": 17.2, "p90": 19.6, "max": 25.0},
        "seconds_per_spectrum": {"median": 1.1},
        "cpu_seconds": 36.0,
        "largest_memory_mb": 4630.0,
        "largest_gpu_memory_mb": 2120.0,
    }
    assert cli.summary_lines(done) == [
        "Transients: 40 (37 classified, 2 classified by the joint fit only, 1 not classified)",
        "SN Ia with a probability of 90% or more: 12 of 39 classified (31%)",
        "Most likely class: IIP 20, SN Ia 15, Ib 4",
        "Warnings and notes: peak date unreliable 5, S/N below where the class is classified reliably 3",
        "Time: 17 s per transient (median), 90% under 20 s, longest 25 s; 1.1 s per spectrum (median); 0.01 CPU hours "
        "in all",
        "Memory: at most 4.6 GB in one process (GPU: 2.1 GB)",
    ]
    earlier = {
        key: value
        for key, value in done.items()
        if key not in ("seconds_per_spectrum", "largest_gpu_memory_mb", "p_ia_at_least_0.9", "top_class")
    }
    earlier |= {"cpu_seconds": 3.0e5, "largest_memory_mb": 640.0}
    assert cli.summary_lines(earlier)[2:] == [  # a run recorded before the tally, the time per spectrum and so on
        "Time: 17 s per transient (median), 90% under 20 s, longest 25 s; 83 CPU hours in all",
        "Memory: at most 640 MB in one process",
    ]
    unmeasured = done | {"seconds_per_object": {"measured": 0, "total": None, "median": None, "p90": None, "max": None}}
    assert len(cli.summary_lines(unmeasured | {"largest_memory_mb": None})) == 4  # the tally alone


def test_in_a_terminal_a_run_ends_with_its_memory(tmp_path, monkeypatch, capsys):
    import re

    pytest.importorskip("torch")
    from strider import terminal

    monkeypatch.setattr(terminal, "interactive", lambda: True)
    main(["classify", str(cli.EXAMPLE), "--only", "sn_ia", "--model", str(ARCHIVE)])
    last = capsys.readouterr().out.splitlines()[0]
    assert re.fullmatch(r"1 transient classified in \d+ s, at most [0-9.]+ [MG]B of memory", last), last
    main(["classify", str(cli.EXAMPLE), "-o", str(tmp_path / "out.parquet"), "--model", str(ARCHIVE)])
    last = capsys.readouterr().out.splitlines()[0]
    assert re.fullmatch(
        rf"3 classified in \d+ s -> {re.escape(str(tmp_path))}/out.parquet, at most [0-9.]+ [MG]B of memory",
        last,
    )


def test_info_works_without_torch():
    import subprocess
    import sys

    code = "import sys; sys.modules['torch'] = None; import strider.cli; strider.cli.main(['info'])"
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert "Packages: numpy" in run.stdout


def test_a_saved_transient_reruns_and_says_if_its_result_differs(tmp_path, capsys):
    pytest.importorskip("torch")
    base = ["classify", str(cli.EXAMPLE), "--model", str(ARCHIVE)]
    with pytest.raises(SystemExit, match="--save-transient saves a folder for each transient: name them with --only"):
        main([*base, "--save-transient", str(tmp_path / "b")])
    with pytest.raises(SystemExit, match="has no object nowhere"):
        main([*base, "--only", "sn_ia,nowhere"])
    kept = tmp_path / "saved"
    main([*base, "--only", "sn_ia,a_masked_block", "--save-transient", str(kept)])
    assert "Saved in" in capsys.readouterr().out
    from strider.saved import saved_folder

    assert sorted(p.name.rsplit("-", 1)[0] for p in kept.iterdir()) == ["a_masked_block", "sn_ia"]
    assert {p.name for p in saved_folder(kept, "sn_ia").iterdir()} == {"spectra.parquet", "record.json", "result.json"}
    main(["rerun", str(kept), "--model", str(ARCHIVE)])
    assert capsys.readouterr().out.splitlines() == ["a_masked_block: the same", "sn_ia: the same"]
    saved = json.loads((saved_folder(kept, "sn_ia") / "result.json").read_text())
    (saved_folder(kept, "sn_ia") / "result.json").write_text(json.dumps(saved | {"p_ia": saved["p_ia"] + 0.1}))
    with pytest.raises(SystemExit, match="1 of 1 saved transients differ"):
        main(["rerun", str(saved_folder(kept, "sn_ia")), "--model", str(ARCHIVE)])
    assert "p_ia: " in capsys.readouterr().out


def test_the_example_in_each_pipeline_layout_gives_the_same_results(tmp_path, capsys):
    pq = pytest.importorskip("pyarrow.parquet")
    pytest.importorskip("torch")
    data = cli.EXAMPLE.parent
    own = ["--columns", "object_id=SNID,wavelength=lam,error=flux_error", "--wavelength-unit", "micron"]
    runs = {
        "plain": [str(cli.EXAMPLE)],
        "by_pixel": [str(data / "example_by_pixel.parquet")],
        "own_names": [str(data / "example_own_names.parquet"), *own, "--flux-density", "f_nu"],
    }
    found = {}
    for name, given in runs.items():
        main(["classify", given[0], "-o", str(tmp_path / f"{name}.parquet"), "--model", str(ARCHIVE), *given[1:]])
        assert "Classified 3 of 3 transients" in capsys.readouterr().out
        found[name] = {row["object_id"]: row for row in pq.read_table(tmp_path / f"{name}.parquet").to_pylist()}
    # the same numbers one row per pixel; converted units differ in the last bits, which float32 can round apart
    for name, tolerance in (("by_pixel", 0.0), ("own_names", 1e-5)):
        assert found[name].keys() == found["plain"].keys()
        for key, row in found["plain"].items():
            assert found[name][key]["p_ia"] == pytest.approx(row["p_ia"], abs=tolerance), (name, key)
            assert found[name][key]["redshift"] == pytest.approx(row["redshift"], abs=tolerance), (name, key)
            assert found[name][key]["top_class"] == row["top_class"], (name, key)


def used(folder):
    """The spectra a saved transient's result used, numbered from 1 in its input."""
    from strider.saved import saved_folder

    found = json.loads((saved_folder(folder, "sn_ia") / "result.json").read_text())
    return [n + 1 for n in found["spectra_used"]]


def test_spectra_chosen_by_date_keep_their_numbers_in_the_input_and_rerun_the_same(tmp_path, capsys):
    pytest.importorskip("torch")
    dates = sorted(spectrum.mjd for spectrum in cli.read_transient(cli.EXAMPLE.with_suffix(".csv")).spectra)
    kept = tmp_path / "saved"
    base = ["classify", str(cli.EXAMPLE), "--model", str(ARCHIVE), "--only", "sn_ia", "--start", str(dates[3])]
    main([*base, "--report", "--save-transient", str(kept)])
    capsys.readouterr()
    assert used(kept) == list(range(4, 12))
    main(["rerun", str(kept), "--model", str(ARCHIVE)])
    assert capsys.readouterr().out.splitlines() == ["sn_ia: the same"]


def test_the_best_spectra_by_s_n_are_chosen_after_the_dates_and_said(tmp_path, capsys):
    pytest.importorskip("torch")
    from strider.io import _snr

    transient = cli.read_transient(cli.EXAMPLE.with_suffix(".csv"))
    dates = sorted(spectrum.mjd for spectrum in transient.spectra)
    snr = [_snr(spectrum) for spectrum in transient.spectra]
    numbers = sorted(n + 1 for n in sorted(range(3, 11), key=lambda n: -snr[n])[:2])
    kept = tmp_path / "saved"
    base = ["classify", str(cli.EXAMPLE), "--model", str(ARCHIVE), "--only", "sn_ia", "--start", str(dates[3])]
    main([*base, "--best", "2", "--report", "--save-transient", str(kept)])
    lines = capsys.readouterr().out.splitlines()
    assert lines[7].startswith("  Data           2 of 11 observed spectra  over ")
    assert next(line for line in lines if line.startswith("  Given")).endswith("the 2 best spectra by S/N")
    assert used(kept) == numbers
    main(["rerun", str(kept), "--model", str(ARCHIVE)])
    assert capsys.readouterr().out.splitlines() == ["sn_ia: the same"]


def test_spectra_left_out_by_number_keep_the_others_numbers_and_rerun_the_same(tmp_path, capsys):
    pytest.importorskip("torch")
    kept = tmp_path / "saved"
    base = ["classify", str(cli.EXAMPLE), "--model", str(ARCHIVE), "--only", "sn_ia", "--drop-spectra", "1,4"]
    main([*base, "--best", "2", "--report", "--save-transient", str(kept)])
    lines = capsys.readouterr().out.splitlines()
    assert lines[7].startswith("  Data           2 of 11 observed spectra  over ")
    given = next(line for line in lines if line.startswith("  Given"))
    assert given.endswith("without spectra 1, 4; the 2 best spectra by S/N")
    assert used(kept) == [2, 3]  # the best two left, by S/N
    main(["rerun", str(kept), "--model", str(ARCHIVE)])
    assert capsys.readouterr().out.splitlines() == ["sn_ia: the same"]


def test_a_build_up_and_a_choice_that_leaves_no_spectra_rerun_the_same(tmp_path, capsys):
    pytest.importorskip("torch")
    from strider.saved import saved_folder

    base = ["classify", str(cli.EXAMPLE), "--model", str(ARCHIVE)]
    main([*base, "--only", "a_masked_block", "--accumulate", "--save-transient", str(tmp_path / "built")])
    record = json.loads((saved_folder(tmp_path / "built", "a_masked_block") / "record.json").read_text())
    assert record["settings"]["accumulate"] is True
    main([*base, "--only", "sn_ia,a_masked_block", "--start", "62600", "--save-transient", str(tmp_path / "late")])
    failed = json.loads((saved_folder(tmp_path / "late", "sn_ia") / "result.json").read_text())
    assert failed["failure"].startswith("ValueError: no spectrum was taken from MJD 62600")
    capsys.readouterr()
    main(["rerun", str(tmp_path / "built"), str(tmp_path / "late"), "--model", str(ARCHIVE)])
    assert capsys.readouterr().out.splitlines() == [
        "a_masked_block: the same",
        "a_masked_block: the same",
        "sn_ia: the same",
    ]


def test_rerun_takes_the_rounding_strider_check_allows(tmp_path, capsys):
    pytest.importorskip("torch")
    from strider.model import load_model
    from strider.saved import rerun, saved_folder

    main(["classify", str(cli.EXAMPLE), "--model", str(ARCHIVE), "--only", "sn_ia", "--save-transient", str(tmp_path)])
    folder, model = saved_folder(tmp_path, "sn_ia"), load_model(ARCHIVE)
    saved = json.loads((folder / "result.json").read_text())
    top = max(range(len(saved["redshift_posterior"])), key=saved["redshift_posterior"].__getitem__)

    def scaled(r, by):
        r["redshift_posterior"][top] *= by

    for change, same in (
        (lambda r: r.__setitem__("p_ia", r["p_ia"] + 5e-5), True),
        (lambda r: r.__setitem__("p_ia", r["p_ia"] + 5e-4), False),
        (lambda r: r.__setitem__("peak_mjd", r["peak_mjd"] + 3e-3), True),
        (lambda r: r["phase"].__setitem__(0, r["phase"][0] + 3e-3), True),
        (lambda r: r.__setitem__("peak_mjd", r["peak_mjd"] + 2e-2), False),
        (lambda r: r.__setitem__("confidence_gap", r["confidence_gap"] + 5e-4), True),
        (lambda r: scaled(r, 1 + 5e-4), True),
        (lambda r: scaled(r, 1 + 5e-3), False),
    ):
        changed = json.loads(json.dumps(saved))
        change(changed)
        (folder / "result.json").write_text(json.dumps(changed))
        assert (rerun(folder, model)[0] == []) == same, rerun(folder, model)[0]


def test_a_saved_transient_reruns_with_the_model_it_names(tmp_path, capsys):
    pytest.importorskip("torch")
    kept = tmp_path / "saved"
    base = ["classify", str(cli.EXAMPLE), "--model", registry.TEST_MODEL]
    main([*base, "--only", "sn_ia", "--save-transient", str(kept)])
    capsys.readouterr()
    main(["rerun", str(kept)])
    assert capsys.readouterr().out.splitlines() == ["sn_ia: the same"]


def test_a_transient_saved_by_0_4_0_reruns_the_same_and_says_what_was_not_compared(tmp_path, capsys):
    pytest.importorskip("torch")
    import strider
    from strider.model import load_model
    from strider.saved import CHANGED, RENAMED, rerun, saved_folder

    kept = tmp_path / "saved"
    main(
        [
            "classify",
            str(cli.EXAMPLE),
            "--model",
            str(ARCHIVE),
            "--only",
            "a_masked_block",
            "--save-transient",
            str(kept),
        ]
    )
    capsys.readouterr()
    folder = saved_folder(kept, "a_masked_block")
    record = json.loads((folder / "record.json").read_text())
    record["settings"] |= {"strider_version": "0.4.0", "schema_version": 4}
    (folder / "record.json").write_text(json.dumps(record))
    saved = json.loads((folder / "result.json").read_text())
    assert saved["group"] == "SN Ia" and saved["closest_match_group"] == "SN II"
    assert "sn_ia_x1" not in saved and "dusty" not in saved["flags"]
    # as 0.4.0 saved it: the fields under their names then, without the closest match's group, the class each
    # score prefers and the group the fit was compared with, and with the stretch, colour and dust it gave
    then = {name: value for name, value in saved.items() if name not in CHANGED[5]} | {"group": "hydrogen-rich SN II"}
    then = {old: then.pop(new) for old, new in RENAMED.items()} | then
    assert {"best_match", "next_best_class", "noise_scale"} <= set(then) and "closest_match" not in then
    assert {"network_class", "shape_class", "light_curve_class", "match_quality_group"} <= set(CHANGED[5])
    then |= {"sn_ia_x1": 0.4, "sn_ia_x1_err_high": 0.3, "sn_ia_x1_err_low": 0.3, "sn_ia_status": "measured"}
    then |= {"sn_ia_c": -0.02, "sn_ia_c_err_high": 0.04, "sn_ia_c_err_low": 0.04, "ebv_status": "not measured: SN Ia"}
    then |= {"ebv": None, "ebv_err_high": None, "ebv_err_low": None, "ebv_upper_limit": False, "p_dusty": None}
    codes = saved["warning_codes"]
    then |= {"flags": saved["flags"] | {"dusty": True}, "warning_codes": [*codes, "dusty"]}
    (folder / "result.json").write_text(json.dumps(then))
    differences, versions = rerun(folder, load_model(ARCHIVE))
    assert differences == [] and versions == [
        f"strider_version: 0.4.0 then, {strider.__version__} now",
        "schema_version: 4 then, 5 now",
        f"not compared, as the results schema has changed since: {', '.join(CHANGED[5])}",
    ]
    assert CHANGED[5][:4] == ("group", "group_probability", "group_probabilities", "closest_match_group")
    record["settings"]["schema_version"] = 5
    (folder / "record.json").write_text(json.dumps(record))
    differences, _ = rerun(folder, load_model(ARCHIVE))  # with the schema of now, they are compared
    assert not [line for line in differences if line.startswith(("best_match", "next_best", "noise_scale"))]
    missing = {"sn_ia_x1: missing now", "flags.dusty: missing now"}
    assert missing | {f"warning_codes: {len(codes) + 1} entries then, {len(codes)} now"} <= set(differences)
    record["settings"]["schema_version"] = 4
    (folder / "record.json").write_text(json.dumps(record))
    # only a retired output raised in 0.4.0: nothing kept differs
    failed = {"derived_failures": {"host dust": "ValueError: x"}, "flags": then["flags"] | {"derived_failed": True}}
    failed["warning_codes"] = [*codes, "dusty", "derived_failed"]
    (folder / "result.json").write_text(json.dumps(then | failed))
    assert rerun(folder, load_model(ARCHIVE))[0] == []
    moved = then | {"best_match": then["best_match"] | {"redshift": then["best_match"]["redshift"] + 0.5}}
    (folder / "result.json").write_text(json.dumps(moved))
    assert rerun(folder, load_model(ARCHIVE))[0][0].startswith("closest_match.redshift: ")  # compared by its new name
    (folder / "result.json").write_text(json.dumps(then | {"p_ia": then["p_ia"] + 0.1}))
    with pytest.raises(SystemExit, match="1 of 1 saved transients differ"):
        main(["rerun", str(folder), "--model", str(ARCHIVE)])
    shown = capsys.readouterr().out.splitlines()
    assert shown[0] == "a_masked_block: differs" and shown[1].startswith("  p_ia: ")
    assert shown[2:] == [f"  {line}" for line in versions]


@pytest.mark.filterwarnings("ignore:the error scale could not be measured")
def test_a_result_saved_in_earlier_words_reruns_the_same(tmp_path, capsys, monkeypatch):
    pytest.importorskip("torch")
    from strider import derived, posterior
    from strider.model import load_model
    from strider.saved import rerun, saved_folder

    real = posterior.match

    def disagreeing(*args, **kwargs):
        return real(*args, **kwargs) | {"warnings": ["shape and light-curve scores disagree"]}

    def broken(*args):
        raise ValueError("not today")

    monkeypatch.setattr(posterior, "match", disagreeing)
    monkeypatch.setattr(derived.Derived, "noise_scale", broken)
    kept = tmp_path / "saved"
    main(["classify", str(cli.EXAMPLE), "--model", str(ARCHIVE), "--only", "sn_ia", "--save-transient", str(kept)])
    assert "zip a transient's folder to attach it to an issue" in capsys.readouterr().out
    folder = saved_folder(kept, "sn_ia")
    saved = json.loads((folder / "result.json").read_text())
    assert saved["derived_failures"] == {"error scale": "ValueError: not today"}
    assert saved["warnings"][0] == "shape and light-curve scores disagree"
    then = saved | {"derived_failures": {"noise scale": "ValueError: not today"}}  # as earlier versions worded them
    then["warnings"] = ["shape and light curve disagree", *saved["warnings"][1:]]
    (folder / "result.json").write_text(json.dumps(then))
    assert rerun(folder, load_model(ARCHIVE))[0] == []
    (folder / "result.json").write_text(json.dumps(then | {"derived_failures": {"noise level": "ValueError: x"}}))
    assert "derived_failures.noise level: missing now" in rerun(folder, load_model(ARCHIVE))[0]


def test_a_transient_saved_by_0_4_0_with_a_peak_date_alone_reruns_the_same(tmp_path, capsys):
    pytest.importorskip("torch")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from dataclasses import replace

    from strider.io import read_spectra, write_spectra
    from strider.model import load_model
    from strider.saved import rerun, saved_folder

    example = read_spectra(cli.EXAMPLE)
    write_spectra(
        {"sn_ia": replace(example["sn_ia"], peak_mjd=61942.2, peak_mjd_error=3.0)}, tmp_path / "dated.parquet"
    )
    kept, model = tmp_path / "saved", load_model(ARCHIVE)
    main(
        [
            "classify",
            str(tmp_path / "dated.parquet"),
            "--model",
            str(ARCHIVE),
            "--only",
            "sn_ia",
            "--save-transient",
            str(kept),
        ]
    )
    main(
        [
            "classify",
            str(cli.EXAMPLE),
            "--model",
            str(ARCHIVE),
            "--only",
            "a_masked_block",
            "--peak-date",
            "62650,3",
            "--save-transient",
            str(kept),
        ]
    )
    capsys.readouterr()
    for key, settings in (("sn_ia", {}), ("a_masked_block", {"peak_mjd_error": None})):  # its date, or the run's
        folder = saved_folder(kept, key)
        record = json.loads((folder / "record.json").read_text())
        record["settings"] |= {"strider_version": "0.4.0", "schema_version": 4} | settings
        (folder / "record.json").write_text(json.dumps(record))
        table = pq.read_table(folder / "spectra.parquet")
        empty = pa.nulls(len(table), pa.float64())
        table = table.set_column(table.column_names.index("peak_mjd_error"), "peak_mjd_error", empty)
        pq.write_table(table, folder / "spectra.parquet")  # as 0.4.0 saved a date given alone
        differences, versions = rerun(folder, model)
        assert differences == [] and "peak date error: 3 days, as 0.4.0 assumed" in versions, (key, differences)
    with pytest.raises(ValueError, match="without a peak_mjd_error"):
        read_spectra(saved_folder(kept, "sn_ia") / "spectra.parquet")  # new input stays strict
    (saved_folder(kept, "a_masked_block") / "record.json").write_text("{")  # one that cannot be read
    with pytest.raises(SystemExit, match="1 of 2 could not be rerun"):
        main(["rerun", str(kept), "--model", str(ARCHIVE)])
    shown = capsys.readouterr().out.splitlines()
    assert shown[0].startswith("a_masked_block: could not be rerun: ") and shown[1] == "sn_ia: the same"


def test_a_peak_date_without_its_error_fails_its_transient_alone_unless_the_command_gives_one(
    stand_in, tmp_path, capsys
):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rows = pq.read_table(cli.EXAMPLE).to_pylist()
    first = rows[0]["object_id"]
    dated = [row | {"peak_mjd": 61942.2 if row["object_id"] == first else None, "peak_mjd_error": None} for row in rows]
    pq.write_table(pa.Table.from_pylist(dated), tmp_path / "dated.parquet")
    main(["classify", str(tmp_path / "dated.parquet")])
    out = capsys.readouterr().out
    assert f"x {first}: not classified. it gives a peak_mjd without a peak_mjd_error" in out
    assert out.count("  Class  ") == 2  # the others classified
    main(["classify", str(tmp_path / "dated.parquet"), "--peak-date", "61950,5"])  # it replaces the table's dates
    assert "not classified" not in capsys.readouterr().out
    assert (stand_in.options["peak_mjd"], stand_in.options["peak_mjd_error"]) == (61950.0, 5.0)
    one = tmp_path / "one.csv"
    one.write_text("mjd,wavelength,flux,error,peak_mjd\n61942,10000,1,0.1,61942\n61942,11000,1,0.1,61942\n")
    message = f"{one}: the table gives a peak_mjd without a peak_mjd_error. Give the peak date's error"
    with pytest.raises(SystemExit, match=message):
        main(["classify", str(one)])


def test_rerun_finds_a_change_in_any_part_of_a_result(tmp_path, capsys):
    pytest.importorskip("torch")
    from strider.saved import rerun, saved_folder
    from strider.model import load_model

    kept = tmp_path / "saved"
    main(["classify", str(cli.EXAMPLE), "--model", str(ARCHIVE), "--only", "sn_ia", "--save-transient", str(kept)])
    capsys.readouterr()
    folder = saved_folder(kept, "sn_ia")
    saved = json.loads((folder / "result.json").read_text())
    model = load_model(ARCHIVE)
    for change, field in (
        (lambda r: r["redshift_posterior"].__setitem__(5, r["redshift_posterior"][5] + 0.01), "redshift_posterior"),
        (lambda r: r.__setitem__("redshift_err_high", r["redshift_err_high"] + 0.01), "redshift_err_high"),
        (lambda r: r.__setitem__("spectra_used", r["spectra_used"][1:]), "spectra_used"),
        (
            lambda r: r["closest_match"].__setitem__("redshift", r["closest_match"]["redshift"] + 0.01),
            "closest_match.redshift",
        ),
    ):
        changed = json.loads(json.dumps(saved))
        change(changed)
        (folder / "result.json").write_text(json.dumps(changed))
        differences, _ = rerun(folder, model)
        assert any(line.startswith(field) for line in differences), (field, differences)
    (folder / "result.json").write_text(json.dumps(saved))
    assert rerun(folder, model)[0] == []
    slashed = saved_folder(kept, "a/b")
    assert len({slashed, saved_folder(kept, "a_b"), saved_folder(kept, slashed.name)}) == 3  # distinct ids, folders
    with pytest.raises(SystemExit, match="exist already; give --save-transient another folder"):
        main(["classify", str(cli.EXAMPLE), "--model", str(ARCHIVE), "--only", "sn_ia", "--save-transient", str(kept)])


def test_classify_prints_each_summary_and_with_report_the_full_report(stand_in, capsys):
    from strider import terminal

    main(["classify", str(cli.EXAMPLE)])
    out = capsys.readouterr().out
    expected = [
        result(name).summary(key) for name, key in zip(CASES, ("sn_ia", "masked_and_bad_pixels", "a_masked_block"))
    ]
    assert out == "\n\n".join(expected) + "\n" and "Report: " not in out  # not a terminal: the plain text
    main(["classify", str(cli.EXAMPLE), "--only", "a_masked_block", "--report"])  # the first case
    out = capsys.readouterr().out
    assert out == terminal.report(result("sn_ia"), "a_masked_block", terminal.Style(sys.stdout), full=True) + "\n"
    assert out == result("sn_ia").report("a_masked_block") + "\n" and "Report: SN Ia at z 1.26" in out
    assert all(len(line) <= 79 for line in out.splitlines()) and out.isascii()


def test_classify_passes_its_options_on_and_refuses_the_ones_it_no_longer_has(stand_in, tmp_path, capsys, monkeypatch):
    main(
        [
            "classify",
            str(cli.EXAMPLE),
            "-o",
            str(tmp_path / "out.parquet"),
            "--workers",
            "2",
            "--max-spectra",
            "5",
            "--class",
            "sn ia,IAX",
            "--class",
            "ic-bl",
            "--zmin",
            "0.2",
            "--host-z",
            "0.85",
            "--host-z-wrong",
            "0.03",
            "--job",
            "1/2",
            "--resume",
        ]
    )
    options = stand_in.options
    assert options["workers"] == 2 and options["max_spectra"] == 5 and options["classes"] == ["Ia", "Iax", "Ic-BL"]
    assert options["redshift_range"][0] == 0.2 and options["job"] == (1, 2) and options["resume"] is True
    assert options["host_redshift_outlier"] == 0.03 and "chunk" not in options
    with pytest.raises(SystemExit, match="unknown class 'Iz'; the classes are Ia, 91bg, Iax, IIP"):
        main(["classify", str(cli.EXAMPLE), "--class", "Iz"])


def test_an_unknown_device_and_a_report_with_a_results_file_are_refused_plainly(stand_in, tmp_path, capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["classify", str(cli.EXAMPLE), "--device", "gpu"])
    assert excinfo.value.code == 2
    assert "the device is cpu, cuda or mps, not 'gpu'" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="--report is for the reports printed without -o; a results file holds"):
        main(["classify", str(cli.EXAMPLE), "--report", "-o", str(tmp_path / "out.json")])
    assert not (tmp_path / "out.json").exists()


def test_a_host_redshift_given_on_the_command_line_goes_to_every_transient(stand_in, tmp_path, capsys):
    from strider import runs

    main(["classify", str(cli.EXAMPLE), "--host-z", "0.85,0.01", "-o", str(tmp_path / "out.parquet")])
    capsys.readouterr()
    assert {(t.host_redshift, t.host_redshift_error) for t in stand_in.objects.values()} == {(0.85, 0.01)}
    assert runs.read_record(tmp_path / "out.parquet")["settings"]["host_z"] == [0.85, 0.01]
    main(["classify", str(cli.EXAMPLE.with_suffix(".csv")), "--host-z", "0.85"])
    capsys.readouterr()
    assert stand_in.objects["example"].host_redshift_error == cli.HOST_ERROR
    for wrong in ("0.85,0", "z", "0.1,0.2,0.3", "-1"):
        with pytest.raises(SystemExit, match="--host-z takes Z or Z,ERR, such as 0.45 or 0.45,0.02"):
            main(["classify", str(cli.EXAMPLE), "--host-z", wrong])


def test_only_or_omit_names_the_transients(stand_in, capsys):
    main(["classify", str(cli.EXAMPLE), "--omit", "sn_ia"])
    capsys.readouterr()
    assert list(stand_in.objects) == ["masked_and_bad_pixels", "a_masked_block"]
    main(["classify", str(cli.EXAMPLE), "--only", "sn_ia"])
    capsys.readouterr()
    assert list(stand_in.objects) == ["sn_ia"]
    with pytest.raises(SystemExit, match="has no object nowhere"):
        main(["classify", str(cli.EXAMPLE), "--omit", "sn_ia,nowhere"])
    with pytest.raises(SystemExit, match="give --only or --omit, not both"):
        main(["classify", str(cli.EXAMPLE), "--only", "sn_ia", "--omit", "a_masked_block"])
    with pytest.raises(SystemExit, match="--omit leaves no transient to classify"):
        main(["classify", str(cli.EXAMPLE.with_suffix(".csv")), "--omit", "example"])
    stand_in.objects = None
    with pytest.raises(SystemExit, match="--omit leaves no transient to classify"):  # a table, streamed
        main(["classify", str(cli.EXAMPLE), "--omit", "sn_ia,masked_and_bad_pixels,a_masked_block"])
    assert stand_in.objects is None  # refused before the run


def test_spectra_chosen_by_date_and_a_run_that_cannot_resume_with_another_choice(stand_in, tmp_path, capsys):
    from strider import runs

    dates = sorted(spectrum.mjd for spectrum in cli.read_transient(cli.EXAMPLE.with_suffix(".csv")).spectra)
    main(
        [
            "classify",
            str(cli.EXAMPLE),
            "--start",
            str(dates[3]),
            "--end",
            str(dates[8]),
            "-o",
            str(tmp_path / "a.parquet"),
        ]
    )
    capsys.readouterr()
    sn_ia = stand_in.objects["sn_ia"]
    assert len(sn_ia.spectra) == 6
    chosen = {"start": dates[3], "end": dates[8], "best": None, "drop": None, "spectra_given": 11}
    assert sn_ia.selection == chosen | {"positions": [3, 4, 5, 6, 7, 8]}
    settings = runs.read_record(tmp_path / "a.parquet")["settings"]
    assert (settings["start"], settings["end"]) == (dates[3], dates[8])
    later = runs.run_record(stand_in, source={"start": dates[4]})
    saved = runs.run_record(stand_in, source={"start": dates[3]})
    with pytest.raises(ValueError, match="cannot resume .*: the settings changed"):
        runs._resumable(saved, later, tmp_path)
    with pytest.raises(SystemExit, match="no spectrum was taken from MJD 70000.0; its spectra run from MJD"):
        main(["classify", str(cli.EXAMPLE.with_suffix(".csv")), "--start", "70000"])
    assert "best" not in settings and "drop_spectra" not in settings  # other runs keep their settings fingerprints
    main(["classify", str(cli.EXAMPLE), "--drop-spectra", "5,2", "-o", str(tmp_path / "d.parquet")])
    capsys.readouterr()
    assert stand_in.objects["sn_ia"].selection["positions"] == [0, 2, 3, 5, 6, 7, 8, 9, 10]
    assert runs.read_record(tmp_path / "d.parquet")["settings"]["drop_spectra"] == [2, 5]
    with pytest.raises(SystemExit, match="--drop-spectra takes spectrum numbers from 1, such as 3 or 3,7, not '0'"):
        main(["classify", str(cli.EXAMPLE), "--drop-spectra", "0"])
    with pytest.raises(SystemExit, match="there is no spectrum 12 to leave out: the input has 11 spectra"):
        main(["classify", str(cli.EXAMPLE.with_suffix(".csv")), "--drop-spectra", "12"])
    main(["classify", str(cli.EXAMPLE), "--best", "-o", str(tmp_path / "b.parquet")])
    capsys.readouterr()
    assert stand_in.objects["sn_ia"].selection["best"] == 1 and len(stand_in.objects["sn_ia"].spectra) == 1
    assert runs.read_record(tmp_path / "b.parquet")["settings"]["best"] == 1
    for options, message in (
        (["--best", "0"], "--best needs at least 1"),
        (["--best", "--max-spectra", "3"], "--best chooses spectra by S/N and --max-spectra by date"),
        (["--best", "2", "--accumulate"], "--best chooses spectra by S/N and --accumulate adds them by date"),
    ):
        with pytest.raises(SystemExit, match=message):
            main(["classify", str(cli.EXAMPLE), *options])
    with pytest.raises(SystemExit, match="no transient could be classified"):
        main(["classify", str(cli.EXAMPLE), "--end", str(dates[0] - 1), "-o", str(tmp_path / "none.parquet")])
    assert "no spectrum was taken up to MJD" in capsys.readouterr().out  # each transient's reason, from a table


def test_a_folder_holds_every_output_of_a_run_and_its_jobs_merge_there(stand_in, tmp_path, capsys, monkeypatch):
    pq = pytest.importorskip("pyarrow.parquet")
    pytest.importorskip("h5py")
    monkeypatch.setattr(cli, "needs", lambda *args: None)  # the stand-in writes no redshift curves, so needs no qp
    run = tmp_path / "run"
    main(["classify", str(cli.EXAMPLE), "-o", str(run), "--plot", "--probability-maps", "--redshift-curves"])
    out = capsys.readouterr().out
    assert "Classified 3 of 3 transients; results in " in out and " on CPU" in out
    assert {path.name for path in run.iterdir()} == {"results.parquet", "run.json", "probability_maps.h5"}
    assert stand_in.options["plots"] == str(run) and stand_in.options["redshift_curves"] == str(
        run / "redshift_curves.hdf5"
    )
    assert json.loads((run / "run.json").read_text())["status"] == "complete"
    assert pq.read_table(run / "results.parquet").num_rows == 3
    jobs = tmp_path / "jobs"
    for k in (0, 1):
        main(["classify", str(cli.EXAMPLE), "-o", str(jobs), "--job", f"{k}/2"])
    capsys.readouterr()
    assert {path.name for path in jobs.iterdir()} == {
        "results_job_0_of_2.parquet",
        "results_job_1_of_2.parquet",
        "run_job_0_of_2.json",
        "run_job_1_of_2.json",
    }
    main(["merge", str(jobs)])
    assert "Joined 2 files into " in capsys.readouterr().out
    assert pq.read_table(jobs / "results.parquet").num_rows == 3 and (jobs / "run.json").exists()
    with pytest.raises(SystemExit, match="give --probability-maps a file, or -o a folder to write it in"):
        main(["classify", str(cli.EXAMPLE), "--probability-maps"])
    with pytest.raises(SystemExit, match="holds no jobs' results"):
        main(["merge", str(run)])
    with pytest.raises(SystemExit, match="give -o, the .parquet file to write"):
        main(["merge", str(run / "results.parquet")])


def test_a_results_file_from_the_command_line_holds_every_output(stand_in, tmp_path, capsys):
    pq = pytest.importorskip("pyarrow.parquet")
    for ending in ("parquet", "csv", "json"):
        main(["classify", str(cli.EXAMPLE), "-o", str(tmp_path / f"out.{ending}")])
        assert "Classified 3 of 3 transients" in capsys.readouterr().out
    rows = pq.read_table(tmp_path / "out.parquet").to_pylist()
    assert [row["object_id"] for row in rows] == ["sn_ia", "masked_and_bad_pixels", "a_masked_block"]
    assert rows[0]["peak_mjd"] == result("sn_ia").peak_mjd and rows[1]["phase"] == result("dusty").phase
    found = json.loads((tmp_path / "out.json").read_text(), parse_constant=lambda name: pytest.fail(name))
    assert found["a_masked_block"]["closest_templates"][0]["name"] == "SN 2013by"
    assert found["sn_ia"]["status"] == "ok" and found["sn_ia"]["schema_version"] == 5


def test_an_open_redshift_range_is_recorded_as_null_and_a_saved_transient_reruns_with_it(stand_in, tmp_path, capsys):
    pq = pytest.importorskip("pyarrow.parquet")
    from strider import runs
    from strider.saved import saved_folder

    output = tmp_path / "out.parquet"
    main(["classify", str(cli.EXAMPLE), "-o", str(output), "--zmax", "1"])
    capsys.readouterr()
    assert b"Infinity" not in pq.read_schema(output).metadata[runs.RECORD_KEY]
    settings = runs.read_record(output)["settings"]
    assert settings["redshift_range"] == [None, 1.0]
    with pytest.raises(ValueError):
        runs._canonical({"redshift": float("nan")})
    kept = tmp_path / "saved"
    main(["classify", str(cli.EXAMPLE), "--only", "sn_ia", "--zmin", "0.2", "--save-transient", str(kept)])
    capsys.readouterr()
    record = json.loads((saved_folder(kept, "sn_ia") / "record.json").read_text())
    assert record["settings"]["redshift_range"] == [0.2, None]
    main(["rerun", str(kept), "--model", "stand-in"])
    assert capsys.readouterr().out.splitlines() == ["sn_ia: the same"]
    assert stand_in.options["redshift_range"] == (0.2, float("inf"))


def test_a_peak_date_from_the_command_line_goes_to_every_transient_and_into_the_record(
    stand_in, tmp_path, capsys, monkeypatch
):
    from strider import runs

    main(["classify", str(cli.EXAMPLE), "--peak-date", "61942.2,3", "-o", str(tmp_path / "out.parquet")])
    capsys.readouterr()
    assert (stand_in.options["peak_mjd"], stand_in.options["peak_mjd_error"]) == (61942.2, 3.0)
    settings = runs.read_record(tmp_path / "out.parquet")["settings"]
    assert (settings["peak_mjd"], settings["peak_mjd_error"]) == (61942.2, 3.0)
    main(["classify", str(cli.EXAMPLE), "--peak-date", "61942.2,5"])
    capsys.readouterr()
    assert stand_in.options["peak_mjd_error"] == 5.0
    main(["classify", str(cli.EXAMPLE)])
    capsys.readouterr()
    assert stand_in.options["peak_mjd"] is None and stand_in.options["peak_mjd_error"] is None
    saved = runs.run_record(stand_in, source={"peak_mjd": 61942.2, "peak_mjd_error": 3.0})
    later = runs.run_record(stand_in, source={"peak_mjd": 61950.0, "peak_mjd_error": 3.0})
    with pytest.raises(ValueError, match="cannot resume .*: the settings changed"):
        runs._resumable(saved, later, tmp_path)
    monkeypatch.setattr(cli, "load", lambda *args: pytest.fail("the model was loaded"))
    for wrong in ("61942,0", "soon", "61942,3,1", "nan"):
        with pytest.raises(SystemExit, match="--peak-date takes MJD,DAYS, such as 61942,5"):
            main(["classify", str(cli.EXAMPLE), "--peak-date", wrong])
    with pytest.raises(SystemExit, match="--peak-date 61942 has no error; give MJD,DAYS. Give the peak date's error"):
        main(["classify", str(cli.EXAMPLE), "--peak-date", "61942"])


def test_a_saved_transient_reruns_with_its_chosen_spectra_and_its_peak_date(stand_in, tmp_path, capsys):
    from strider.saved import saved_folder

    kept = tmp_path / "saved"
    dates = sorted(spectrum.mjd for spectrum in cli.read_transient(cli.EXAMPLE.with_suffix(".csv")).spectra)
    main(
        ["classify", str(cli.EXAMPLE), "--only", "sn_ia", "--start", str(dates[3]), "--peak-date", "61950,2"]
        + ["--save-transient", str(kept)]
    )
    capsys.readouterr()
    saved = json.loads((saved_folder(kept, "sn_ia") / "result.json").read_text())
    chosen = {"start": dates[3], "end": None, "best": None, "drop": None, "spectra_given": 11}
    assert saved["selection"] == chosen | {"positions": list(range(3, 11))}
    main(["rerun", str(kept), "--model", "stand-in"])
    assert capsys.readouterr().out.splitlines() == ["sn_ia: the same"]
    assert stand_in.transient.selection == saved["selection"] and len(stand_in.transient.spectra) == 8
    assert (stand_in.options["peak_mjd"], stand_in.options["peak_mjd_error"]) == (61950.0, 2.0)


def test_errors_say_plainly_what_went_wrong(stand_in, tmp_path, monkeypatch, capsys):
    from concurrent.futures.process import BrokenProcessPool

    def raising(error):
        def run(args):
            raise error

        return run

    monkeypatch.setattr(cli, "classify", raising(BrokenProcessPool("a child process terminated abruptly")))
    with pytest.raises(SystemExit, match="a worker process stopped, most likely out of memory .about 7 GB each"):
        main(["classify", "spectra.parquet", "--workers", "8", "-o", "out.parquet"])
    monkeypatch.setattr(cli, "classify", raising(PermissionError(13, "Permission denied", "out.parquet")))
    with pytest.raises(SystemExit) as excinfo:
        main(["classify", "spectra.parquet", "-o", "out.parquet"])
    assert "Permission denied" in str(excinfo.value.code) and "network" not in str(excinfo.value.code)
    for stop, code in ((KeyboardInterrupt(), 130), (SystemExit(143), 143)):  # Ctrl-C, and a scheduler's SIGTERM
        monkeypatch.setattr(cli, "classify", raising(stop))
        for output, hint in (("out.parquet", True), (str(tmp_path / "run"), True), ("out.csv", False)):
            with pytest.raises(SystemExit) as stopped:
                main(["classify", "spectra.parquet", "-o", output])
            assert stopped.value.code == code
            assert capsys.readouterr().err.endswith("; continue with --resume\n") == hint


def test_a_run_that_classifies_nothing_still_writes_its_record(tmp_path, capsys):
    pytest.importorskip("torch")
    run = tmp_path / "run"
    with pytest.raises(SystemExit, match="no transient could be classified"):
        main(["classify", str(cli.EXAMPLE), "--model", str(ARCHIVE), "-o", str(run), "--start", "70000"])
    assert json.loads((run / "run.json").read_text())["summary"]["status"] == {"failed": 3}


def test_the_options_are_checked_before_anything_is_read_or_made(stand_in, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "iter_spectra", lambda *args: pytest.fail("the input was read"))
    run = tmp_path / "run"
    for options, message in (
        (["--start", "62000", "--end", "61000"], "--start 62000.0 is after --end 61000.0"),
        (["--max-spectra", "0"], "--max-spectra needs at least 1"),
        (["--host-z-wrong", "1.5"], "--host-z-wrong is a chance from 0 up to 1, not 1.5"),
        (["--resume", "--probability-maps"], "--resume continues the results only; leave out --probability-maps"),
    ):
        with pytest.raises(SystemExit, match=message):
            main(["classify", str(cli.EXAMPLE), "-o", str(run), *options])
    assert not run.exists()
    with pytest.raises(SystemExit, match="For a new folder whose name has a dot, end it with /"):
        main(["classify", str(cli.EXAMPLE), "-o", str(tmp_path / "2026.12.01")])


def test_workers_on_a_gpu_and_a_julian_date_are_refused_in_the_command_s_terms(stand_in, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(cli, "load", lambda *args, **kwargs: pytest.fail("the model was loaded"))
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    for options, message in (
        (["--device", "mps", "--workers", "2"], "--workers runs on CPU cores and does not go with --device mps"),
        (["--workers", "0"], "--workers needs at least 1"),
        (["--peak-date", "2461942,3"], "--peak-date 2461942 looks like a JD, not an MJD; give MJD = JD − 2400000.5, "),
    ):
        with pytest.raises(SystemExit, match=message):
            main(["classify", str(cli.EXAMPLE), *options])


def test_a_new_folder_with_a_dot_in_its_name_ends_with_a_slash(stand_in, tmp_path, capsys):
    main(["classify", str(cli.EXAMPLE), "-o", f"{tmp_path / '2026.12.01'}/"])
    assert "Classified 3 of 3 transients" in capsys.readouterr().out
    assert (tmp_path / "2026.12.01" / "results.parquet").exists()


def test_info_reads_a_run_s_folder_and_says_plainly_what_it_cannot_read(stand_in, tmp_path, capsys):
    run = tmp_path / "run"
    main(["classify", str(cli.EXAMPLE), "-o", str(run)])
    capsys.readouterr()
    main(["info", str(run)])
    assert capsys.readouterr().out.startswith(f"Complete run of {stand_in.name}")
    main(["classify", str(cli.EXAMPLE), "-o", str(tmp_path / "out.json")])
    capsys.readouterr()
    with pytest.raises(SystemExit, match="out.json keeps no record of its run; strider info reads a .parquet run"):
        main(["info", str(tmp_path / "out.json")])
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit, match="empty holds no run"):
        main(["info", str(tmp_path / "empty")])


def test_a_refused_resume_names_what_changed(stand_in, tmp_path):
    from strider import runs

    saved = runs.run_record(stand_in, source={"peak_mjd": 61950.0, "peak_mjd_error": 3.0})
    later = runs.run_record(stand_in, source={"peak_mjd": 61960.0, "peak_mjd_error": 3.0})
    with pytest.raises(
        ValueError, match=r"the settings changed since it stopped \(peak_mjd: 61950.0 then, 61960.0 now\)"
    ):
        runs._resumable(saved, later, tmp_path)


def test_cheap_mistakes_are_caught_before_the_model_loads_and_leave_no_folder(stand_in, tmp_path, monkeypatch, capsys):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    monkeypatch.setattr(cli, "load", lambda *args: pytest.fail("the model was loaded"))
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: False)
    run = tmp_path / "run"
    for options, message in (
        (["--class", "Ib/c"], "unknown class 'Ib/c'; the classes are Ia, 91bg, Iax"),
        (["--zmin", "2", "--zmax", "1"], "--zmin must be below --zmax, not 2.0 and 1.0"),
        (["--device", "cuda"], "--device cuda needs a CUDA GPU, and PyTorch finds none here; use --device cpu"),
        (["--device", "mps"], "--device mps needs a Mac's GPU, and PyTorch finds none here; use --device cpu"),
        (
            ["--host-z-wrong", "0.5"],
            "--host-z-wrong is the chance that a host redshift is wrong; give one with --host-z",
        ),
    ):
        with pytest.raises(SystemExit, match=message):
            main(["classify", str(cli.EXAMPLE), "-o", str(run), *options])
        assert not run.exists()  # a refused run makes no folder
    rows = pq.read_table(cli.EXAMPLE).to_pylist()
    microns = [row | {"wavelength": [w / 1e4 for w in row["wavelength"]]} for row in rows]
    pq.write_table(pa.Table.from_pylist(microns), tmp_path / "microns.parquet")
    with pytest.raises(
        SystemExit, match="the first transient, sn_ia, cannot be read: the wavelengths look like microns"
    ):
        main(["classify", str(tmp_path / "microns.parquet"), "-o", str(run)])
    assert not run.exists()


def test_resuming_a_finished_run_says_so_and_succeeds(stand_in, tmp_path, monkeypatch, capsys):
    run = tmp_path / "run"
    main(["classify", str(cli.EXAMPLE), "-o", str(run)])
    capsys.readouterr()
    monkeypatch.setattr(cli, "load", lambda *args: pytest.fail("the model was loaded"))
    main(["classify", str(cli.EXAMPLE), "-o", str(run), "--resume"])  # no SystemExit: a requeued job succeeds
    assert capsys.readouterr().out == f"{run / 'results.parquet'}: this run has already finished\n"


def test_a_failed_transient_s_reason_reads_plainly(stand_in, tmp_path, capsys):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rows = pq.read_table(cli.EXAMPLE).to_pylist()
    soon = {"peak_mjd": "soon", "peak_mjd_error": 3.0}
    broken = [row | (soon if row["object_id"] == "a_masked_block" else dict.fromkeys(soon)) for row in rows]
    pq.write_table(pa.Table.from_pylist(broken), tmp_path / "broken.parquet")
    main(["classify", str(tmp_path / "broken.parquet")])
    out = capsys.readouterr().out
    assert "x a_masked_block: not classified. its peak_mjd must be a number" in out and "ValueError" not in out


def test_the_model_cache_names_each_release_s_file():
    import hashlib

    assert registry.model_path("strider-15class").name == "strider-15class-0.5.tar.gz"
    assert registry.model_path("not-released").name == "not-released.tar.gz"
    assert hashlib.sha256(b"").hexdigest() != registry.MODELS["strider-15class"]["sha256"]


@pytest.fixture(scope="module")
def test_model():
    pytest.importorskip("torch")
    import strider

    return strider.load_model(ARCHIVE)


def built_ups(path):
    """A build-up file's rows by transient, numbers rounded so that every format reads alike."""
    import strider

    pytest.importorskip("pandas")
    table = strider.read_results(path)
    rows = {}
    for row in table.to_dict("records"):
        found = {name: round(value, 9) if isinstance(value, float) else value for name, value in row.items()}
        rows.setdefault(str(found.pop("object_id")), []).append(found)
    return rows


def accumulating(*options):
    return ["classify", str(cli.EXAMPLE), "--model", str(ARCHIVE), "--accumulate", *options]


def test_every_line_of_the_bundled_examples_fits_80_columns(monkeypatch, capsys):
    pytest.importorskip("torch")
    import re

    from strider import terminal

    for fancy in (False, True):
        if fancy:  # framed and coloured, as in a terminal
            monkeypatch.setattr(terminal, "interactive", lambda: True)
            monkeypatch.setattr(terminal.Style, "__init__", lambda self, stream: setattr(self, "fancy", True))
        for source in (cli.EXAMPLE.with_suffix(".csv"), cli.EXAMPLE):
            for options in ([], ["--report"], ["--report", "--accumulate"]):
                main(["classify", str(source), "--model", str(ARCHIVE), *options])
                out, err = capsys.readouterr()
                lines = re.sub(r"\033\[[0-9;]*m", "", out + err.split("\r")[0]).splitlines()
                assert lines and all(len(line) <= 80 for line in lines), [line for line in lines if len(line) > 80]
                assert (
                    "SPECTRUM BY SPECTRUM" if fancy else "Spectrum by spectrum"
                ) in out or "--accumulate" not in options


def test_accumulate_builds_up_over_the_spectra_each_result_used(tmp_path, capsys):
    pq = pytest.importorskip("pyarrow.parquet")
    pytest.importorskip("torch")
    main(accumulating("--only", "sn_ia", "--max-spectra", "4"))
    out = capsys.readouterr().out
    summary, table = out.split("\n\n  Spectrum by spectrum\n")
    assert [row.split()[0] for row in table.splitlines()[1:]] == ["1", "2", "3", "4"]
    assert table.splitlines()[0].split()[-2:] == ["Peak", "date"] and "4 of 11 observed spectra  over" in summary
    for chosen in (["--max-spectra", "4"], ["--start", "61930", "--end", "61990"], []):
        folder = tmp_path / ("_".join(chosen) or "all")
        main(accumulating("-o", str(folder), *chosen))
        results = {row["object_id"]: row for row in pq.read_table(folder / "results.parquet").to_pylist()}
        for key, rows in built_ups(folder / "accumulation.parquet").items():
            used = sorted(results[key]["spectrum_mjd"])
            assert [row["spectra"] for row in rows] == list(range(1, len(used) + 1))
            assert [row["last_mjd"] for row in rows] == [round(mjd, 9) for mjd in used]  # the spectra it used
            last, found = rows[-1], results[key]
            assert (last["top_class"], last["p_ia"]) == (found["top_class"], round(found["p_ia"], 9))
            assert last["redshift"] == round(found["redshift"], 9)  # all of them: the result itself
        assert "How each result built up in" in capsys.readouterr().out
    assert all(
        61930 <= row["last_mjd"] <= 61990
        for rows in built_ups(tmp_path / "--start_61930_--end_61990" / "accumulation.parquet").values()
        for row in rows
    )


def test_accumulate_writes_its_file_in_the_results_format(tmp_path, capsys):
    pytest.importorskip("torch")
    for ending in (".parquet", ".csv", ".json"):
        main(accumulating("-o", str(tmp_path / f"out{ending}")))
    found = [built_ups(tmp_path / f"out_accumulation{ending}") for ending in (".parquet", ".csv", ".json")]
    assert found[0] == found[1] == found[2] and set(found[0]) == {"sn_ia", "a_masked_block", "masked_and_bad_pixels"}
    assert list(found[0]["sn_ia"][0]) == [
        "spectra",
        "last_mjd",
        "top_class",
        "top_probability",
        "p_ia",
        "redshift",
        "redshift_err_high",
        "redshift_err_low",
        "peak_mjd",
        "peak_mjd_err_high",
        "peak_mjd_err_low",
    ]
    main(["classify", str(cli.EXAMPLE), "--model", str(ARCHIVE), "-o", str(tmp_path / "plain")])
    assert not (tmp_path / "plain" / "accumulation.parquet").exists()  # only when asked
    assert "How it built up" not in capsys.readouterr().out


def test_accumulate_with_workers_jobs_and_a_merge_gives_the_build_ups_of_one_run(tmp_path, capsys):
    torch = pytest.importorskip("torch")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # as each worker runs, so that the numbers match to the last digit
    try:
        main(accumulating("-o", str(tmp_path / "one")))
        main(accumulating("-o", str(tmp_path / "two"), "--workers", "2"))
        for k in (0, 1):
            main(accumulating("-o", str(tmp_path / "jobs"), "--job", f"{k}/2"))
        main(accumulating("-o", str(tmp_path / "omit"), "--omit", "sn_ia"))
    finally:
        torch.set_num_threads(threads)
    assert sorted(path.name for path in (tmp_path / "jobs").glob("accumulation_job_*"))[0].endswith("_of_2.parquet")
    main(["merge", str(tmp_path / "jobs")])
    assert "How each result built up in" in capsys.readouterr().out.splitlines()[-1]
    one = built_ups(tmp_path / "one" / "accumulation.parquet")
    assert built_ups(tmp_path / "two" / "accumulation.parquet") == one
    assert built_ups(tmp_path / "jobs" / "accumulation.parquet") == one  # each row travelled with its transient
    omitted = built_ups(tmp_path / "omit" / "accumulation.parquet")
    assert set(omitted) == {"a_masked_block", "masked_and_bad_pixels"} and all(
        omitted[key] == one[key] for key in omitted
    )


def test_accumulate_resumes_only_with_the_same_choice(test_model, tmp_path, monkeypatch, capsys):
    from strider.tests.test_runs import stopped_after

    main(accumulating("-o", str(tmp_path / "whole")))
    monkeypatch.setattr(cli, "load", lambda name, device="cpu": test_model)
    stopped_after(test_model, monkeypatch, 1)
    with pytest.raises(SystemExit):
        main(accumulating("-o", str(tmp_path / "run")))
    monkeypatch.setattr(test_model, "_each", type(test_model)._each.__get__(test_model))
    with pytest.raises(SystemExit, match="settings changed since it stopped .accumulate: True then, None now"):
        main(["classify", str(cli.EXAMPLE), "--model", str(ARCHIVE), "-o", str(tmp_path / "run"), "--resume"])
    main(accumulating("-o", str(tmp_path / "run"), "--resume"))
    assert built_ups(tmp_path / "run" / "accumulation.parquet") == built_ups(
        tmp_path / "whole" / "accumulation.parquet"
    )


def test_accumulate_uses_the_priors_at_every_step(tmp_path, capsys):
    pytest.importorskip("torch")
    main(accumulating("-o", str(tmp_path / "free")))
    main(accumulating("-o", str(tmp_path / "kept"), "--zmin", "0.6", "--zmax", "1.0", "--class", "Ia,IIP"))
    main(accumulating("-o", str(tmp_path / "peak"), "--peak-date", "61942,1"))
    kept = [row for rows in built_ups(tmp_path / "kept" / "accumulation.parquet").values() for row in rows]
    assert all(0.6 <= row["redshift"] <= 1.0 and row["top_class"] in ("Ia", "IIP") for row in kept)
    free, peak = (built_ups(tmp_path / name / "accumulation.parquet")["sn_ia"] for name in ("free", "peak"))
    assert abs(free[0]["peak_mjd"] - 61942) > 10 and all(abs(row["peak_mjd"] - 61942) < 5 for row in peak)


def test_accumulate_draws_the_build_up_in_each_figure(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    import strider.plot

    drawn, figure = [], strider.plot.figure

    def recorded(result, name=None, steps=None, **options):
        drawn.append(steps is not None and len(steps) == len(result.spectra_used))
        return figure(result, name, steps, **options)

    monkeypatch.setattr(strider.plot, "figure", recorded)
    main(accumulating("-o", str(tmp_path / "run"), "--plot", "--only", "sn_ia"))
    assert drawn == [True] and (tmp_path / "run" / "sn_ia.png").exists()
