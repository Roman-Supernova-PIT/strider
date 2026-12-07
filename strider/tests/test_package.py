"""Reading the synthetic package, and refusing it when any file is wrong."""

import hashlib
import io
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from strider import package  # noqa: E402
from strider.package import _read_files, fingerprint, read_package  # noqa: E402
from strider.tests import synthetic_package  # noqa: E402
from strider.tests.synthetic_package import ARCHIVE, CLASSES, write_directory as write  # noqa: E402

PRISM = synthetic_package.prism()


@pytest.fixture(scope="module")
def files():
    return synthetic_package.package_files()


def test_the_archive_and_its_directory_are_read(files, tmp_path):
    archived = read_package(ARCHIVE)
    unpacked = read_package(write(tmp_path / "package", _read_files(ARCHIVE)))  # its own files, on any machine
    assert archived.info["classes"] == unpacked.config["model"]["classes"] == CLASSES
    assert archived.info["fingerprint"] == unpacked.info["fingerprint"] and archived.format_version == 4
    assert unpacked.fit["light_curves"]["mean"].shape[:2] == (len(CLASSES), 4)
    assert len(unpacked.time_series["states"]) == len(unpacked.time_series["priors"]) == 2
    assert unpacked.fit["profile"].shape == unpacked.time_series["profile"].shape == (70,)
    assert not np.array_equal(unpacked.fit["profile"], unpacked.time_series["profile"])  # each part its own


def test_the_archive_is_reproducible(tmp_path):
    """Written twice on one machine, the same bytes (compared by digest: on CI pytest diffs bytes for an hour)."""
    first, second = (synthetic_package.write_archive(tmp_path / f"{n}.tar.gz").read_bytes() for n in (1, 2))
    assert hashlib.sha256(first).hexdigest() == hashlib.sha256(second).hexdigest()


def test_the_archive_holds_what_its_code_writes(files):
    """On any machine: the same files, the same text and JSON but for the checksums and the fingerprint, which follow
    the bytes, and the same arrays and weights to 16 units in the last place of each one's largest value (between
    machines numpy's and PyTorch's maths differ by up to about 4)."""
    stored = _read_files(ARCHIVE)
    assert sorted(stored) == sorted(files)
    for name in sorted(files):
        if name.endswith((".npy", ".npz", ".pt")):
            new, old = _arrays(name, files[name]), _arrays(name, stored[name])
            assert new.keys() == old.keys(), name
            for key in new:
                assert (new[key].dtype, new[key].shape) == (old[key].dtype, old[key].shape), f"{name} {key}"
                assert _same(new[key], old[key]), f"{name} {key}"
        elif name == "package.json":
            new, old = (json.loads(data) | {"fingerprint": None} for data in (files[name], stored[name]))
            assert new == old
        elif name != "SHA256SUMS":
            assert files[name] == stored[name], name


def _arrays(name, data):
    if name.endswith(".pt"):
        return {key: value.numpy() for key, value in torch.load(io.BytesIO(data), weights_only=True).items()}
    if name.endswith(".npy"):
        return {"": np.load(io.BytesIO(data))}
    with np.load(io.BytesIO(data)) as arrays:
        return dict(arrays)


def _same(new, old):
    if new.dtype.kind != "f":
        return np.array_equal(new, old)
    return np.allclose(new, old, rtol=0.0, atol=16 * np.finfo(old.dtype).eps * np.abs(old).max())


def section(name, key, value):
    return lambda content: content | {name: content[name] | {key: value}}


def without(name, key):
    return lambda content: content | {name: {k: v for k, v in content[name].items() if k != key}}


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"model_config.json": section("model", "redshift_spacing", "cubic")}, "implements 'log1p' or 'linear'"),
        ({"model_config.json": section("fusion", "brightness_weight", 0.5)}, "does not implement"),
        ({"model_config.json": section("fit", "null_copies", 3)}, "fit.null_copies = 3; this STRIDER implements 2"),
        ({"model_config.json": section("inputs", "rows", 80)}, "inputs.rows = 80"),
        ({"model_config.json": without("fit", "colour_terms")}, "lacks fit.colour_terms"),
        ({"package.json": lambda info: info | {"format_version": 3}}, "reads 'strider-model-package' 4"),
        ({"model_config.json": section("fusion", "fit_weight", 0.0)}, "fusion weights"),
        ({"model_config.json": section("fusion", "time_series_weight", True)}, "fusion weights"),
        ({"model_config.json": section("class_confidence", "low", 1)}, "does not implement"),
        ({"model_config.json": section("class_confidence", "second_redshift", 3)}, "does not implement"),
        ({"model_config.json": section("derived", "dust_rv", 3.1)}, "uses derived.dust_rv, which"),
        ({"model_config.json": section("class_confidence", "medium", 6)}, "class-confidence levels"),
        ({"package.json": lambda info: info | {"classes": CLASSES[::-1]}}, "must be the same"),
        (
            {
                "package.json": lambda info: info | {"classes": CLASSES[1:] + CLASSES[:1]},
                "model_config.json": section("model", "classes", CLASSES[1:] + CLASSES[:1]),
            },
            "first class is '91bg'; it must be Ia",
        ),
        ({"priors.json": lambda priors: {k: v for k, v in priors.items() if k != "fine_to_output"}}, "no subtypes"),
        ({"priors.json": lambda p: p | {"fine_to_output": {**p["fine_to_output"], "IIL": "IIn"}}}, "does not name"),
    ],
)
def test_a_package_with_a_wrong_file_is_refused(files, tmp_path, changes, message):
    path = write(tmp_path / "package", files, **changes)
    with pytest.raises(ValueError, match=f"model package {path}: .*{message}"):
        read_package(path)


def test_whole_fusion_weights_are_read(files, tmp_path):
    path = write(tmp_path / "package", files, **{"model_config.json": section("fusion", "fit_weight", 1)})
    assert read_package(path).config["fusion"]["fit_weight"] == 1


def test_a_damaged_package_or_a_wrong_fingerprint_is_refused(files, tmp_path):
    path = write(tmp_path / "package", files)
    (path / "MODEL_CARD.md").write_text("changed")
    with pytest.raises(ValueError, match="MODEL_CARD.md is missing or does not match its checksum"):
        read_package(path)
    (path / "comparison.pt").unlink()
    with pytest.raises(ValueError, match="the package lacks comparison.pt"):
        read_package(path)
    with pytest.raises(FileNotFoundError, match="no model package at"):
        read_package(tmp_path / "nothing.tar.gz")
    wrong = dict(files)
    wrong["package.json"] = json.dumps(json.loads(wrong["package.json"]) | {"fingerprint": "0" * 64}).encode()
    wrong["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in wrong.items() if name != "SHA256SUMS"
    ).encode()
    other = tmp_path / "wrong"
    other.mkdir()
    for name, data in wrong.items():
        (other / name).write_bytes(data)
    with pytest.raises(ValueError, match="its files do not match its fingerprint"):
        read_package(other)


def test_the_fingerprint_covers_every_file_but_the_card_and_the_checksums(files):
    settings = json.loads(files["model_config.json"])
    digests = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    identity = fingerprint(settings, digests)
    assert identity == json.loads(files["package.json"])["fingerprint"]
    for name in ("MODEL_CARD.md", "SHA256SUMS", "package.json"):
        assert fingerprint(settings, digests | {name: "0" * 64}) == identity
    for name in ("time_series_1.pt", "fit_templates.npz", "error_profile.npy", "priors.json"):
        assert fingerprint(settings, digests | {name: "0" * 64}) != identity


@pytest.mark.parametrize(
    "name, change, message",
    [
        ("light_curves.npz", {"classes": np.array(CLASSES[::-1])}, "not the model's"),
        ("light_curves.npz", {"psi2": -np.ones((15, 4, 3, 231))}, "negative spread"),
        ("light_curves.npz", {"mean": np.ones((15, 4, 3, 40))}, "not of the shape"),
        ("light_curves.npz", {"window": np.array([-30.0, np.nan])}, "not finite float64"),
        ("light_curves.npz", {"z_nodes": np.log1p([0.0, 1.0, 2.0])}, "do not increase over the redshift grid"),
        ("light_curves.npz", {"source": np.array("a file somewhere")}, "holds source, which this STRIDER does not"),
        ("fit_templates.npz", {"cls": np.full(47, 15)}, "classes the model does not have"),
        ("fit_templates.npz", {"wave": np.ones(70)}, "wavelengths of the 70 wavelength bins"),
        ("fit_templates.npz", {"rest_grid": np.log(1500.0) + np.arange(939) ** 1.1 * 0.003}, "even steps"),
        ("fit_templates.npz", {"native": PRISM["native"]}, "holds native but not all of native, resolution"),
        ("fit_templates.npz", PRISM | {"native": PRISM["native"][::-1]}, "native does not give the prism's pixels"),
        ("fit_templates.npz", PRISM | {"native": PRISM["native"][:, :150]}, "pixels centred in every wavelength bin"),
        ("fit_templates.npz", PRISM | {"resolution": PRISM["resolution"].T}, "resolution does not give the prism's R"),
        ("fit_templates.npz", PRISM | {"resolution": np.array([[9e3, 1.5e4], [100.0, 0.0]])}, "R above 0"),
        ("fit_errors.npz", {"f": np.full((15, 7), 0.05)}, "template error for each class and template phase"),
        ("fit_errors.npz", {"colour": np.float64(-0.1)}, "colour freedom"),
        ("comparison_templates.npz", {"bin": np.full(12, 5)}, "phase bins"),
    ],
)
def test_tables_out_of_their_bounds_are_refused(files, tmp_path, name, change, message):
    source = {
        "light_curves.npz": synthetic_package.light_curves,
        "fit_templates.npz": synthetic_package.fit_templates,
        "fit_errors.npz": lambda: {"f": np.full((15, 8), 0.05), "colour": np.float64(0.1)},
        "comparison_templates.npz": synthetic_package.comparison_templates,
    }[name]()
    files = files | {name: synthetic_package._npz_bytes(source | change)}
    with pytest.raises(ValueError, match=message):
        read_package(write(tmp_path / "package", files))


def test_the_prisms_pixels_and_resolution_may_be_added_to_the_fit_templates(files, tmp_path):
    import strider

    templates = synthetic_package._npz_bytes(synthetic_package.fit_templates() | PRISM)
    path = write(tmp_path / "package", files | {"fit_templates.npz": templates})
    added = read_package(path)
    assert all(np.array_equal(added.fit["templates"][key], PRISM[key]) for key in PRISM)
    assert added.info["fingerprint"] != read_package(ARCHIVE).info["fingerprint"]
    model, plain = strider.load_model(path), strider.load_model(ARCHIVE)
    assert not torch.equal(model.joint_fit._mu, plain.joint_fit._mu)


@pytest.mark.parametrize(
    "key, value",
    [
        ("range_scale", {"peak_mjd": {"IIP": 1.2}}),
        ("range_scale", {"peak_mjd": {"default": 1.0, "Iz": 1.2}}),
        ("range_scale", {"peak_mjd": {"default": 1.0, "IIP": -1.0}}),
        ("range_scale", {"peak_mjd": 0.0}),
        ("range_scale", {"peak_mjd ": 1.0}),
        ("range_scale", {"peak_mjd": 1.0, "sn_ia_x1": 1.0}),
        ("noise_scale_range", [[0.8, 1.1]]),
        ("noise_scale_range", [[1.1, 0.8], [0.65, 1.35]]),
        ("noise_scale_range", [[0.0, 1.1], [0.65, 1.35]]),
    ],
)
def test_derived_range_settings_out_of_their_bounds_are_refused(files, tmp_path, key, value):
    path = write(tmp_path / "package", files, **{"model_config.json": section("derived", key, value)})
    with pytest.raises(ValueError, match="range scales|noise-scale ranges"):
        read_package(path)


def test_range_scales_by_class_with_a_default_are_read():
    assert read_package(ARCHIVE).config["derived"]["range_scale"]["peak_mjd"] == {"default": 1.0, "IIP": 1.2}


@pytest.mark.parametrize(
    "change",
    [
        {"snr": np.full(200, 3.0)},
        {"snr": np.full(200, np.nan)},
        {"group": np.full(200, "dwarf nova")},
        {"spectra": np.zeros(9)},
    ],
)
def test_a_match_reference_without_each_transient_s_s_n_and_class_group_is_refused(files, tmp_path, change):
    files = files | {"match_reference.npz": synthetic_package._npz_bytes(synthetic_package.match_reference() | change)}
    with pytest.raises(ValueError, match="match_reference.npz does not give"):
        read_package(write(tmp_path / "package", files))


def test_a_match_reference_naming_the_groups_as_packages_before_0_5_0_did_is_read(files, tmp_path):
    from strider.posterior import FORMER_GROUPS

    former = {name: old for old, name in FORMER_GROUPS.items()}
    reference = synthetic_package.match_reference()
    reference["group"] = np.array([former.get(name, name) for name in reference["group"]])
    assert set(reference["group"]) >= set(FORMER_GROUPS)
    files = files | {"match_reference.npz": synthetic_package._npz_bytes(reference)}
    assert set(read_package(write(tmp_path / "package", files)).derived["reference"]["group"]) == set(
        reference["group"]
    )


def test_the_working_s_n_and_the_classes_without_an_edge_are_read_and_may_be_left_out(files, tmp_path):
    archived = read_package(ARCHIVE)
    assert archived.info["working_snr"] == synthetic_package.WORKING_SNR and "no_edge" not in archived.config["fit"]
    path = write(tmp_path / "given", files, **{"model_config.json": section("fit", "no_edge", ["IIP", "Ic"])})
    assert read_package(path).config["fit"]["no_edge"] == ["IIP", "Ic"]
    drop = {"package.json": lambda info: {key: value for key, value in info.items() if key != "working_snr"}}
    assert "working_snr" not in read_package(write(tmp_path / "bare", files, **drop)).info


@pytest.mark.parametrize("value", [["IIP", "IIP"], ["Ia", "dwarf nova"], "IIP", [1]])
def test_classes_without_an_edge_must_be_classes_of_the_model_each_once(files, tmp_path, value):
    path = write(tmp_path / "package", files, **{"model_config.json": section("fit", "no_edge", value)})
    with pytest.raises(ValueError, match="fit.no_edge is .*; it must list classes of the model, each once"):
        read_package(path)


WORKING = synthetic_package.WORKING_SNR


@pytest.mark.parametrize(
    "value",
    [
        {name: snr for name, snr in WORKING.items() if name != "Ia"},  # a class left out
        WORKING | {"dwarf nova": 1.0},
        WORKING | {"Ia": -1.0},
        WORKING | {"Ia": "1"},
        WORKING | {"Ia": float("nan")},
        [1.0],
    ],
)
def test_working_s_n_must_be_given_for_every_class_of_the_model_and_not_negative(files, tmp_path, value):
    path = write(tmp_path / "package", files, **{"package.json": lambda info: info | {"working_snr": value}})
    with pytest.raises(ValueError, match="working_snr must give every class of the model an S/N"):
        read_package(path)


def test_the_networks_must_match_their_priors_and_start_each_class_together(files, tmp_path):
    lacking = {name: data for name, data in files.items() if name != "time_series_1.pt"}
    with pytest.raises(ValueError, match=r"networks \[0\] and priors for 2"):
        read_package(write(tmp_path / "lacking", lacking))
    extra = files | {"time_series_2.pt": files["time_series_0.pt"]}
    with pytest.raises(ValueError, match=r"networks \[0, 1, 2\] and priors for 2"):
        read_package(write(tmp_path / "extra", extra))
    priors = synthetic_package.series_priors()
    priors[1, CLASSES.index("IIP"), 0] = 0.01  # the second network starts IIP earlier
    shifted = files | {"time_series_priors.npy": synthetic_package._npy_bytes(priors)}
    with pytest.raises(ValueError, match="starts a class at different redshifts"):
        read_package(write(tmp_path / "shifted", shifted))
    priors[1, CLASSES.index("IIP"), 0] = -1.0
    negative = files | {"time_series_priors.npy": synthetic_package._npy_bytes(priors)}
    with pytest.raises(ValueError, match="time_series_priors.npy does not give each network a prior"):
        read_package(write(tmp_path / "negative", negative))
    bad = files | {"time_series_error_profile.npy": synthetic_package._npy_bytes(np.zeros(70))}
    with pytest.raises(ValueError, match="time_series_error_profile.npy does not give a positive error"):
        read_package(write(tmp_path / "profile", bad))


def test_a_package_too_big_to_hold_in_memory_is_refused_before_it_is_read(files, tmp_path, monkeypatch):
    import tarfile

    path = write(tmp_path / "package", files)
    monkeypatch.setattr(package, "MAX_BYTES", 10**6)  # the test package holds 1.9 MB
    monkeypatch.setattr(tarfile.TarFile, "extractfile", lambda *args: pytest.fail("the archive was read"))
    monkeypatch.setattr(type(path), "read_bytes", lambda *args: pytest.fail("the directory was read"))
    for where in (ARCHIVE, path):
        with pytest.raises(ValueError, match=r"its files hold \d+\.\d+ GB, more than the 0.001 GB a package may"):
            read_package(where)


@pytest.mark.parametrize("name", ["brightness.npz", "salt_templates.npz"])
def test_a_file_this_strider_does_not_read_is_refused(files, tmp_path, name):
    with pytest.raises(ValueError, match=f"holds {name}, which this STRIDER does not read"):
        read_package(write(tmp_path / "package", files | {name: files["fit_errors.npz"]}))


def test_a_network_for_other_cells_is_refused_when_the_model_loads(files, tmp_path):
    import strider

    state = torch.load(io.BytesIO(files["time_series_0.pt"]), weights_only=True)
    state["valid"] = torch.ones_like(state["valid"])
    path = write(tmp_path / "package", files | {"time_series_0.pt": synthetic_package._torch_bytes(state)})
    with pytest.raises(ValueError, match=f"model package {path}: .*trained on other classes and redshifts"):
        strider.load_model(path)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda content: content | {"fusion": [0.35, 0.6]}, "settings by section"),
        (section("derived", "range_scale", [1.0]), "range scales"),
    ],
)
def test_a_config_whose_sections_are_not_what_they_should_be_is_damaged(files, tmp_path, change, message):
    path = write(tmp_path / "package", files, **{"model_config.json": change})
    with pytest.raises(ValueError, match=f"{message}.*damaged"):
        read_package(path)
