"""A tiny synthetic model package for the tests: the released design at toy size, with seeded random weights.

Its results mean nothing. ``python -m strider.tests.synthetic_package`` writes ``ARCHIVE``, and the results of the
bundled example for it, which ``strider check`` compares, in ``strider/data/example_expected.json``.
"""

import gzip
import hashlib
import io
import json
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import torch

from strider.package import FORMAT, FORMAT_VERSION, INPUT_SETTINGS, fingerprint
from strider.posterior import cell_widths, prior_change, redshift_grid
from strider.preprocess import ROW_EDGES

NAME, VERSION = "strider-synthetic-test", "2.0"
ARCHIVE = Path(__file__).parent / "data" / f"{NAME}-{VERSION}.tar.gz"
CLASSES = ["Ia", "91bg", "Iax", "IIP", "IIL", "IIn", "IIb", "Ib", "Ic", "Ic-BL", "SLSN", "TDE", "ILOT", "KN", "PISN"]
CORE_COLLAPSE = ("IIP", "IIL", "IIn", "IIb", "Ib", "Ic", "Ic-BL")
CELLS = 40
ROWS = np.sqrt(ROW_EDGES[1:] * ROW_EDGES[:-1])
PROFILE = (ROWS / ROW_EDGES[0]) ** -2.25  # the fit's error profile, falling to the red as the prism's errors do
WITH_TEMPLATES = ("Ia", "IIP", "Ic")  # the classes the joint fit and the comparison have templates of
NETWORKS = 2
SERIES_START = 0.5  # the networks' core-collapse classes start here; the training prior's at 0


def config():
    """``model_config.json``: toy model settings, with the fixed settings of the fit, the wavelength bins and the
    derived outputs as this STRIDER implements them."""
    from strider.derived import SETTINGS as DERIVED
    from strider.spectral_fit import SETTINGS

    return {
        "model": {
            "classes": CLASSES,
            "redshift_min": 0.0,
            "redshift_max": 3.0,
            "redshift_bins": CELLS,
            "redshift_prior": "flat_z",
            "redshift_spacing": "log1p",
        },
        "fusion": {
            "fit_weight": 0.35,
            "time_series_weight": 0.6,
            "free_brightness_ratio": 0.6,
            "exposure_scale": 10000.0,
            "class_floor": 7.0,
        },
        "class_confidence": {"high": 5, "medium": 2},
        "fit": SETTINGS,
        "inputs": INPUT_SETTINGS,
        "derived": DERIVED
        | {
            "template_av": 0.1,
            "colour_spread": {"Ia": 0.0, "IIP": 0.3, "Ic": 0.5},
            "colour_spread_default": 0.4,
            "sn_ia_x1": [-1.0, 0.0, 1.0],
            "range_scale": {"peak_mjd": {"default": 1.0, "IIP": 1.2}, "sn_ia_x1": 1.0, "sn_ia_c": {"default": 1.0}},
            "noise_scale_range": [[0.8, 1.1], [0.65, 1.35]],
        },
    }


def priors():
    """A training prior flat in z, without KN below z = 1, and a survey prior with more objects at low z."""
    shares = dict(zip(CLASSES, [30.0, 1.0, 1.0, 20.0, 4.0, 5.0, 8.0, 6.0, 6.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]))
    edges = [0.0, 1.0, 3.0]
    training = {
        "class_fraction": dict.fromkeys(CLASSES, 1.0),
        "redshift_edges": edges,
        "redshift_density": {name: [0.0, 1.0] if name == "KN" else [1.0, 1.0] for name in CLASSES},
    }
    survey = {"class_fraction": shares, "redshift_edges": edges, "redshift_density": dict.fromkeys(CLASSES, [2.0, 1.0])}
    return {
        "fine_to_output": {name: name for name in CLASSES},
        "training_population": training | {"fine": training},
        "survey": survey | {"fine": survey, "description": "a synthetic survey: more objects at low redshift"},
    }


def trained():
    """(classes, z) the classes and redshifts with training transients."""
    grid = redshift_grid(config()["model"])
    return np.isfinite(prior_change(priors(), CLASSES, grid.astype(np.float64), cell_widths(grid))["training"])


def fit_templates():
    """Two templates of each of `WITH_TEMPLATES`, each a spectrum at eight phases, smooth with two broad features; one
    template's spectrum at one phase inside its range is missing."""
    rest_grid = np.arange(np.log(1500.0), np.log(25000.0), 0.003)
    centres = np.array([-20.0, -10.0, 0.0, 10.0, 20.0, 40.0, 70.0, 100.0])
    lam = np.exp(rest_grid)
    cls, template, knot, rest = [], [], [], []
    for n, name in enumerate(WITH_TEMPLATES):
        for t in range(2):
            for b in range(len(centres)):
                if (n, t, b) == (1, 0, 3):
                    continue
                width = 250.0 + 150.0 * t + 10.0 * b
                bumps = sum(np.exp(-0.5 * ((lam - at) / width) ** 2) for at in (4000.0 + 900 * n, 6600.0 - 400 * n))
                cls.append(CLASSES.index(name)), template.append(t), knot.append(b)
                rest.append((lam / 5000.0) ** (-1.0 + 0.5 * n - 0.01 * b) * (1 + 0.6 * bumps))
    return {
        "cls": np.array(cls),
        "template": np.array(template),
        "bin": np.array(knot),
        "rest": np.array(rest, np.float32),
        "rest_grid": rest_grid,
        "centres": centres,
        "edges": np.r_[-25.0, 0.5 * (centres[1:] + centres[:-1]), 115.0],
        "wave": ROWS,
    }


def salt_templates():
    """The SN Ia templates for the stretch: three, each the fit's first SN Ia template scaled in flux by 1 + 0.05 x1."""
    library = fit_templates()
    first = (library["cls"] == 0) & (library["template"] == 0)
    rest = np.concatenate([library["rest"][first] * (1.0 + 0.05 * x1) for x1 in (-1.0, 0.0, 1.0)])
    count = int(first.sum())
    return library | {
        "cls": np.zeros(3 * count, int),
        "template": np.repeat(np.arange(3), count),
        "bin": np.tile(library["bin"][first], 3),
        "rest": rest.astype(np.float32),
    }


def template_names():
    """Names for some of the templates; the others are named by their class and number."""
    return {"0": "SALT3 x1 0, c 0", "3000001": "SN 2013by", "8000000": "SN 1994I"}


def match_reference(seed=3):
    """The reference transients' match scores, standard normal as a good fit's are, with their S/N (4 to 60) and
    their answers' class groups."""
    from strider.posterior import class_groups

    rng = np.random.default_rng(seed)
    groups = np.array(class_groups(CLASSES))[rng.integers(0, len(CLASSES), 200)]
    return {
        "spectra": rng.standard_normal(200),
        "light_curve": rng.standard_normal(200),
        "snr": rng.uniform(4.0, 60.0, 200),
        "group": groups,
    }


def light_curves():
    """Each class's light curve in four bands from -30 to +200 rest days, the same at every redshift node, rising and
    fading at its own pace."""
    days = np.arange(-30.0, 200.0 + 1e-9)
    nodes = np.linspace(0.0, np.log1p(3.0), 3)
    rise = 10.0 + np.arange(len(CLASSES))[:, None]
    fall = 20.0 + 3.0 * np.arange(len(CLASSES))[:, None]
    shape = np.where(days < 0, np.exp(-0.5 * (days / rise) ** 2), np.exp(-days / fall))
    colour = np.array([1.0, 0.8, 0.6, 0.4])
    mean = 0.25 * colour[None, :, None, None] * shape[:, None, None, :] * np.ones((1, 1, len(nodes), 1))
    return {
        "classes": np.array(CLASSES),
        "z_nodes": nodes,
        "window": np.array([-30.0, 200.0]),
        "mean": mean,
        "psi2": (0.1 * mean) ** 2,
        "loadings": np.zeros((*mean.shape, 2)),
        "band_edges": np.array([7500.0, 9340.0, 11620.0, 14460.0, 18000.0]),
        "profile_wavelength": np.geomspace(7400.0, 18300.0, 60),
        "profile_sigma": np.ones(60),
    }


def comparison_templates(seed=0):
    """Two templates in two phase bins for each of `WITH_TEMPLATES`, smooth with random lines."""
    rng = np.random.default_rng(seed)
    wavelength = np.exp(np.log(1800.0) + 0.002 * np.arange(1165))
    count = 4 * len(WITH_TEMPLATES)
    lines = rng.uniform(3000.0, 15000.0, (count, 6))
    rest = 1.0 + 0.3 * np.sin(wavelength / rng.uniform(400.0, 900.0, (count, 1)) + rng.uniform(0, 6, (count, 1)))
    rest += (rng.uniform(-1, 2, (count, 6, 1)) * np.exp(-0.5 * ((wavelength - lines[..., None]) / 80.0) ** 2)).sum(1)
    return {
        "rest": rest.astype(np.float32),
        "cls": np.repeat([CLASSES.index(name) for name in WITH_TEMPLATES], 4),
        "template": np.tile([0, 0, 1, 1], len(WITH_TEMPLATES)),
        "bin": np.tile([0, 1], 2 * len(WITH_TEMPLATES)),
        "edges": np.array([-10.0, 0.0, 20.0]),
        "wave": ROWS,
    }


def comparison_state(seed=0):
    """The template similarity's encoder at toy size, with seeded random weights."""
    from strider.comparison import _Encoder

    torch.manual_seed(seed)
    module = torch.nn.Module()
    module.encoder = _Encoder(pixels=70, hidden=16, gate=8, tokens=10, size=7, local=8, width=4)
    module.log_scale = torch.nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))
    with torch.no_grad():
        module.encoder.position.normal_(0.0, 0.3)
    return {key: value.clone() for key, value in module.state_dict().items()}


def series_state(seed):
    """One time-series network at toy size, with seeded random weights, for the classes and redshifts with training
    transients."""
    from strider.timeseries import _SeriesNetwork

    torch.manual_seed(seed)
    network = _SeriesNetwork(
        inputs=210,
        hidden=16,
        width=8,
        layers=1,
        heads=4,
        feedforward=16,
        head_width=16,
        channels=4,
        periods=9,
        trained=trained(),
    )
    with torch.no_grad():
        network.freq.copy_(torch.tensor(2 * np.pi / 2.0 ** np.arange(1, 10)))
        for parameter in (network.query, network.stack_type, network.weight.weight, *network.conv[-1].parameters()):
            parameter.normal_(0.0, 0.3)
    return network.state_dict()


def series_priors(seed=2):
    """Each network's training prior: random on the trained classes and redshifts, the core-collapse classes only
    from `SERIES_START`."""
    rng = np.random.default_rng(seed)
    grid = redshift_grid(config()["model"])
    late = np.isin(CLASSES, CORE_COLLAPSE)[:, None] & (grid < SERIES_START)[None]
    prior = (0.5 + rng.random((NETWORKS, len(CLASSES), CELLS))) * (trained() & ~late)
    return (prior / prior.sum((1, 2), keepdims=True)).astype(np.float32)


def package_files():
    """Every file of the package, by name."""
    files = {
        "priors.json": _json_bytes(priors()),
        "redshift_grid.npy": _npy_bytes(redshift_grid(config()["model"])),
        "fit_templates.npz": _npz_bytes(fit_templates()),
        "light_curves.npz": _npz_bytes(light_curves()),
        "fit_errors.npz": _npz_bytes({"f": np.full((len(CLASSES), 8), 0.05), "colour": np.float64(0.1)}),
        "error_profile.npy": _npy_bytes(PROFILE),
        "comparison.pt": _torch_bytes(comparison_state()),
        "comparison_templates.npz": _npz_bytes(comparison_templates()),
        "time_series_priors.npy": _npy_bytes(series_priors()),
        "time_series_error_profile.npy": _npy_bytes(0.9 * PROFILE),
        "salt_templates.npz": _npz_bytes(salt_templates()),
        "salt_colour_law.npz": _npz_bytes(
            {"wave": np.linspace(1500.0, 26000.0, 400), "colorlaw": np.linspace(1.5, -1.0, 400)}
        ),
        "template_names.json": _json_bytes(template_names()),
        "match_reference.npz": _npz_bytes(match_reference()),
        "model_config.json": _json_bytes(config()),
    }
    files |= {f"time_series_{k}.pt": _torch_bytes(series_state(k)) for k in range(NETWORKS)}
    return finished(files)


def finished(files, info=None):
    """The files with ``package.json`` (``info`` updated with the fingerprint, if given), the card and
    ``SHA256SUMS`` made from the others."""
    skipped = ("package.json", "MODEL_CARD.md", "SHA256SUMS")
    files = {name: data for name, data in files.items() if name not in skipped}
    settings = json.loads(files["model_config.json"])
    digests = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    model = settings["model"]
    info = info or {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "name": NAME,
        "version": VERSION,
        "classes": model["classes"],
        "redshift_grid": {
            "minimum": model["redshift_min"],
            "maximum": model["redshift_max"],
            "bins": model["redshift_bins"],
            "spacing": model["redshift_spacing"],
            "prior_measure": model["redshift_prior"],
        },
        "provenance": {},
    }
    files["package.json"] = _json_bytes(info | {"fingerprint": fingerprint(settings, digests)})
    files["MODEL_CARD.md"] = f"# {NAME} (version {VERSION})\n\nA synthetic model for the tests.\n".encode()
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())
    ).encode()
    return files


def write_archive(path=ARCHIVE):
    """Write the package as ``<name>-<version>.tar.gz`` with fixed dates and owners, so that it is reproducible on one
    machine. On another the bytes may differ: its maths round the last digits differently, and torch.save marks each
    file with a hash of the file names that differs between C++ libraries."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, data in sorted(package_files().items()):
            member = tarfile.TarInfo(f"{NAME}-{VERSION}/{name}")
            member.size, member.mode = len(data), 0o644
            archive.addfile(member, io.BytesIO(data))
    zipped = io.BytesIO()
    with gzip.GzipFile(fileobj=zipped, mode="wb", mtime=0) as out:  # gzip.compress names the OS before Python 3.13
        out.write(buffer.getvalue())
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(zipped.getvalue())
    return Path(path)


def write_directory(directory, files, **changes):
    """The package with its JSON files changed, written to a directory; the fingerprint and checksums follow."""
    files = dict(files)
    for name, change in changes.items():
        files[name] = json.dumps(change(json.loads(files[name]))).encode()
    files = finished(files, json.loads(files["package.json"]) if "package.json" in changes else None)
    directory.mkdir()
    for name, data in files.items():
        (directory / name).write_bytes(data)
    return directory


def _json_bytes(value):
    return json.dumps(value, indent=1, sort_keys=True).encode() + b"\n"


def _torch_bytes(value):
    buffer = io.BytesIO()
    torch.save(value, buffer)
    return buffer.getvalue()


def _npy_bytes(array):
    buffer = io.BytesIO()
    np.lib.format.write_array(buffer, np.asanyarray(array), allow_pickle=False)
    return buffer.getvalue()


def _npz_bytes(arrays):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, array in arrays.items():
            archive.writestr(zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0)), _npy_bytes(array))
    return buffer.getvalue()


def write_expected(path=ARCHIVE):
    """Store the results of the bundled example for the package at ``path``, by its fingerprint."""
    import strider
    from strider.cli import EXAMPLE, example_results
    from strider.io import read_spectra

    expected = Path(__file__).parents[1] / "data" / "example_expected.json"
    stored = json.loads(expected.read_text()) if expected.exists() else {}
    model = strider.load_model(path)
    entry = example_results(model.classify_many(read_spectra(EXAMPLE)))
    stored = {key: value for key, value in stored.items() if value["model"] != model.name}  # another build's
    stored[model.fingerprint] = {"model": model.name} | entry
    expected.write_text(json.dumps(stored, indent=1) + "\n")
    return expected


def write_layout_examples():
    """Write the bundled example in two other layouts a pipeline may give: one row per pixel, with each spectrum's
    ``spectrum_id`` (``example_by_pixel.parquet``); and one row per spectrum with names of its own, wavelength in
    microns and flux per unit frequency (``example_own_names.parquet``, read with ``--columns
    object_id=SNID,wavelength=lam,error=flux_error --wavelength-unit micron --flux-density f_nu``)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from strider.io import EXAMPLE, SPEED_OF_LIGHT, read_spectra

    data = Path(__file__).parents[1] / "data"
    pixels = {name: [] for name in ("object_id", "spectrum_id", "mjd", "wavelength", "flux", "error", "mask")}
    spectra = []
    for key, transient in read_spectra(EXAMPLE).items():
        for n, spectrum in enumerate(transient.spectra):
            size = len(spectrum.flux)
            mask = np.zeros(size, bool) if spectrum.mask is None else spectrum.mask
            for name, values in (
                ("object_id", [key] * size),
                ("spectrum_id", [n] * size),
                ("mjd", [spectrum.mjd] * size),
            ):
                pixels[name] += values
            for name, values in (
                ("wavelength", spectrum.wavelength),
                ("flux", spectrum.flux),
                ("error", spectrum.error),
            ):
                pixels[name] += values.tolist()
            pixels["mask"] += mask.tolist()
            to_f_nu = spectrum.wavelength**2 / SPEED_OF_LIGHT
            spectra.append(
                {
                    "SNID": key,
                    "mjd": spectrum.mjd,
                    "lam": (spectrum.wavelength / 1e4).tolist(),
                    "flux": (spectrum.flux * to_f_nu).tolist(),
                    "flux_error": (spectrum.error * to_f_nu).tolist(),
                    "mask": None if spectrum.mask is None else spectrum.mask.tolist(),
                }
            )
    pq.write_table(pa.table(pixels), data / "example_by_pixel.parquet")
    pq.write_table(pa.Table.from_pylist(spectra), data / "example_own_names.parquet")
    return data / "example_by_pixel.parquet", data / "example_own_names.parquet"


if __name__ == "__main__":
    print(write_archive())
    print(write_expected())
    print(*write_layout_examples(), sep="\n")
