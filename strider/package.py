"""Reading a STRIDER model package, a directory or its ``.tar.gz``, and checking it; `strider.Model` is built from the
checked `Package`. docs/models.rst describes the models.

A package is refused unless every check passes: each file matches its checksum in ``SHA256SUMS``, the format is one
this STRIDER reads, the fingerprint matches the files, every declared setting is one this STRIDER implements, with
the value it fixes (`implemented`), and every file is for the model's classes, wavelength bins and redshifts.
`REQUIRED`, `OPTIONAL` and `ARRAYS` list the files of a package, and `OPTIONAL_ARRAYS` the arrays a file may add.

``package.json`` may give every class's working S/N, ``working_snr``: the S/N per 100 Å from which the class was
shown to be classified reliably in simulations, null where none was (or too few simulated transients). Like the rest of
``package.json`` it is not part of the fingerprint, as it changes no number of a result. ``model_config.json`` may give
``fit.no_edge``, the classes whose templates the light-curve score reads only at their own phases.
``fit_templates.npz`` may hold the prism's ``native`` pixels and its ``resolution``, both or neither; with them the
joint fit puts its templates in the wavelength bins as the prism sees them (`strider.spectral_fit.template_rows`).
"""

import hashlib
import io
import json
import numbers
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import preprocess
from .posterior import redshift_grid

__all__ = [
    "Package",
    "read_package",
    "read_card",
    "fingerprint",
    "implemented",
    "training_starts",
    "FORMAT",
    "FORMAT_VERSION",
    "FORMAT_VERSIONS",
    "INPUT_SETTINGS",
]

# FORMAT_VERSION is the newest; this STRIDER reads every version in FORMAT_VERSIONS
FORMAT, FORMAT_VERSION, FORMAT_VERSIONS = "strider-model-package", 4, (4,)
REQUIRED = (
    "package.json",
    "model_config.json",
    "priors.json",
    "redshift_grid.npy",
    "fit_templates.npz",
    "light_curves.npz",
    "fit_errors.npz",
    "error_profile.npy",
    "comparison.pt",
    "comparison_templates.npz",
    "time_series_priors.npy",
    "time_series_error_profile.npy",
    "template_names.json",
    "MODEL_CARD.md",
    "SHA256SUMS",
)
OPTIONAL = ("match_reference.npz",)
NETWORK = re.compile(r"time_series_(\d+)\.pt")  # one file per network, numbered from 0
UNFINGERPRINTED = ("package.json", "MODEL_CARD.md", "SHA256SUMS")  # the fingerprint covers every other file
# the arrays each file holds, and no others
ARRAYS = {
    "fit_templates.npz": ("cls", "template", "bin", "rest", "rest_grid", "centres", "edges", "wave"),
    "light_curves.npz": (
        "classes",
        "z_nodes",
        "window",
        "mean",
        "psi2",
        "loadings",
        "band_edges",
        "profile_wavelength",
        "profile_sigma",
    ),
    "fit_errors.npz": ("f", "colour"),
    "comparison_templates.npz": ("cls", "template", "bin", "rest", "edges", "wave"),
    "match_reference.npz": ("spectra", "light_curve", "snr", "group"),
}
# the arrays a file may hold besides, all or none: the prism's native pixels (2, pixels: observed Å edges) and its
# resolution (2, points: observed Å, R)
OPTIONAL_ARRAYS = {"fit_templates.npz": ("native", "resolution")}
RANGED = ("peak_mjd",)  # the quantities whose 68% ranges a model may scale
UNSTATED = ("fit.no_edge",)  # the settings a package may leave out: no class then
MAX_BYTES = 2 * 10**9  # the most a package's files may hold, as they are read into memory
UPGRADE = "Upgrade STRIDER (git pull, then pip install .), or use a model package made for this version"
DAMAGED = "the package is damaged. Download it again"
ANY = None
# the wavelength bins and input rules every part reads (`strider.preprocess`), fixed in code
INPUT_SETTINGS = {
    "wavelength_min": float(preprocess.ROW_EDGES[0]),
    "wavelength_max": float(preprocess.ROW_EDGES[-1]),
    "rows": len(preprocess.ROW_EDGES) - 1,
    "minimum_pixels": preprocess.MINIMUM_PIXELS,
    "minimum_rows": preprocess.MINIMUM_ROWS,
    "level_min": preprocess.LEVEL_RANGE[0],
    "level_max": preprocess.LEVEL_RANGE[1],
    "level_coverage": preprocess.BAND_COVER,
    "vast_error": preprocess.VAST_ERROR,
    "vast_snr": preprocess.VAST_SNR,
}


def implemented():
    """The ``section.name`` keys a package's ``model_config.json`` may declare, with the value this STRIDER fixes for
    each (ANY for any value); any other key is refused, and each but those of `UNSTATED` is needed."""
    from .derived import SETTINGS as DERIVED
    from .spectral_fit import SETTINGS

    fixed = {f"fit.{name}": (value,) for name, value in SETTINGS.items()}
    fixed |= {f"inputs.{name}": (value,) for name, value in INPUT_SETTINGS.items()}
    fixed |= {f"derived.{name}": (value,) for name, value in DERIVED.items()}
    return {
        "model.classes": ANY,
        "model.redshift_min": ANY,
        "model.redshift_max": ANY,
        "model.redshift_bins": ANY,
        "model.redshift_prior": ("flat_z", "flat_log1p"),
        "model.redshift_spacing": ("log1p", "linear"),
        "fusion.fit_weight": ANY,
        "fusion.time_series_weight": ANY,
        "fusion.free_brightness_ratio": ANY,
        "fusion.exposure_scale": ANY,
        "fusion.class_floor": ANY,
        "fit.no_edge": ANY,
        "class_confidence.high": ANY,
        "class_confidence.medium": ANY,
        "derived.range_scale": ANY,
        "derived.noise_scale_range": ANY,
    } | fixed


@dataclass
class Package:
    """A checked model package.

    path: where it was read from
    info, config, priors: the contents of ``package.json``, ``model_config.json`` and ``priors.json``
    card: the model card
    redshift_grid: the grid redshifts
    fit: the joint spectral fit's ``templates``, ``light_curves`` and ``errors`` (dicts of arrays) and error ``profile``
    comparison: the template similarity's ``state`` and ``templates``
    time_series: the networks' ``states``, training ``priors`` (networks, classes, z) and error ``profile``
    derived: the derived outputs' template ``names`` and ``reference`` scores
    files_sha256: the sha256 of ``SHA256SUMS``, which identifies every file of the package
    """

    path: Path
    info: dict
    config: dict
    priors: dict
    card: str
    redshift_grid: np.ndarray
    fit: dict
    comparison: dict
    time_series: dict
    derived: dict
    files_sha256: str = ""

    @property
    def format_version(self) -> int:
        return self.info["format_version"]


def fingerprint(config, digests):
    """The model's identity: the sha256 of the canonical JSON of its declared config and of the sha256 of each of its
    other files but ``package.json``, ``MODEL_CARD.md`` and ``SHA256SUMS``, given by name in ``digests``."""
    skipped = (*UNFINGERPRINTED, "model_config.json")
    identity = {"model_config": config} | {name: digests[name] for name in sorted(digests) if name not in skipped}
    text = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_package(path):
    """Read and check the model package at ``path``, a directory or its ``.tar.gz``. Raises FileNotFoundError if
    there is none, and ValueError, saying which file is wrong and what to do, if a check fails."""
    path = Path(path)
    files = _read_files(path)
    try:
        return _check(path, files)
    except KeyError as error:
        raise ValueError(f"model package {path}: the entry {error} is missing; {DAMAGED}") from None
    except ValueError as error:
        raise ValueError(f"model package {path}: {error}") from None


def read_card(path):
    """The model card of the package at ``path``, a directory or its ``.tar.gz``, unchecked."""
    files = _read_files(Path(path))
    if "MODEL_CARD.md" not in files:
        raise ValueError(f"model package {path} has no model card; {DAMAGED}")
    return files["MODEL_CARD.md"].decode("utf-8")


def _check(path, files):
    import torch

    try:
        info = json.loads(files["package.json"])
    except (KeyError, ValueError):
        info = {}
    info = info if isinstance(info, dict) else {}
    version = info.get("format_version")
    if info.get("format") != FORMAT or version not in FORMAT_VERSIONS:
        raise ValueError(
            f"the package has format {info.get('format')!r} {version!r}, and this STRIDER reads {FORMAT!r} "
            f"{' or '.join(map(str, FORMAT_VERSIONS))}. " + UPGRADE
        )
    digests = _check_files(files)
    config = json.loads(files["model_config.json"])
    if fingerprint(config, digests) != info["fingerprint"]:
        raise ValueError("its files do not match its fingerprint; " + DAMAGED)
    _check_implemented(config)
    weights = list(config["fusion"].values())
    if not all(_number(weight) and weight > 0.0 for weight in weights):
        raise ValueError(f"model_config.json has the fusion weights {weights}, which must be positive; " + DAMAGED)
    levels = config["class_confidence"]
    if not (all(_number(level) and level > 0 for level in levels.values()) and levels["high"] > levels["medium"]):
        raise ValueError(
            f"model_config.json has the class-confidence levels {levels}, which must be positive, high above "
            "medium; " + DAMAGED
        )
    grid = np.load(io.BytesIO(files["redshift_grid.npy"]), allow_pickle=False)
    if not np.array_equal(grid, redshift_grid(config["model"])):
        raise ValueError("redshift_grid.npy does not match model_config.json; " + DAMAGED)
    if info["redshift_grid"]["prior_measure"] != config["model"]["redshift_prior"]:
        raise ValueError("package.json and model_config.json give different redshift prior measures; " + DAMAGED)
    classes = config["model"]["classes"]
    if info["classes"] != classes or len(set(classes)) != len(classes):
        raise ValueError(
            f"package.json has the classes {info['classes']} and model_config.json {classes}, which must be the "
            "same, each once; " + DAMAGED
        )
    if classes[0] != "Ia":
        raise ValueError(f"model_config.json's first class is {classes[0]!r}; it must be Ia; " + DAMAGED)
    no_edge = config["fit"].get("no_edge", [])
    if not (isinstance(no_edge, list) and _distinct_classes(no_edge, classes)):
        raise ValueError(
            f"model_config.json's fit.no_edge is {no_edge!r}; it must list classes of the model, each once; " + DAMAGED
        )
    working = info.get("working_snr", dict.fromkeys(classes))
    if not (
        isinstance(working, dict)
        and set(working) == set(classes)
        and all(value is None or (_number(value) and value >= 0) for value in working.values())
    ):
        raise ValueError(
            "package.json's working_snr must give every class of the model an S/N per 100 Å of 0 or more, or null; "
            + DAMAGED
        )
    priors = json.loads(files["priors.json"])
    if "fine_to_output" not in priors:
        raise ValueError("priors.json has no subtypes, which this STRIDER needs. " + UPGRADE)
    if set(priors["fine_to_output"].values()) != set(classes):
        raise ValueError("priors.json does not name the model's classes; " + DAMAGED)
    arrays = {name: _arrays(name, files[name]) for name in ARRAYS if name in files}
    rows = INPUT_SETTINGS["rows"]
    fit = {
        "templates": arrays["fit_templates.npz"],
        "light_curves": arrays["light_curves.npz"],
        "errors": arrays["fit_errors.npz"],
        "profile": _profile("error_profile.npy", files, rows),
    }
    _check_fit(fit, classes, grid)
    comparison = {
        "state": torch.load(io.BytesIO(files["comparison.pt"]), map_location="cpu", weights_only=True),
        "templates": arrays["comparison_templates.npz"],
    }
    _check_templates("comparison_templates.npz", comparison["templates"], classes, rows)
    priors_of_networks = np.load(io.BytesIO(files["time_series_priors.npy"]), allow_pickle=False)
    _check_time_series(priors_of_networks, files, classes, len(grid))
    time_series = {
        "states": [
            torch.load(io.BytesIO(files[f"time_series_{k}.pt"]), map_location="cpu", weights_only=True)
            for k in range(len(priors_of_networks))
        ],
        "priors": priors_of_networks.astype(np.float64),
        "profile": _profile("time_series_error_profile.npy", files, rows),
    }
    derived = {
        "names": json.loads(files["template_names.json"]),
        "reference": arrays.get("match_reference.npz"),
    }
    _check_derived(derived, config["derived"], classes)
    return Package(
        path=path,
        info=info,
        config=config,
        priors=priors,
        card=files["MODEL_CARD.md"].decode("utf-8"),
        redshift_grid=grid,
        fit=fit,
        comparison=comparison,
        time_series=time_series,
        derived=derived,
        files_sha256=hashlib.sha256(files["SHA256SUMS"]).hexdigest(),
    )


def _read_files(path):
    """The package's files by name, from a directory or a ``.tar.gz``, leaving out hidden files (``.DS_Store``)."""
    if path.is_dir():
        items = [item for item in path.iterdir() if item.is_file() and not item.name.startswith(".")]
        _check_size(path, sum(item.stat().st_size for item in items))
        return {item.name: item.read_bytes() for item in items}
    if not path.is_file():
        raise FileNotFoundError(f"no model package at {path}")
    with tarfile.open(path, "r:gz") as archive:
        members = [member for member in archive.getmembers() if not Path(member.name).name.startswith(".")]
        parts = [Path(member.name).parts for member in members]
        if len({part[0] for part in parts}) != 1 or any(len(part) > 2 for part in parts):
            raise ValueError(f"model package {path}: the archive should hold a single directory; {DAMAGED}")
        members = [member for member in members if member.isfile()]  # a link is not read, so it counts as missing
        _check_size(path, sum(member.size for member in members))
        return {Path(m.name).name: archive.extractfile(m).read() for m in members}


def _check_size(path, size):
    if size > MAX_BYTES:
        raise ValueError(
            f"model package {path}: its files hold {size / 1e9:.3g} GB, more than the {MAX_BYTES / 1e9:.3g} GB a "
            f"package may; {DAMAGED}"
        )


def _check_files(files):
    """Check every file against SHA256SUMS, which must list each of them; return the listed sha256 by name."""
    missing = [name for name in REQUIRED if name not in files]
    if missing:
        raise ValueError(f"the package lacks {', '.join(missing)}; {DAMAGED}")
    listed = {}
    for line in files["SHA256SUMS"].decode("utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            listed[name] = digest
    unlisted = sorted(set(files) - set(listed) - {"SHA256SUMS"})
    if unlisted:
        raise ValueError(f"SHA256SUMS does not list {', '.join(unlisted)}; {DAMAGED}")
    for name, digest in listed.items():
        if name not in files or hashlib.sha256(files[name]).hexdigest() != digest:
            raise ValueError(f"{name} is missing or does not match its checksum; {DAMAGED}")
    known = {*REQUIRED, *OPTIONAL}
    unknown = sorted(set(files) - known - {name for name in files if NETWORK.fullmatch(name)})
    if unknown:
        raise ValueError(f"the package holds {', '.join(unknown)}, which this STRIDER does not read. " + UPGRADE)
    return listed


def _check_implemented(config):
    if not (isinstance(config, dict) and all(isinstance(values, dict) for values in config.values())):
        raise ValueError("model_config.json does not give its settings by section; " + DAMAGED)
    allowed_values = implemented()
    declared = {f"{section}.{name}": value for section, values in config.items() for name, value in values.items()}
    unknown = sorted(declared.keys() - allowed_values.keys())
    if unknown:
        raise ValueError(
            f"model_config.json uses {', '.join(unknown)}, which this STRIDER does not implement. " + UPGRADE
        )
    for key, allowed in allowed_values.items():
        if key not in declared:
            if key in UNSTATED:
                continue
            raise ValueError(f"model_config.json lacks {key}; " + DAMAGED)
        if allowed is not ANY and declared[key] not in allowed:
            raise ValueError(
                f"model_config.json has {key} = {declared[key]!r}; this STRIDER implements "
                f"{' or '.join(map(repr, allowed))}. " + UPGRADE
            )


def _arrays(name, data):
    """The arrays of an ``.npz`` file, which must be those `ARRAYS` lists for it, and all or none of those
    `OPTIONAL_ARRAYS` lists."""
    with np.load(io.BytesIO(data), allow_pickle=False) as found:
        arrays = {key: found[key] for key in found.files}
    missing = [key for key in ARRAYS[name] if key not in arrays]
    if missing:
        raise ValueError(f"{name} lacks {', '.join(missing)}; " + DAMAGED)
    optional = OPTIONAL_ARRAYS.get(name, ())
    extra = sorted(set(arrays) - set(ARRAYS[name]) - set(optional))
    if extra:
        raise ValueError(f"{name} holds {', '.join(extra)}, which this STRIDER does not read. " + UPGRADE)
    given = [key for key in optional if key in arrays]
    if given and len(given) < len(optional):
        raise ValueError(f"{name} holds {', '.join(given)} but not all of {', '.join(optional)}; " + DAMAGED)
    return arrays


def _profile(name, files, rows):
    """An error profile: one positive, finite error per wavelength bin."""
    profile = np.load(io.BytesIO(files[name]), allow_pickle=False)
    if profile.shape != (rows,) or not (np.isfinite(profile).all() and (profile > 0).all()):
        raise ValueError(f"{name} does not give a positive error for each of the {rows} wavelength bins; " + DAMAGED)
    return profile.astype(np.float64)


def _increasing(values):
    values = np.asarray(values)
    return values.ndim == 1 and len(values) >= 2 and np.isfinite(values).all() and bool(np.all(np.diff(values) > 0))


def _check_templates(name, templates, classes, rows):
    """Rest-frame templates: each of a class of the model and of a phase bin between the edges, with the wavelength
    bins' wavelengths."""
    cls, phase, rest = (np.asarray(templates[key]) for key in ("cls", "bin", "rest"))
    edges, wave = templates["edges"], templates["wave"]
    shapes = cls.shape == phase.shape == templates["template"].shape == rest.shape[:1] and rest.ndim == 2
    if not shapes or not all(np.issubdtype(a.dtype, np.integer) for a in (cls, phase, templates["template"])):
        refuse = "does not give each template a whole class, number and phase bin"
        raise ValueError(f"{name} {refuse}; " + DAMAGED)
    if len(cls) == 0 or cls.min() < 0 or cls.max() >= len(classes):
        raise ValueError(f"{name} has templates of classes the model does not have; " + DAMAGED)
    if not (_increasing(edges) and phase.min() >= 0 and phase.max() < len(edges) - 1):
        raise ValueError(f"{name} has phase bins that do not increase or that its templates fall outside; " + DAMAGED)
    if not (np.shape(wave) == (rows,) and _increasing(wave)):
        raise ValueError(f"{name} does not give the wavelengths of the {rows} wavelength bins; " + DAMAGED)


def _check_fit(fit, classes, grid):
    """The joint spectral fit's files: templates on an even rest-frame grid with phases inside their edges, class
    light curves covering the model's redshifts, and a template error for each class and phase."""
    templates, curves, errors = fit["templates"], fit["light_curves"], fit["errors"]
    _check_templates("fit_templates.npz", templates, classes, INPUT_SETTINGS["rows"])
    rest_grid, centres, edges = templates["rest_grid"], templates["centres"], templates["edges"]
    if not (_increasing(rest_grid) and np.allclose(np.diff(rest_grid), rest_grid[1] - rest_grid[0])):
        raise ValueError("fit_templates.npz has rest wavelengths not in even steps; " + DAMAGED)
    if templates["rest"].shape[1] != len(rest_grid):
        raise ValueError("fit_templates.npz has templates not on its rest wavelengths; " + DAMAGED)
    if "native" in templates:
        _check_prism(templates["native"], templates["resolution"])
    if not (
        _increasing(centres) and len(edges) == len(centres) + 1 and edges[0] <= centres[0] < centres[-1] <= edges[-1]
    ):
        raise ValueError(
            "fit_templates.npz has template phases that are out of order or outside their phase bins; " + DAMAGED
        )
    names = [str(name) for name in curves["classes"]]
    if names != classes:
        raise ValueError(f"light_curves.npz has the classes {names}, not the model's; " + DAMAGED)
    floats = [curves[key] for key in ARRAYS["light_curves.npz"][1:]]
    if not all(a.dtype == np.float64 and np.isfinite(a).all() for a in floats):
        raise ValueError("light_curves.npz holds tables that are not finite float64; " + DAMAGED)
    nodes, window = curves["z_nodes"], curves["window"]
    if not _increasing(nodes) or nodes[0] > np.log1p(float(grid[0])) or nodes[-1] < np.log1p(float(grid[-1])):
        raise ValueError("light_curves.npz has redshift nodes that do not increase over the redshift grid; " + DAMAGED)
    days = window[1] - window[0] + 1 if window.shape == (2,) else 0
    shape = (len(classes), 4, len(nodes), int(days))
    if not (days >= 2 and curves["mean"].shape == curves["psi2"].shape == curves["loadings"].shape[:-1] == shape):
        raise ValueError(f"light_curves.npz has light curves not of the shape {shape} (and modes); " + DAMAGED)
    if np.any(curves["psi2"] < 0) or not (_increasing(curves["band_edges"]) and len(curves["band_edges"]) == 5):
        raise ValueError("light_curves.npz has a negative spread, or not four bands; " + DAMAGED)
    if not (
        _increasing(curves["profile_wavelength"])
        and np.shape(curves["profile_sigma"]) == np.shape(curves["profile_wavelength"])
        and (curves["profile_sigma"] > 0).all()
    ):
        raise ValueError(
            "light_curves.npz has a noise profile without increasing wavelengths and positive errors; " + DAMAGED
        )
    f, colour = errors["f"], errors["colour"]
    if f.shape != (len(classes), len(centres)) or not (np.isfinite(f).all() and (f >= 0).all()):
        raise ValueError("fit_errors.npz does not give a template error for each class and template phase; " + DAMAGED)
    if colour.shape != () or not (np.isfinite(colour) and colour > 0):
        raise ValueError("fit_errors.npz has a colour freedom that is not one positive number; " + DAMAGED)


def _check_prism(native, resolution):
    """The prism's native pixels, (2, pixels) observed-wavelength edges with pixels centred in every wavelength bin,
    and its resolution, (2, points) R above 0 at increasing observed wavelengths."""
    edges = preprocess.ROW_EDGES
    pixels = native.ndim == 2 and len(native) == 2 and native.shape[1] > 0 and np.isfinite(native).all()
    if not (
        pixels
        and (native[0] > 0).all()
        and (native[0] < native[1]).all()
        and set(range(len(edges) - 1)) <= set(np.searchsorted(edges, 0.5 * (native[0] + native[1]), "right") - 1)
    ):
        raise ValueError(
            "fit_templates.npz's native does not give the prism's pixels as wavelength edges (2, pixels), with "
            "pixels centred in every wavelength bin; " + DAMAGED
        )
    if not (
        resolution.ndim == 2
        and len(resolution) == 2
        and _increasing(resolution[0])
        and np.isfinite(resolution[1]).all()
        and (resolution[1] > 0).all()
    ):
        raise ValueError(
            "fit_templates.npz's resolution does not give the prism's R above 0 at increasing wavelengths "
            "(2, points); " + DAMAGED
        )


def _check_time_series(priors, files, classes, cells):
    """The networks: one file each, numbered from 0, as many as their priors; each prior a finite, non-negative map
    over the model's classes and redshifts, every network starting each class at the same redshift."""
    count = len(priors)
    numbered = sorted(int(NETWORK.fullmatch(name).group(1)) for name in files if NETWORK.fullmatch(name))
    if count == 0 or numbered != list(range(count)):
        raise ValueError(
            f"the package has the networks {numbered} and priors for {count}; it needs time_series_0.pt to "
            f"time_series_{max(count, 1) - 1}.pt, one per prior; " + DAMAGED
        )
    if priors.shape != (count, len(classes), cells) or not (np.isfinite(priors).all() and (priors >= 0).all()):
        raise ValueError(
            "time_series_priors.npy does not give each network a prior over the model's classes and redshifts; "
            + DAMAGED
        )
    if any((training_starts(prior[None]) != training_starts(priors[:1])).any() for prior in priors):
        raise ValueError(
            "time_series_priors.npy starts a class at different redshifts in different networks; " + DAMAGED
        )


def _check_derived(derived, settings, classes):
    """The derived outputs' files and settings: template names; range scales; two noise-scale ranges; and reference
    scores with their S/N and class group."""
    names = derived["names"]
    if not (isinstance(names, dict) and all(isinstance(v, str) and k.isdigit() for k, v in names.items())):
        raise ValueError("template_names.json does not name templates by their number; " + DAMAGED)
    scale = settings["range_scale"]
    if not (
        isinstance(scale, dict)
        and set(scale) <= set(RANGED)
        and all(_scale(scale[name], classes) for name in RANGED if name in scale)
    ):
        raise ValueError(
            f"model_config.json's range scales must be positive, for {', '.join(RANGED)}, each a number or one by "
            "class with a default; " + DAMAGED
        )
    ranges = settings["noise_scale_range"]
    if not (
        isinstance(ranges, list)
        and len(ranges) == 2
        and all(isinstance(r, list) and len(r) == 2 and all(_number(v) for v in r) and 0 < r[0] < r[1] for r in ranges)
    ):
        raise ValueError("model_config.json's noise-scale ranges are not two ranges of positive numbers; " + DAMAGED)
    reference = derived["reference"]
    if reference is not None:
        from .derived import MATCH_BANDS
        from .posterior import FORMER_GROUPS, class_groups

        parts = [np.asarray(reference[part]) for part in ARRAYS["match_reference.npz"]]
        snr, group = parts[2], parts[3]
        if not (
            all(part.ndim == 1 and len(part) == len(snr) for part in parts)
            and np.issubdtype(snr.dtype, np.floating)
            and np.isfinite(snr).all()
            and (snr >= MATCH_BANDS[0]).all()
            and {FORMER_GROUPS.get(name, name) for name in group.astype(str)} <= set(class_groups(classes))
        ):
            raise ValueError(
                "match_reference.npz does not give each reference transient's scores, its S/N from "
                f"{MATCH_BANDS[0]:g} and its answer's class group; " + DAMAGED
            )


def _distinct_classes(names, classes):
    """Whether ``names`` are classes of the model, each once."""
    return all(isinstance(name, str) for name in names) and len(set(names)) == len(names) and set(names) <= set(classes)


def training_starts(priors):
    """Each class's first grid redshift (an index) with a training prior above 0 in any of the networks' priors
    (networks, classes, z); -1 for a class with none."""
    filled = (np.asarray(priors) > 0).any(0)
    return np.where(filled.any(-1), filled.argmax(-1), -1)


def _scale(value, classes):
    """Whether a range scale is a positive number, or positive numbers by class name with a ``default``."""
    if isinstance(value, dict):
        return (
            "default" in value
            and set(value) <= {"default", *classes}
            and all(_number(v) and v > 0 for v in value.values())
        )
    return _number(value) and value > 0


def _number(value):
    """Whether ``value`` is a finite number, not a boolean."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool) and np.isfinite(value)
