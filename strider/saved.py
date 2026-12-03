"""Saved transients: one transient's spectra as STRIDER read them, its run's record and its result, in a folder of its
own, so that anyone can classify it again with the same model and settings (`rerun`). The folder holds
``spectra.parquet``, ``record.json``, ``result.json`` and, if the run had one, ``redshift_prior.npy``.
"""

import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np

from .cli import PEAK_TOLERANCE, TOLERANCE  # `strider check`'s: rounding differs a little between machines

__all__ = ["save_transient", "rerun", "saved_folder"]

LOG_TOLERANCE = 1e-3  # a gap in log units, and a posterior cell's relative difference: 32-bit sums of the log scores
CELL_FLOOR = 1e-12  # posterior cells below this are equal


def save_transient(folder, key, transient, result, record, redshift_prior=None) -> Path:
    """Save one transient, its result (or why it failed) and its run's ``record`` in its own folder in ``folder``,
    and return that folder. A ``transient`` that could not be read is its reason, and the folder has no spectra."""
    from .io import Transient, write_spectra

    path = saved_folder(folder, key)
    path.mkdir(parents=True, exist_ok=False)
    if isinstance(transient, Transient):
        write_spectra({str(key): transient}, path / "spectra.parquet")
    (path / "record.json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
    found = {"object_id": str(key)} | ({"failure": result} if isinstance(result, str) else result.to_dict())
    if isinstance(result, str) and isinstance(transient, Transient) and transient.selection is not None:
        found["selection"] = transient.selection  # the spectra saved are those chosen, as for a result
    (path / "result.json").write_text(json.dumps(found, indent=1, allow_nan=False) + "\n")
    if redshift_prior is not None:
        np.save(path / "redshift_prior.npy", np.asarray(redshift_prior, dtype=np.float64))
    return path


def rerun(path, model=None) -> tuple[list[str], list[str]]:
    """Classify a saved transient (``path``, its folder) again with its run's settings and ``model``, by default the
    run's, and compare with its saved result. Returns how the result differs (empty if the same within the tolerances
    of `_compared`) and how the versions and machine differ from the run's, which can explain small differences."""
    from . import load_model, registry
    from .io import read_spectra, select
    from .runs import environment

    path = Path(path)
    run = json.loads((path / "record.json").read_text())
    expected = json.loads((path / "result.json").read_text())
    settings = run["settings"]
    model = model or load_model(registry.name_of(settings["model"]))
    here, then = environment(), run["sessions"][-1]["environment"]
    machine = [f"{name}: {then.get(name)} then, {here[name]} now" for name in here if then.get(name) != here[name]]
    if model.fingerprint != settings["fingerprint"]:
        used = f"{model.name} ({model.fingerprint[:12]})"
        saved = f"{settings['model']} ({settings['fingerprint'][:12]})"
        return [f"the model is {used}; the saved run's is {saved}"], machine
    if not (path / "spectra.parquet").exists():
        return [f"the input could not be read: {expected.get('failure')}"], machine
    differences = []
    ((key, transient),) = read_spectra(path / "spectra.parquet").items()
    prior = path / "redshift_prior.npy"
    priors = {
        "classes": settings["classes"],
        "class_prior": settings["class_prior"],
        "redshift_range": None if settings["redshift_range"] is None else _range(*settings["redshift_range"]),
        "redshift_prior": np.load(prior) if prior.exists() else None,
        "host_redshift_outlier": settings["host_redshift_outlier"],
    }
    peak = {name: settings.get(name) for name in ("peak_mjd", "peak_mjd_error", "peak_mjd_wrong")}
    choice = [settings.get(name) for name in ("start", "end", "best", "drop_spectra")]
    try:
        if expected.get("selection") is None and any(value is not None for value in choice):
            transient = select(transient, *choice)  # the input as given: the choice left it no spectra
        else:
            transient = replace(transient, selection=expected.get("selection"))  # the spectra saved are those chosen
        result = model.classify(transient, **priors, **peak, max_spectra=settings.get("max_spectra"))
        if settings.get("accumulate"):
            model._built_up(transient, result, priors, peak)
        found = result.to_dict()
    except Exception as error:
        found = {"failure": f"{type(error).__name__}: {error}"}
    if "failure" in expected or "failure" in found:
        if expected.get("failure") != found.get("failure"):
            differences.append(f"failure: {expected.get('failure')!r} then, {found.get('failure')!r} now")
        return differences, machine
    return differences + _compared(expected, {"object_id": expected["object_id"]} | found), machine


def _range(low, high):
    """A redshift range as the run's record writes it, an open end as None, back as numbers."""
    return (-np.inf if low is None else low, np.inf if high is None else high)


def saved_folder(folder, key) -> Path:
    """The folder of one saved transient: its id, any character other than letters, digits, '.', '-' and '_'
    replaced by '_', then a short hash of the id itself, so that different ids get different folders."""
    key = str(key)
    safe = re.sub(r"[^\w.-]", "_", key)
    return Path(folder) / f"{safe}-{hashlib.sha256(key.encode()).hexdigest()[:8]}"


def _tolerance(name):
    """The relative and absolute tolerances of a field's numbers: as `strider check`, `PEAK_TOLERANCE` days for peak
    dates and phases and `TOLERANCE` for the rest, but the posterior cells relative and the gaps in log units within
    `LOG_TOLERANCE`."""
    field = re.sub(r"\[\d+\]", "", name)
    last = field.rsplit(".", 1)[-1]
    if "posterior" in field:
        return LOG_TOLERANCE, CELL_FLOOR
    if last.startswith(("peak_mjd", "phase")):
        return 0.0, PEAK_TOLERANCE
    return 0.0, LOG_TOLERANCE if last.endswith("confidence_gap") else TOLERANCE


def _compared(then, now, name=""):
    """How a saved result differs from a new one, field by field: numbers within their tolerances (`_tolerance`; NaN
    equal to NaN), lists of numbers by their largest difference, and everything else exactly."""
    if isinstance(then, dict) and isinstance(now, dict):
        found = []
        for key in sorted(set(then) | set(now), key=str):
            label = f"{name}.{key}" if name else str(key)
            if key not in then or key not in now:
                found.append(f"{label}: {'missing then' if key not in then else 'missing now'}")
            else:
                found += _compared(then[key], now[key], label)
        return found
    if isinstance(then, list) and isinstance(now, list):
        if len(then) != len(now):
            return [f"{name}: {len(then)} entries then, {len(now)} now"]
        if all(_number(value) for value in then + now):
            a, b = (np.array([np.nan if v is None else v for v in values], dtype=float) for values in (then, now))
            rtol, atol = _tolerance(name)
            same = np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True)
            if not same.all():
                largest = float(np.nanmax(np.abs(a - b))) if np.isfinite(a - b).any() else float("nan")
                return [f"{name}: {(~same).sum()} of {len(a)} values differ, by up to {largest:.3g}"]
            return []
        return [line for n, (x, y) in enumerate(zip(then, now)) for line in _compared(x, y, f"{name}[{n}]")]
    if _number(then) and _number(now):
        a, b = (np.nan if value is None else value for value in (then, now))
        rtol, atol = _tolerance(name)
        return [] if np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True) else [f"{name}: {then} then, {now} now"]
    return [] if then == now else [f"{name}: {then!r} then, {now!r} now"]


def _number(value):
    return value is None or (isinstance(value, (int, float)) and not isinstance(value, bool))
