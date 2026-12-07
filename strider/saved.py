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
# the fields a result of an earlier results schema lacks, gives otherwise or gives though later schemas do not, by the
# first schema that changed them; a flag's name also stands for its warning code
CHANGED = {
    5: (
        "group",
        "group_probability",
        "group_probabilities",
        "closest_match_group",
        "network_class",
        "shape_class",
        "light_curve_class",
        "match_quality_group",
        "sn_ia_x1",
        "sn_ia_x1_err_high",
        "sn_ia_x1_err_low",
        "sn_ia_c",
        "sn_ia_c_err_high",
        "sn_ia_c_err_low",
        "sn_ia_status",
        "ebv",
        "ebv_err_high",
        "ebv_err_low",
        "ebv_upper_limit",
        "p_dusty",
        "ebv_status",
        "dusty",
    )
}
# the fields renamed before 0.5.0, by their earlier names, which a saved result may still use
RENAMED = {"best_match": "closest_match", "next_best_class": "runner_up_class", "noise_scale": "error_scale"}
# derived failures' names and warnings that earlier versions worded otherwise, by their earlier words
REWORDED = {"noise scale": "error scale", "shape and light curve disagree": "shape and light-curve scores disagree"}
LEGACY_PEAK_ERROR = 3.0  # days: the error schema 4 results assumed for a peak date given alone
RETIRED_OUTPUTS = ("SN Ia stretch and colour", "host dust")  # their names among schema 4's derived_failures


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
    of `_compared`) and how the versions and machine differ from the run's, which can explain small differences. A
    result saved with an earlier results schema is compared without the fields that schema gave otherwise, or that
    are no longer given (`CHANGED`); a field saved under an earlier name is compared under its new one (`RENAMED`),
    and a derived failure or warning in earlier words in today's (`REWORDED`)."""
    from . import __version__, load_model, registry
    from .io import SCHEMA_VERSION, read_spectra, select
    from .runs import environment

    path = Path(path)
    run = json.loads((path / "record.json").read_text())
    expected = json.loads((path / "result.json").read_text())
    settings = run["settings"]
    model = model or load_model(registry.name_of(settings["model"]))
    here = {"strider_version": __version__, "schema_version": SCHEMA_VERSION} | environment()
    then = {name: settings.get(name) for name in ("strider_version", "schema_version")}
    then |= run["sessions"][-1]["environment"]
    machine = [f"{name}: {then.get(name)} then, {here[name]} now" for name in here if then.get(name) != here[name]]
    expected = {RENAMED.get(name, name): value for name, value in expected.items()}  # whatever the schema says
    if isinstance(expected.get("derived_failures"), dict):
        expected["derived_failures"] = {REWORDED.get(k, k): why for k, why in expected["derived_failures"].items()}
    if isinstance(expected.get("warnings"), list):
        expected["warnings"] = [REWORDED.get(text, text) for text in expected["warnings"]]
    skipped = [name for schema, names in CHANGED.items() if (then["schema_version"] or 0) < schema for name in names]
    if skipped:
        machine.append(f"not compared, as the results schema has changed since: {', '.join(skipped)}")
        expected = _without(expected, skipped)
    if model.fingerprint != settings["fingerprint"]:
        used = f"{model.name} ({model.fingerprint[:12]})"
        saved = f"{settings['model']} ({settings['fingerprint'][:12]})"
        return [f"the model is {used}; the saved run's is {saved}"], machine
    if not (path / "spectra.parquet").exists():
        return [f"the input could not be read: {expected.get('failure')}"], machine
    spectra = path / "spectra.parquet"
    if (then["schema_version"] or 0) < 5:  # a peak date given alone then: the error the run used
        given = (expected.get("given") or {}).get("peak_mjd")
        error = given[1] if given and given[1] is not None else LEGACY_PEAK_ERROR
        spectra, filled = _with_peak_error(spectra, error)
        if settings.get("peak_mjd") is not None and settings.get("peak_mjd_error") is None:
            settings, filled = settings | {"peak_mjd_error": error}, True
        if filled:
            machine.append(f"peak date error: {error:g} days, as 0.4.0 assumed")
    differences = []
    ((key, transient),) = read_spectra(spectra).items()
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
        found = _without(result.to_dict(), skipped)
    except Exception as error:
        found = {"failure": f"{type(error).__name__}: {error}"}
    if "failure" in expected or "failure" in found:
        if expected.get("failure") != found.get("failure"):
            differences.append(f"failure: {expected.get('failure')!r} then, {found.get('failure')!r} now")
        return differences, machine
    return differences + _compared(expected, {"object_id": expected["object_id"]} | found), machine


def _without(result, names):
    """A saved result without the fields ``names``, and without them among its flags and warning codes; with the retired
    outputs skipped, without their failures either, and not marked failed if only they failed."""
    found = {name: value for name, value in result.items() if name not in names}
    if isinstance(found.get("flags"), dict):
        found["flags"] = {name: value for name, value in found["flags"].items() if name not in names}
    if isinstance(found.get("warning_codes"), list):
        found["warning_codes"] = [code for code in found["warning_codes"] if code not in names]
    failures = found.get("derived_failures")
    if "dusty" in names and isinstance(failures, dict) and set(failures) & set(RETIRED_OUTPUTS):
        found["derived_failures"] = {name: why for name, why in failures.items() if name not in RETIRED_OUTPUTS}
        if not found["derived_failures"] and isinstance(found.get("flags"), dict):
            found["flags"] = found["flags"] | {"derived_failed": False}
            found["warning_codes"] = [code for code in found.get("warning_codes", []) if code != "derived_failed"]
    return found


def _with_peak_error(path, error):
    """A saved table of spectra with ``error`` for each row that has a peak date but no error, to read as a file, and
    whether any had none."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    names = table.column_names
    if "peak_mjd" not in names:
        return path, False
    date = table.column("peak_mjd").cast(pa.float64()).fill_null(np.nan).to_numpy()
    old = np.full(len(date), np.nan)
    if "peak_mjd_error" in names:
        old = table.column("peak_mjd_error").cast(pa.float64()).fill_null(np.nan).to_numpy()
    missing = np.isfinite(date) & ~np.isfinite(old)
    if not missing.any():
        return path, False
    filled = pa.array(np.where(missing, error, old), from_pandas=True)  # NaN as empty
    if "peak_mjd_error" in names:
        table = table.set_column(names.index("peak_mjd_error"), "peak_mjd_error", filled)
    else:
        table = table.append_column("peak_mjd_error", filled)
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink)
    return pa.BufferReader(sink.getvalue()), True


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
