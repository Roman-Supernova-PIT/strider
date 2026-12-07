"""The ``strider`` command. Each subcommand checks its arguments, before the model loads where it can, then uses the
Python interface."""

import argparse
import contextlib
import hashlib
import itertools
import json
import logging
import os
import platform
import signal
import sys
import textwrap
import time
from dataclasses import replace
from concurrent.futures.process import BrokenProcessPool
from importlib.resources import files
from pathlib import Path

import numpy as np

from . import __version__, registry
from .runs import checked_job
from .io import (
    EXAMPLE,
    FLUX_DENSITIES,
    PEAK_ERROR_NEEDED,
    WAVELENGTH_UNITS,
    RedshiftCurvesFile,
    ResultsFile,
    iter_spectra,
    read_spectra,
    read_transient,
    select,
    write_accumulation,
)

__all__ = ["main", "check_example", "example_results"]

EXPECTED = files("strider") / "data" / "example_expected.json"
TOLERANCE = 1e-4
PEAK_TOLERANCE = 5e-3  # days: the joint spectral fit runs in 32-bit floats, whose sums differ a little between machines
HOST_ERROR = 0.001  # a host redshift's error when --host-z gives none, as for a spectroscopic redshift


def classify(args):
    source = Path(args.input)
    if not source.is_file():
        raise FileNotFoundError(f"no file of spectra at {source}")
    job = None if args.job is None else checked_job(args.job)
    if args.only is not None and args.omit is not None:
        raise ValueError("give --only or --omit, not both")
    if None not in (args.start, args.end) and args.start > args.end:
        raise ValueError(f"--start {args.start} is after --end {args.end}")
    if None not in (args.zmin, args.zmax) and args.zmin >= args.zmax:
        raise ValueError(f"--zmin must be below --zmax, not {args.zmin} and {args.zmax}")
    available(args.device)
    if args.workers < 1:
        raise ValueError("--workers needs at least 1")
    if args.workers > 1 and args.device != "cpu":
        raise ValueError(
            f"--workers runs on CPU cores and does not go with --device {args.device}; use one run per GPU"
        )
    if args.max_spectra is not None and args.max_spectra < 1:
        raise ValueError("--max-spectra needs at least 1")
    if args.best is not None:
        if args.best < 1:
            raise ValueError("--best needs at least 1")
        if args.max_spectra is not None:
            raise ValueError("--best chooses spectra by S/N and --max-spectra by date; give one or the other")
        if args.accumulate:
            raise ValueError("--best chooses spectra by S/N and --accumulate adds them by date; give one or the other")
    if args.host_z_wrong is not None and not 0 <= args.host_z_wrong < 1:
        raise ValueError(f"--host-z-wrong is a chance from 0 up to 1, not {args.host_z_wrong}")
    if args.resume and (args.probability_maps is not None or args.redshift_curves is not None):
        raise ValueError("--resume continues the results only; leave out --probability-maps and --redshift-curves")
    host = None if args.host_z is None else host_redshift(args.host_z)
    drop = None if args.drop_spectra is None else spectrum_numbers(args.drop_spectra)
    peak = (None, None) if args.peak_mjd is None else peak_mjd(args.peak_mjd)
    output, folder = None if args.output is None else Path(args.output), None
    if output is not None and is_folder(args.output):
        folder = output
        if not folder.parent.is_dir() or not os.access(folder.parent, os.W_OK):
            raise ValueError(f"cannot write in {folder}: {folder.parent} does not exist or is not writable")
        if folder.exists() and not folder.is_dir():
            raise ValueError(f"cannot write in {folder}: it is a file")
        output = folder / in_folder("results", ".parquet", job)
        args.plot = str(folder) if args.plot == "." else args.plot
    for option, name, ending in (
        ("probability_maps", "probability_maps", ".h5"),
        ("redshift_curves", "redshift_curves", ".hdf5"),
    ):
        if getattr(args, option) == "":
            if folder is None:
                raise ValueError(f"give --{option.replace('_', '-')} a file, or -o a folder to write it in")
            setattr(args, option, str(folder / in_folder(name, ending, job)))
    if output is not None and output.suffix.lower() not in ResultsFile.FORMATS:
        raise ValueError(
            f"cannot write results to {output}; give -o a folder, or a file ending in {', '.join(ResultsFile.FORMATS)}"
            ". For a new folder whose name has a dot, end it with /"
        )
    curves = RedshiftCurvesFile.FORMATS
    if args.redshift_curves is not None and Path(args.redshift_curves).suffix.lower() not in curves:
        raise ValueError(
            f"cannot write redshift curves to {args.redshift_curves}; give a file ending in {', '.join(curves)}"
        )
    files = {"-o": output, "--probability-maps": args.probability_maps, "--redshift-curves": args.redshift_curves}
    for option, path in files.items():
        if path is not None and (folder is None or Path(path).parent != folder):  # the folder is checked above
            writable(Path(path), source, option)
    chosen = [Path(path).resolve() for path in files.values() if path is not None]
    if len(set(chosen)) < len(chosen):
        raise ValueError("give -o, --probability-maps and --redshift-curves different files")
    if args.probability_maps is not None:
        needs("h5py", "writing probability maps needs the io extras: pip install '.[io]'")
    if args.redshift_curves is not None:
        needs("qp", "writing redshift curves needs the io extras: pip install '.[io]'")
    columns = args.columns  # --peak-date replaces every transient's own, which is then not read
    if peak[0] is not None:
        columns = (columns or {}) | dict.fromkeys(("peak_mjd", "peak_mjd_error"))
    if source.suffix.lower() == ".parquet":
        found = iter_spectra(source, columns, args.wavelength_unit, args.flux_density)
        first = next(found, None)
        if first is None:
            raise ValueError(f"{source} has no spectra")
        if isinstance(first[1], str) and PEAK_ERROR_NEEDED not in first[1]:  # wrong columns or units: stop now
            raise ValueError(f"{source}: the first transient, {first[0]}, cannot be read: {first[1]}")
        objects = itertools.chain([first], found)
    else:
        try:
            objects = {source.stem: read_transient(source, columns, args.wavelength_unit, args.flux_density)}
        except ValueError as error:
            raise ValueError(f"{source}: {error}") from None
    if args.host_z_wrong is not None and host is None and not has_host(source, objects, args):
        raise ValueError("--host-z-wrong is the chance that a host redshift is wrong; give one with --host-z")
    if args.resume and output is not None and output.exists():  # a requeued job whose run is done
        print(f"{output}: this run has already finished")
        return
    if output is None and (job is not None or args.resume):
        raise ValueError("--job and --resume need a results file: give -o")
    if output is not None and args.report:
        raise ValueError("--report is for the reports printed without -o; a results file holds all of it")
    if args.save_transient is not None and args.only is None:
        raise ValueError("--save-transient saves a folder for each transient: name them with --only")
    if args.save_transient is not None:
        from .saved import saved_folder

        folders = [saved_folder(args.save_transient, key) for key in args.only]
        taken = [str(path) for path in folders if path.exists()]
        if taken:
            raise ValueError(f"{', '.join(taken)} exist already; give --save-transient another folder")
        if len(set(folders)) < len(folders):
            raise ValueError("two of the transients named with --only would share a folder; save them separately")
    if args.only is not None or args.omit is not None:
        named = set(args.only or args.omit)
        pairs = objects.items() if isinstance(objects, dict) else objects
        if args.only is not None:
            objects = {key: found for key, found in pairs if str(key) in named}
            seen = set(objects)
        else:  # streamed, as the table may be large; its ids alone are read to check the names
            kept = ((key, found) for key, found in pairs if str(key) not in named)
            objects = dict(kept) if isinstance(objects, dict) else kept
            seen = iter_ids(source, args) if source.suffix.lower() == ".parquet" else {source.stem}
        missing = named - {str(key) for key in seen}
        if missing:
            raise ValueError(f"{source} has no object {', '.join(sorted(missing))}")
        if args.omit is not None and not {str(key) for key in seen} - named:
            raise ValueError("--omit leaves no transient to classify")
    given = objects
    if args.start is not None or args.end is not None or args.best is not None or drop is not None:
        objects = selected(objects, args.start, args.end, args.best, drop)
    if host is not None:
        objects = with_host(objects, *host)
    priors = {} if args.host_z_wrong is None else {"host_redshift_outlier": args.host_z_wrong}
    if args.zmin is not None or args.zmax is not None:
        priors["redshift_range"] = (
            -np.inf if args.zmin is None else args.zmin,
            np.inf if args.zmax is None else args.zmax,
        )
    described = {"path": str(source.resolve()), "sha256": file_sha256(source), "only": args.only}
    described |= {
        "start": args.start,
        "end": args.end,
        "best": args.best,
        "drop_spectra": drop,
        "omit": args.omit,
        "host_z": None if host is None else list(host),
        "peak_mjd": peak[0],
        "peak_mjd_error": peak[1],
        "accumulate": args.accumulate,
    }
    if source.suffix.lower() == ".parquet":
        described |= {
            "columns": args.columns,
            "wavelength_unit": args.wavelength_unit,
            "flux_density": args.flux_density,
        }
    if args.classes:
        priors["classes"] = class_names(args.classes, package_classes(args.model))
    if folder is not None:
        folder.mkdir(exist_ok=True)
    from . import terminal

    model = load(args.model, args.device)
    live = terminal.interactive()  # a line that updates in place for a person; log lines for a job's log
    if not live:
        logging.basicConfig(
            level=logging.DEBUG if args.verbose else logging.INFO, format="strider: %(message)s", stream=sys.stderr
        )
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # a scheduler's stop first writes the transients done
    name = next(iter(objects)) if isinstance(objects, dict) and len(objects) == 1 else None
    total = planned(source, args, job, output) if live else None
    if live:
        print(terminal.banner(terminal.Style(sys.stderr), model.name, args.device), file=sys.stderr)
    started, began = time.monotonic(), time.time()
    display = terminal.LiveLine(args.verbose, name, args.workers, total) if live else contextlib.nullcontext()
    with display:
        results = model.classify_many(
            objects,
            output,
            plots=args.plot,
            probability_maps=args.probability_maps,
            redshift_curves=args.redshift_curves,
            workers=args.workers,
            max_spectra=args.max_spectra,
            peak_mjd=peak[0],
            peak_mjd_error=peak[1],
            accumulate=args.accumulate,
            keep=output is None or args.save_transient is not None,  # with a results file, keep only the failures
            job=job,
            resume=args.resume,
            source=described,
            **priors,
        )
    seconds = time.monotonic() - started
    style = terminal.Style(sys.stdout)
    cross = style(style.glyph(terminal.CROSS, "x"), terminal.LOW)
    failed = [key for key, result in results.items() if isinstance(result, str)]
    used = {"memory_mb": display.memory} if live else {}
    if output is None:
        total, failures = len(results), len(failed)
        if live:
            print(terminal.finished(style, total - failures, failures, seconds, **used) + "\n")
        print(
            "\n\n".join(
                f"{cross} {key}: not classified. {result.removeprefix('ValueError: ')}"
                if key in failed
                else terminal.report(result, key, style, saved_figure(args.plot, key, began), args.report)
                for key, result in results.items()
            )
        )
    else:
        total, failures, most = written(output)  # from the file, so a resumed run counts what it saved before
        if live:  # this session's count and time, and the file's total when it holds more
            done = display.done - display.failed
            print(terminal.finished(style, done, display.failed, seconds, output, total, **used))
        else:
            line = f"Classified {total - failures} of {total} transients; results in {output}"
            if most is not None:
                line += f"; at most {terminal.memory(most)} of memory"
            print(line + f" on {terminal.DEVICES.get(args.device, args.device)}")
        for key in failed:
            print(f"{cross} {key}: {results[key].removeprefix('ValueError: ')}")
    if args.save_transient is not None:
        from .saved import save_transient
        from .runs import run_record

        record = run_record(model, priors, described, job, args.workers, max_spectra=args.max_spectra)
        for key, result in results.items():
            found = objects[key]
            if isinstance(found, str) and not isinstance(given[key], str):  # the choice left it no spectra: save all
                found = given[key]
            save_transient(args.save_transient, key, found, result, record)
        print(f"Saved in {args.save_transient}; zip a transient's folder to attach it to an issue")
    if folder is not None and output.exists():  # the run's record, beside its results, even if all failed
        from .runs import read_record

        (folder / in_folder("run", ".json", job)).write_text(json.dumps(read_record(output), indent=1) + "\n")
    if total and failures == total:
        sys.exit("strider: no transient could be classified; the reasons are above")
    if args.plot is not None and output is not None:  # else each report gives its figure
        print("Figures saved in " + ("this folder" if Path(args.plot) == Path(".") else f"{Path(args.plot)}/"))
    if args.accumulate and output is not None and output.exists():
        built = accumulation_file(output, folder, job)
        write_accumulation(output, built)
        print(f"How each result built up in {built}")
    if args.probability_maps is not None:
        print(f"Probability maps in {args.probability_maps}")
    if args.redshift_curves is not None and Path(args.redshift_curves).exists():
        print(f"Redshift curves in {args.redshift_curves}")


def stopped(args):
    """What a stopped command says: with how to carry on, for a run that can resume."""
    output = str(getattr(args, "output", None) or "")
    resumable = args.command == "classify" and (output.lower().endswith(".parquet") or is_folder(output))
    return "strider: stopped" + ("; continue with --resume" if resumable else "")


def is_folder(text):
    """Whether -o names a folder: one that exists, a name with no file ending, or one ending in /."""
    path = Path(text)
    return bool(text) and (path.is_dir() or not path.suffix or text.endswith(("/", os.sep)))


def accumulation_file(output, folder=None, job=None):
    """Where a run's build-ups go (--accumulate): in its folder, or beside its results as ``<results>_accumulation``."""
    if folder is not None:
        return folder / in_folder("accumulation", output.suffix, job)
    return output.with_name(f"{output.stem}_accumulation{output.suffix}")


def in_folder(name, ending, job=None):
    """A file's name in a run's folder (-o FOLDER), such as ``results.parquet`` or ``results_job_K_of_N.parquet``."""
    return f"{name}{'' if job is None else f'_job_{job[0]}_of_{job[1]}'}{ending}"


def selected(objects, start, end, best=None, drop=None):
    """Each transient after `strider.select`, or the reason it has no spectra left; ValueError if no transient of a
    dict has any (a stream is not checked ahead)."""

    def one(found):
        if isinstance(found, str):
            return found
        try:
            return select(found, start, end, best, drop)
        except ValueError as error:
            return f"ValueError: {error}"

    if not isinstance(objects, dict):
        return ((key, one(found)) for key, found in objects)
    chosen = {key: one(found) for key, found in objects.items()}
    if all(isinstance(found, str) for found in chosen.values()):
        raise ValueError(next(iter(chosen.values())).removeprefix("ValueError: "))
    return chosen


def spectrum_numbers(text):
    """``N,...`` as the numbers of spectra in the input, counting from 1."""
    try:
        numbers = [int(part) for part in text.split(",")]
    except ValueError:
        numbers = []
    if not numbers or min(numbers) < 1:
        raise ValueError(f"--drop-spectra takes spectrum numbers from 1, such as 3 or 3,7, not {text!r}")
    return sorted(set(numbers))


def host_redshift(text):
    """``Z`` or ``Z,ERR`` as a host redshift and its error, `HOST_ERROR` if left out."""
    try:
        values = [float(part) for part in text.split(",")]
    except ValueError:
        values = []
    if (
        len(values) not in (1, 2)
        or not all(np.isfinite(values))
        or values[0] < 0
        or (len(values) == 2 and values[1] <= 0)
    ):
        raise ValueError(f"--host-z takes Z or Z,ERR, such as 0.45 or 0.45,0.02, not {text!r}")
    return (values[0], values[1] if len(values) == 2 else HOST_ERROR)


def peak_mjd(text):
    """``MJD,DAYS`` as a peak date and its 1σ error in observer-frame days."""
    from .model import JD_START

    try:
        values = [float(part) for part in text.split(",")]
    except ValueError:
        values = []
    if len(values) == 1 and np.isfinite(values[0]):
        raise ValueError(f"--peak-date {text} has no error; give MJD,DAYS. {PEAK_ERROR_NEEDED}")
    if len(values) != 2 or not all(np.isfinite(values)) or values[1] <= 0:
        raise ValueError(f"--peak-date takes MJD,DAYS, such as 61942,5, not {text!r}")

    if values[0] >= JD_START:
        raise ValueError(
            f"--peak-date {values[0]:.15g} looks like a JD, not an MJD; give MJD = JD − 2400000.5, here "
            f"{values[0] - 2400000.5:.15g}"
        )

    return values[0], values[1]


def with_host(objects, redshift, error):
    """The transients, each with this host redshift and error."""

    def one(found):
        return found if isinstance(found, str) else replace(found, host_redshift=redshift, host_redshift_error=error)

    if isinstance(objects, dict):
        return {key: one(found) for key, found in objects.items()}
    return ((key, one(found)) for key, found in objects)


def iter_ids(source, args):
    """The distinct object ids of a parquet table, read a batch at a time."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    from .io import _ids

    column, seen = (args.columns or {}).get("object_id", "object_id"), set()
    for batch in pq.ParquetFile(source).iter_batches(batch_size=65536, columns=[column]):
        seen.update(_ids(pc.unique(batch.column(0))))  # each batch's distinct ids, not every row
    seen.discard(None)
    return seen


def has_host(source, objects, args):
    """Whether the input gives a host redshift: the one transient has one, or the table has the column."""
    if isinstance(objects, dict) and source.suffix.lower() != ".parquet":
        return any(found.host_redshift is not None for found in objects.values() if not isinstance(found, str))
    import pyarrow.parquet as pq

    return (args.columns or {}).get("host_redshift", "host_redshift") in pq.read_schema(source).names


def package_classes(name):
    """The classes of a model package, read from its package.json alone, so before the model loads."""
    import tarfile

    try:
        path = Path(name) if name is not None and Path(name).exists() else registry.fetch(name)
    except FileNotFoundError:
        raise
    except OSError as error:
        raise OSError(downloading(error)) from None
    if path.is_dir():
        return json.loads((path / "package.json").read_text())["classes"]
    with tarfile.open(path) as package:
        member = next((item for item in package if item.name.endswith("/package.json")), None)
        if member is None:
            raise ValueError(f"{path} is not a model package: it has no package.json")
        return json.load(package.extractfile(member))["classes"]


def class_names(given, classes):
    """The classes named as people type them, such as ``Ia``, ``SN Ia`` or ``ic-bl``, as the model names them."""
    known = {name.lower().replace(" ", ""): name for name in classes}
    found = []
    for name in given:
        key = name.strip().lower().replace(" ", "")
        match = known.get(key) or (known.get(key[2:]) if key.startswith("sn") else None)
        if match is None:
            raise ValueError(f"unknown class {name!r}; the classes are {', '.join(classes)}")
        found.append(match)
    return list(dict.fromkeys(found))


def planned(source, args, job, output):
    """How many transients a run will classify, counted from the table's ids alone; None if they cannot be counted."""
    if source.suffix.lower() != ".parquet":
        return len(args.only) if args.only else 1
    import pyarrow.parquet as pq

    from .io import _ids
    from .runs import in_job

    try:
        keys = iter_ids(source, args)
        if args.only is not None:
            keys &= set(args.only)
        keys -= set(args.omit or ())
        if job is not None:
            keys = {key for key in keys if in_job(key, job)}
        parts = Path(f"{output}.parts")
        if args.resume and any(parts.glob("part-*.parquet")):
            keys -= set(_ids(pq.read_table(parts, columns=["object_id"]).column(0)))
    except (OSError, KeyError, ValueError):
        return None
    return len(keys)


def saved_figure(folder, key, began):
    """The file of a transient's figure if this run saved it, else None."""
    from .model import figure_name

    path = None if folder is None else Path(folder) / figure_name(key)
    return path if path is not None and path.is_file() and path.stat().st_mtime >= began - 1.0 else None


def written(path):
    """How many transients a results file holds, how many failed, and the most memory one used (MB, or None)."""
    if path.suffix.lower() == ".json":
        found = list(json.loads(path.read_text()).values())
        statuses = [one["status"] for one in found]
        memory = [one.get("peak_memory_mb") for one in found]
    else:
        if path.suffix.lower() == ".csv":
            import pyarrow.csv

            names = pyarrow.csv.open_csv(path).schema.names
            wanted = [name for name in ("status", "peak_memory_mb") if name in names]
            table = pyarrow.csv.read_csv(path, convert_options=pyarrow.csv.ConvertOptions(include_columns=wanted))
        else:
            import pyarrow.parquet as pq

            names = pq.read_schema(path).names
            table = pq.read_table(path, columns=[name for name in ("status", "peak_memory_mb") if name in names])
        statuses = table.column("status").to_pylist()
        memory = table.column("peak_memory_mb").to_pylist() if "peak_memory_mb" in table.column_names else []
    memory = [value for value in memory if value is not None]
    return len(statuses), statuses.count("failed"), max(memory) if memory else None


def file_sha256(path):
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def writable(path, source, option):
    """Refuse an output file that would overwrite the input or cannot be written."""
    if path.resolve() == source.resolve():
        raise ValueError(f"{option} would overwrite the input {source}; choose another file")
    if not path.parent.is_dir() or not os.access(path.parent, os.W_OK):
        raise ValueError(f"cannot write {path}: {path.parent} does not exist or is not writable")


def needs(module, message):
    try:
        __import__(module)
    except ImportError:
        raise ImportError(message) from None


def column_names(text):
    """``object_id=SNID,error=flux_error`` as a mapping of STRIDER's names to the file's."""
    try:
        return {name.strip(): column.strip() for name, column in (pair.split("=") for pair in text.split(","))}
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a list of NAME=COLUMN, such as object_id=SNID,error=flux_error"
        ) from None


def device(text):
    """``cpu``, ``cuda`` or ``mps``; CUDA_VISIBLE_DEVICES chooses the GPU."""
    if text not in ("cpu", "cuda", "mps"):
        choose = "; to choose a GPU, set CUDA_VISIBLE_DEVICES" if text.startswith("cuda:") else ""
        raise argparse.ArgumentTypeError(f"the device is cpu, cuda or mps, not {text!r}{choose}")
    return text


def available(device):
    """Refuse a GPU this machine lacks before the model loads."""
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise ValueError("--device cuda needs a CUDA GPU, and PyTorch finds none here; use --device cpu")
    if device == "mps":
        import torch

        if not torch.backends.mps.is_available():
            raise ValueError("--device mps needs a Mac's GPU, and PyTorch finds none here; use --device cpu")


PACKAGES = ("numpy", "torch", "scipy", "pyarrow", "pooch", "matplotlib", "cmasher", "astropy", "h5py", "qp-prob")


def info(args):
    found = described_run(Path(args.results)) if args.results else described_install()
    print(json.dumps(found, indent=1) if args.json else plain(found))


def described_install():
    """This install: STRIDER and its packages' versions (read without importing them), the machine, and the models."""
    from importlib.metadata import PackageNotFoundError, version

    def installed(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    try:
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (AttributeError, OSError, ValueError):  # a platform without sysconf
        memory = None
    return {
        "strider": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processors": os.cpu_count(),
        "memory_gib": None if memory is None else round(memory, 1),
        "packages": {name: installed(name) for name in PACKAGES},
        "model_cache": str(registry.model_dir()),
        "models": {
            name: {"default": name == registry.DEFAULT_MODEL, "cached": registry.cached(name)}
            for name in registry.MODELS
        },
    }


def described_run(path):
    """The record of the run that wrote a results file, or of one under way or stopped, with the transients it saved."""
    from .runs import read_record

    if path.is_dir() and not (path / "_record.json").exists():  # the folder of a run (-o FOLDER)
        found = sorted(path.glob("results*.parquet")) or sorted(path.glob("results*.parquet.parts"))
        if not found:
            raise ValueError(f"{path} holds no run: no results.parquet, and no results.parquet.parts of one under way")
        path = found[0]
    if path.is_dir():
        import pyarrow.parquet as pq

        record = json.loads((path / "_record.json").read_text())
        return record | {
            "saved": pq.read_table(path, columns=["object_id"]).num_rows if any(path.glob("part-*")) else 0
        }
    if path.suffix.lower() != ".parquet":
        raise ValueError(f"{path} keeps no record of its run; strider info reads a .parquet run, or the folder of one")
    return read_record(path)


def plain(found):
    """An install's or a run's description as a few lines of text."""
    if "packages" in found:
        packages = ", ".join(f"{name} {found['packages'][name] or 'not installed'}" for name in PACKAGES)
        models = ", ".join(
            f"{name}{' (default)' if model['default'] else ''} {'cached' if model['cached'] else 'not downloaded'}"
            for name, model in found["models"].items()
        )
        lines = [
            f"STRIDER {found['strider']}, Python {found['python']}, {found['platform']}",
            f"{found['processors']} processors, {found['memory_gib']} GiB of memory",
            f"Packages: {packages}",
            f"Models in {found['model_cache']}: {models or 'none released'}",
        ]
        return "\n".join(part for line in lines for part in fitted(line, found["model_cache"]))
    settings, path = found["settings"], found["input"]["path"]
    model = f"{registry.name_of(settings['model'])} ({settings['fingerprint'][:12]})"  # by the name it loads by
    lines = [
        f"{found['status'].capitalize()} run of {model} by STRIDER {settings['strider_version']}, started "
        f"{found['started']}" + (f", finished {found['finished']}" if found.get("finished") else ""),
        f"Input: {path or 'given in Python'}"
        + (f" (sha256 {found['input']['sha256'][:12]})" if found["input"]["sha256"] else "")
        + (f", job {found['job'][0]}/{found['job'][1]}" if found.get("job") else ""),
    ]
    if "saved" in found:
        lines.append(f"Saved so far: {found['saved']} transients")
    if found.get("summary"):
        lines += summary_lines(found["summary"])
    return "\n".join(part for line in lines for part in fitted(line, path))


def fitted(line, whole=None):
    """A line within 80 columns, broken at spaces with the rest indented, and ``whole``, such as a path, never
    broken."""
    kept = line if not whole else line.replace(whole, whole.replace(" ", "\0"))
    parts = textwrap.wrap(kept, 80, subsequent_indent="  ", break_long_words=False, break_on_hyphens=False)
    return [part.replace("\0", " ") for part in parts]


def summary_lines(done):
    """A run's summary (`strider.runs.summary`) as lines of text: the transients by status, the likely SN Ia, the
    transients by class and by warning or note, each most first, then the time and memory they took."""
    from .io import STATUS_WORDS, WARNING_WORDS, _name
    from .terminal import duration, memory

    def most_first(counts, text):
        return ", ".join(text(name, count) for name, count in sorted(counts.items(), key=lambda item: -item[1]))

    seconds, per_spectrum = done["seconds_per_object"], done.get("seconds_per_spectrum", {}).get("median")
    objects = done["objects"]
    statuses = most_first(done["status"], lambda name, count: f"{count} {STATUS_WORDS.get(name, name)}")
    lines = [f"Transients: {objects} ({statuses})"]
    classified = objects - done["status"].get("failed", 0)
    if "p_ia_at_least_0.9" in done and classified:
        likely = done["p_ia_at_least_0.9"]
        lines.append(
            f"SN Ia with a probability of 90% or more: {likely} of {classified} classified ({likely / classified:.0%})"
        )
    if done.get("top_class"):
        lines.append("Most likely class: " + most_first(done["top_class"], lambda name, n: f"{_name(name)} {n}"))
    if done["warning_codes"]:
        words = most_first(done["warning_codes"], lambda code, n: f"{WARNING_WORDS.get(code, code)} {n}")
        lines.append(f"Warnings and notes: {words}")
    if seconds["median"] is not None:
        hours = done["cpu_seconds"] / 3600
        times = [
            f"{duration(seconds['median'])} per transient (median), 90% under {duration(seconds['p90'])}, longest "
            f"{duration(seconds['max'])}",
            *([] if per_spectrum is None else [f"{duration(per_spectrum)} per spectrum (median)"]),
            ("under 0.01" if hours < 0.01 else f"{hours:.2g}" if hours < 10 else f"{hours:.0f}") + " CPU hours in all",
        ]
        lines.append("Time: " + "; ".join(times))
    if done["largest_memory_mb"] is not None:
        gpu = done.get("largest_gpu_memory_mb")
        lines.append(
            f"Memory: at most {memory(done['largest_memory_mb'])} in one process"
            + ("" if gpu is None else f" (GPU: {memory(gpu)})")
        )
    return lines


def rerun(args):
    from .saved import rerun as again

    folders = []
    for given in map(Path, args.folders):
        folders += (
            [given] if (given / "record.json").exists() else sorted(p.parent for p in given.glob("*/record.json"))
        )
    if not folders:
        raise ValueError(f"no saved transient in {', '.join(args.folders)}; its folder holds record.json")
    model, changed, failed = None if args.model is None else load(args.model), 0, 0
    for folder in folders:
        name = folder.name
        try:
            name = json.loads((folder / "result.json").read_text())["object_id"]
            differences, machine = again(folder, model)
        except (ValueError, OSError) as error:  # this one: the others carry on
            failed += 1
            print(f"{name}: could not be rerun: {error}")
            continue
        changed += bool(differences)
        print(f"{name}: {'differs' if differences else 'the same'}")
        for line in differences + (machine if differences else []):
            print(f"  {line}")
    problems = [f"{changed} of {len(folders)} saved transients differ"] if changed else []
    problems += [f"{failed} of {len(folders)} could not be rerun"] if failed else []
    if problems:
        sys.exit(f"strider: {'; '.join(problems)}")


def merge(args):
    from .runs import merge as join

    inputs, output = [Path(path) for path in args.inputs], args.output
    if len(inputs) == 1 and inputs[0].is_dir():  # a run's folder: its jobs' results
        folder, inputs = inputs[0], sorted(inputs[0].glob("results_job_*_of_*.parquet"))
        if not inputs:
            raise ValueError(f"{folder} holds no jobs' results (results_job_K_of_N.parquet)")
        output = output or folder / "results.parquet"
    if output is None:
        raise ValueError("give -o, the .parquet file to write")
    record = join(inputs, output, partial=args.partial)
    folder = Path(args.inputs[0]) if len(args.inputs) == 1 and Path(args.inputs[0]).is_dir() else None
    if folder is not None:
        (folder / "run.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"Joined {len(inputs)} file{'s' if len(inputs) != 1 else ''} into {output} ({record['status']})")
    if record["settings"].get("accumulate"):  # the build-ups travel in the results: one file of them for the run
        built = accumulation_file(Path(output), folder)
        write_accumulation(output, built)
        print(f"How each result built up in {built}")


def models(args):
    if args.card is not None:
        from .package import read_card

        try:
            path = args.card if Path(args.card).exists() else registry.fetch(args.card)
        except FileNotFoundError:
            raise
        except OSError as error:
            raise OSError(downloading(error)) from None
        print(read_card(path))
        return
    print(f"Model cache: {registry.model_dir()}")
    for name in registry.MODELS:
        default = " (default)" if name == registry.DEFAULT_MODEL else ""
        status = "cached" if registry.cached(name) else f"not downloaded ({registry.MODELS[name]['size'] / 1e6:.0f} MB)"
        print(f"{name}{default}  {status}")


def example_results(results):
    """The numbers `check` compares, for each object of the bundled example, from its results."""
    return {
        key: {
            "class_probabilities": list(result.class_probabilities.values()),
            "equal_prior_probabilities": list(result.equal_prior_probabilities.values()),
            "redshift": [result.redshift, result.redshift_err_high, result.redshift_err_low],
            "redshift_peaks": [value for peak in result.redshift_peaks for value in peak],
            "class_redshifts": [None if np.isnan(z) else z for z in result.class_redshifts.values()],
            "snr_per_100A": result.snr_per_100A,
            "peak_mjd": None
            if result.peak_mjd is None
            else [result.peak_mjd, result.peak_mjd_err_high, result.peak_mjd_err_low],
            "flags": {name: bool(value) for name, value in result.flags.items()},
            "spectra_dropped": sorted(result.spectra_dropped),
        }
        for key, result in results.items()
    }


def check_example(model):
    """Classify the bundled example and compare it with the results stored for ``model``. Returns the differences
    (None if none are stored) and the seconds per transient."""
    objects = read_spectra(EXAMPLE)
    model.classify_many(dict(list(objects.items())[:1]))  # a warm-up, so that the timing is of the steady state
    start = time.perf_counter()
    results = model.classify_many(objects)
    seconds = (time.perf_counter() - start) / len(results)
    entry = json.loads(EXPECTED.read_text()).get(model.fingerprint)
    if entry is None:
        return None, seconds
    stored = {key: value for key, value in entry.items() if key != "model"}
    problems = [f"{key}: {result}" for key, result in results.items() if isinstance(result, str)]
    found = example_results({key: result for key, result in results.items() if not isinstance(result, str)})
    for key, values in found.items():
        kept = stored.get(key)
        if not isinstance(kept, dict):
            problems.append(f"{key}: no stored results")
            continue
        for name, value in values.items():
            if name not in kept:
                problems.append(f"{key}: no stored {name}")
                continue
            expected = kept[name]
            if name in ("flags", "spectra_dropped"):
                same = value == expected
            else:
                value, expected = np.asarray(value, dtype=float), np.asarray(expected, dtype=float)
                within = PEAK_TOLERANCE if name == "peak_mjd" else TOLERANCE
                same = value.shape == expected.shape and np.allclose(
                    value, expected, rtol=0.0, atol=within, equal_nan=True
                )
            if not same:
                problems.append(f"{key}: {name} {value}, stored {expected}")
    return problems, seconds


def check(args):
    import torch

    from . import terminal

    print(
        f"strider {__version__}, Python {platform.python_version()}, NumPy {np.__version__}, PyTorch "
        f"{torch.__version__}, {torch.get_num_threads()} threads, {platform.platform()}"
    )
    available(args.device)
    model = load(args.model, args.device)
    problems, seconds = check_example(model)
    where = terminal.DEVICES[args.device]
    name = registry.name_of(model.name)
    print(f"{name} ({model.fingerprint[:12]}) on {where}: {seconds:.2f} s per transient on the bundled example")
    if problems is None:
        print("No expected results are stored for this model, so only the timing is checked.")
        return
    for problem in problems:
        print(problem)
    print(f"The example {'does not match' if problems else 'matches'} the expected results.")
    if problems:
        sys.exit(1)


def load(name, device="cpu"):
    from .model import load_model

    try:
        return load_model(name, device)
    except FileNotFoundError:
        raise
    except OSError as error:
        raise OSError(downloading(error)) from None


def downloading(error):
    """What to check when a model could not be fetched or stored."""
    return (
        f"{error}. Check the network connection, and that {registry.model_dir()} is writable (or set "
        "STRIDER_MODEL_DIR to a folder that is)"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="strider", description="Classify transients from their Roman prism spectra.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="{classify,merge,info,models,check}")
    model_help = (
        f"a released model's name (default {registry.DEFAULT_MODEL}), a model file's path, or "
        f"{registry.TEST_MODEL}: a small built-in model for checking a setup offline; its results mean nothing"
    )

    sub = commands.add_parser(
        "classify",
        help="classify one transient, or many",
        description="Classify the transients in a file. Print each one's summary, or write the results with -o.",
    )
    given = sub.add_argument_group("input")
    given.add_argument(
        "input",
        help="a CSV or ECSV file of one transient (one row per pixel), or a parquet table of many (one row per "
        "spectrum)",
    )
    given.add_argument(
        "--columns",
        type=column_names,
        metavar="NAME=COLUMN,...",
        help="the file's names for STRIDER's columns, such as object_id=SNID,error=flux_error",
    )
    given.add_argument(
        "--wavelength-unit", default="angstrom", choices=list(WAVELENGTH_UNITS), help="the wavelength unit"
    )
    given.add_argument(
        "--flux-density",
        default="f_lambda",
        choices=list(FLUX_DENSITIES),
        help="flux per unit wavelength (f_lambda, the default) or frequency (f_nu), in any units",
    )
    known = sub.add_argument_group("what you already know")
    known.add_argument(
        "--class",
        dest="classes",
        action="extend",
        type=lambda text: [name for name in (part.strip() for part in text.split(",")) if name],
        metavar="CLASS,...",
        help="allow only these classes, such as Ia or Ia,91bg,Iax; with one class, the redshift, peak date and phases "
        "are that class's",
    )
    known.add_argument("--zmin", type=float, help="the lowest redshift allowed")
    known.add_argument("--zmax", type=float, help="the highest redshift allowed")
    known.add_argument(
        "--host-z",
        metavar="Z[,ERR]",
        help="the host galaxy's redshift and its error (0.001 if left out); for a table, it applies to every transient",
    )
    known.add_argument(
        "--host-z-wrong",
        type=float,
        metavar="P",
        help="the probability that the host redshift is wrong (default 0.05; about 0.03 for a spectroscopic redshift)",
    )
    known.add_argument(
        "--peak-date",
        dest="peak_mjd",
        metavar="MJD,DAYS",
        help="a known peak date and its 1σ error in observer-frame days: about 3 for a SALT3 t0 of a known SN Ia, 1-3 "
        "weeks from photometry of an unknown transient. For SN Ia, the B-band maximum (SALT3 t0), not the peak in a "
        "Roman band. For a table, it applies to every transient",
    )
    chosen = sub.add_argument_group("which spectra and transients")
    chosen.add_argument("--max-spectra", type=int, metavar="N", help="use only the first N usable spectra by date")
    chosen.add_argument(
        "--drop-spectra",
        metavar="N,...",
        help="leave out these spectra, numbered from 1 in the input's order",
    )
    chosen.add_argument("--start", type=float, metavar="MJD", help="use only spectra taken from this date on")
    chosen.add_argument("--end", type=float, metavar="MJD", help="use only spectra taken up to this date")
    chosen.add_argument(
        "--best",
        nargs="?",
        const=1,
        type=int,
        metavar="N",
        help="use only the N spectra with the highest S/N (1 if N is left out), chosen after --drop-spectra, "
        "--start and --end",
    )
    names = lambda text: [name.strip() for name in text.split(",")]  # noqa: E731
    chosen.add_argument("--only", type=names, metavar="ID,...", help="classify only these transients")
    chosen.add_argument("--omit", type=names, metavar="ID,...", help="classify all but these transients")
    get = sub.add_argument_group("what you get")
    get.add_argument(
        "-o",
        "--output",
        help="a folder for all the run's outputs, or one results file (.parquet, .csv or .json)",
    )
    get.add_argument(
        "--report",
        action="store_true",
        help="print the full reports: the summary, then the fit, the phases, the three scores, similar supernovae "
        "and the class probabilities; with --accumulate, the result spectrum by spectrum",
    )
    get.add_argument(
        "--plot",
        nargs="?",
        const=".",
        metavar="FOLDER",
        help="save each figure as <name>.png: in FOLDER, else in the -o folder, else in the current folder",
    )
    get.add_argument(
        "--accumulate",
        action="store_true",
        help="also classify with the first 1, 2, ... spectra, to show the result spectrum by spectrum; shown in "
        "each summary and figure and, with -o, written to a file. Takes about N times as long for N spectra",
    )
    get.add_argument(
        "--probability-maps",
        nargs="?",
        const="",
        metavar="FILE",
        help="write each transient's combined score for every class and redshift, before how common each class is, "
        "and its redshift probabilities to an HDF5 file, in the -o folder if no FILE; needs the io extras",
    )
    get.add_argument(
        "--redshift-curves",
        nargs="?",
        const="",
        metavar="FILE",
        help="write the redshift probabilities in the qp format that LSST DESC tools read, in the -o folder if no "
        "FILE; needs the io extras",
    )
    get.add_argument(
        "--save-transient",
        metavar="FOLDER",
        help="with --only: save each transient's spectra, settings and result in its own folder, to attach to an issue",
    )
    run = sub.add_argument_group("running")
    run.add_argument("--model", help=model_help)
    run.add_argument(
        "--device",
        type=device,
        default="cpu",
        metavar="DEVICE",
        help="cpu (the default), cuda for an NVIDIA GPU, or mps for a Mac's GPU",
    )
    run.add_argument(
        "--workers",
        type=int,
        default=1,
        metavar="N",
        help="classify N transients at once, each on one CPU core (each worker needs about 7 GB of memory); with "
        "GPUs, use one run per GPU instead",
    )
    run.add_argument(
        "--job",
        metavar="K/N",
        help="run as job K of N (K from 0 to N - 1) so that N jobs share one input; strider merge joins them",
    )
    run.add_argument(
        "--resume",
        action="store_true",
        help="continue a stopped .parquet run with the same input, model and settings, or start it if nothing was "
        "saved; not with --probability-maps or --redshift-curves",
    )
    run.add_argument("--verbose", action="store_true", help="log each transient's outcome, time and memory on stderr")
    sub.set_defaults(func=classify)

    sub = commands.add_parser(
        "merge",
        help="join the results of a run's jobs",
        description="Join the .parquet results of a run's jobs (strider classify --job) into one file. The jobs "
        "must share one input, model and settings, each given once. Given a run's folder, it writes results.parquet "
        "there.",
    )
    sub.add_argument("inputs", nargs="+", help="the jobs' results files, or the folder of a run (-o FOLDER)")
    sub.add_argument("-o", "--output", help="the .parquet file to write; for a folder, results.parquet in it")
    sub.add_argument("--partial", action="store_true", help="join them even if some jobs are missing")
    sub.set_defaults(func=merge)

    sub = commands.add_parser(
        "rerun",
        description="Classify transients saved with --save-transient again, with the same model and settings, and "
        "say whether each result is the same.",
    )
    sub.add_argument("folders", nargs="+", help="the saved transients' folders, or folders of them")
    sub.add_argument(
        "--model",
        help=f"a released model's name, {registry.TEST_MODEL}, or a model file's path; by default the saved "
        "run's model",
    )
    sub.set_defaults(func=rerun)

    sub = commands.add_parser(
        "info",
        help="describe this install, or the run that wrote a results file",
        description="Describe this install: the versions, the machine and the models. Given a results file or a "
        "run's folder, describe that run: its model, settings, input and times.",
    )
    sub.add_argument(
        "results", nargs="?", help="a .parquet results file, a run's folder, or the .parts folder of an unfinished run"
    )
    sub.add_argument("--json", action="store_true", help="print it as JSON")
    sub.set_defaults(func=info)

    sub = commands.add_parser("models", help="list the released models", description="List the released models.")
    sub.add_argument("--card", metavar="MODEL", help="print a model's card, given its name or file path")
    sub.set_defaults(func=models)

    sub = commands.add_parser(
        "check",
        help="check the install and a model on the bundled example",
        description="Check the install and a model: print the versions, time the bundled example and compare its "
        "results with the expected ones.",
    )
    sub.add_argument("--model", help="the model, as for classify")
    sub.add_argument(
        "--device", type=device, default="cpu", metavar="DEVICE", help="cpu (the default), cuda or mps, as for classify"
    )
    sub.set_defaults(func=check)

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except KeyboardInterrupt:
        print(stopped(args), file=sys.stderr)
        sys.exit(130)
    except SystemExit as stop:
        if stop.code == 143:  # SIGTERM, as a scheduler stops a job: the transients done were written first
            print(stopped(args), file=sys.stderr)
        raise
    except BrokenProcessPool:
        sys.exit(
            "strider: a worker process stopped, most likely out of memory (about 7 GB each, up to 10 GB for over "
            "100 spectra); use fewer --workers, then --resume"
        )
    except (ImportError, ValueError, OSError) as error:
        sys.exit(f"strider: {error}")


if __name__ == "__main__":
    main()
