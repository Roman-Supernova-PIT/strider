"""Load a trained model and classify transients with it.

`Model.classify` rebins the spectra (`strider.preprocess`), scores them with the joint spectral fit and the
time-series network, combines the scores (`strider.posterior`) and adds the derived outputs (`strider.derived`).
`Model.classify_many` runs a batch, writing results as it goes. How it works, in the documentation (docs/ in the
repository), explains the method.
"""

import contextlib
import functools
import hashlib
import logging
import multiprocessing
import numbers
import os
import re
import signal
import sys
import threading
import time
import warnings
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import posterior, registry
from .io import (
    FLAGS,
    PEAK_ERROR_NEEDED,
    TRAINING_RANGE_WARNING,
    UNRELIABLE_WARNING,
    WARNING_CODES,
    WORKING_SNR_WARNING,
    Classification,
    ProbabilityMapsFile,
    RedshiftCurvesFile,
    ResultsFile,
    Transient,
    SECOND_REDSHIFT,
    STATUS_WORDS,
    Spectrum,
    _input_positions,
    _name,
    _Outcome,
    accumulation,
    input_fingerprint,
)
from .package import read_package, training_starts
from .preprocess import Rows, network_rows, rows
from .runs import checked_job, in_job, run_record

__all__ = ["Model", "load_model"]

HOST_REDSHIFT_LIMIT = 5.0
LOG = logging.getLogger("strider")  # a batch's progress: about once a minute, and each object at DEBUG
PROGRESS_SECONDS = 60.0
SAVE_SECONDS = 300.0  # a batch's results are written at least this often, as well as every `chunk` objects
TICK_SECONDS = 30.0  # with workers, how long the batch waits for a result before it checks what is due
TRAINING_MARGIN = 1e-3  # the main redshift is below a class's training range when this far below its first one
JD_START = 2400000.0  # a peak date from here on is a JD, not an MJD
PEAK_DATE_REACH = 365.0  # days: a peak date further than this from every spectrum is refused, as a JD for an MJD
LOW_COVERAGE_ROWS = 68  # bins of 70: spectra filling fewer, by their median, cover too little (1% of simulations)


class Model:
    """A trained STRIDER model. Create one with `load_model`.

    Its parts are built when first used. The released model then needs about 7 GB of memory (8 GB with ``accumulate``,
    up to 10 GB for a transient with over 100 spectra), so load one model per process.

    Attributes
    ----------
    name : str
        The model's name and version, as ``<name>-<version>``.
    fingerprint : str
        A code that identifies the model's files and settings.
    classes : list of str
        The classes it tells apart.
    working_snr : dict
        Each class's working S/N: the S/N per 100 Å from which it was shown to be classified reliably in simulations,
        None where none was; empty if the model gives none.
    redshift_grid : numpy.ndarray
        The redshifts it gives probabilities at, one per redshift cell.
    device : str
        ``cpu``, ``cuda`` or ``mps`` (a Mac's GPU), or one with its index, such as ``cuda:1``.
    """

    def __init__(self, package, device="cpu"):
        from .timeseries import _series_network

        self.package, self.device = package, str(device)
        info, config = package.info, package.config
        self.name, self.fingerprint = f"{info['name']}-{info['version']}", info["fingerprint"]
        self.files_sha256 = package.files_sha256
        self.classes = list(info["classes"])
        self.working_snr = dict(info.get("working_snr", {}))
        self.groups = posterior.class_groups(self.classes)
        self.redshift_grid = package.redshift_grid.astype(np.float64)
        self.widths = posterior.cell_widths(package.redshift_grid)
        self.measure = info["redshift_grid"]["prior_measure"]
        self.prior = posterior.prior_change(package.priors, self.classes, self.redshift_grid, self.widths)
        fusion = config["fusion"]
        self.weights = fusion["fit_weight"], fusion["time_series_weight"]
        self.fit_settings = fusion["free_brightness_ratio"], fusion["exposure_scale"], fusion["class_floor"]
        self.levels = config["class_confidence"]
        series = package.time_series
        # each class's lowest training redshift: the networks' first grid redshift with training transients
        starts = training_starts(series["priors"])
        self.training_start = np.where(starts >= 0, self.redshift_grid[np.maximum(starts, 0)], np.nan)
        self.series_profile = series["profile"]
        for state in series["states"]:  # a network for other classes or redshifts is refused at load, not first use
            _series_network(state, self._trained)

    @property
    def _trained(self):
        return np.isfinite(self.prior["training"])

    @functools.cached_property
    def time_series(self):
        """The time-series network with its template similarity, built when first used, so that a process that only
        hands transients to workers does not hold it."""
        from .comparison import TemplateComparison
        from .timeseries import TimeSeries

        comparison, series = self.package.comparison, self.package.time_series
        comparison = TemplateComparison(
            comparison["state"], comparison["templates"], self.package.redshift_grid, self._trained, self.device
        )
        return TimeSeries(series["states"], series["priors"], comparison, self.device)

    @functools.cached_property
    def joint_fit(self):
        """The joint spectral fit, built when first used."""
        from .spectral_fit import JointFit

        fit = self.package.fit
        return JointFit(
            fit["templates"],
            fit["light_curves"],
            fit["errors"],
            fit["profile"],
            self.package.redshift_grid,
            self._trained,
            self.device,
            no_edge=[self.classes.index(name) for name in self.package.config["fit"].get("no_edge", [])],
        )

    @functools.cached_property
    def derived(self):
        """The derived outputs, built when first used."""
        from .derived import Derived

        fit, derived, config = self.package.fit, self.package.derived, self.package.config
        return Derived(
            self.joint_fit,
            self.classes,
            fit["light_curves"],
            fit["errors"],
            config["fusion"],
            config["derived"],
            names=derived["names"],
            reference=derived["reference"],
        )

    @classmethod
    def from_package(cls, path: str | os.PathLike, device: str = "cpu", threads: int | None = None) -> "Model":
        """Load a model from a model package.

        Parameters
        ----------
        path : str or path-like
            The package file (``.tar.gz``) or its unpacked directory.
        device : str
            ``cpu``, ``cuda`` or ``mps`` (a Mac's GPU), or one with its index, such as ``cuda:1``.
        threads : int, optional
            How many CPU threads PyTorch uses in this process; by default PyTorch's choice.

        Returns
        -------
        strider.Model
        """
        import torch

        from .spectral_fit import _device

        _device(device)  # a device the joint spectral fit cannot run on is refused here, not by each transient
        if threads is not None:
            if not (isinstance(threads, numbers.Integral) and not isinstance(threads, bool) and threads >= 1):
                raise ValueError(f"threads must be a whole number of at least 1, not {threads!r}")
            torch.set_num_threads(int(threads))
        package = read_package(path)
        try:
            return cls(package, device)
        except ValueError as error:
            raise ValueError(f"model package {package.path}: {error}") from None

    def classify(
        self,
        data,
        flux: Sequence[np.ndarray] | None = None,
        error: Sequence[np.ndarray] | None = None,
        mjd: Sequence[float] | None = None,
        mask: Sequence[np.ndarray | None] | None = None,
        *,
        host_redshift: float | None = None,
        host_redshift_error: float | None = None,
        classes: Sequence[str] | None = None,
        class_prior: Mapping[str, float] | None = None,
        redshift_range: tuple[float, float] | None = None,
        redshift_prior: np.ndarray | None = None,
        host_redshift_outlier: float | None = None,
        max_spectra: int | None = None,
        peak_mjd: float | None = None,
        peak_mjd_error: float | None = None,
        peak_mjd_wrong: float | None = None,
    ) -> Classification:
        """Classify one transient and estimate its redshift.

        Parameters
        ----------
        data : strider.Transient, table, or sequence of numpy.ndarray
            A `strider.Transient`, a table with one row per pixel (`strider.Transient.from_table`), or each spectrum's
            wavelength in Å (one array if all spectra share it) with ``flux``, ``error`` and ``mjd``.
        flux, error : sequence of numpy.ndarray, optional
            Each spectrum's flux per unit wavelength (f_λ), in any units shared by all spectra, and its 1σ error.
        mjd : sequence of float, optional
            Each spectrum's date, as an MJD.
        mask : sequence of numpy.ndarray or None, optional
            Each spectrum's pixels to ignore, True where ignored.
        host_redshift, host_redshift_error : float, optional
            The host galaxy's redshift and its 1σ error, as a prior; they override any the transient holds.
        classes : sequence of str, optional
            The only classes allowed.
        class_prior : mapping of str to float, optional
            How common each class allowed is. It replaces the survey prior's class mix; each class keeps its
            redshift distribution. The values need not sum to 1.
        redshift_range : tuple of float, optional
            The lowest and highest redshift allowed.
        redshift_prior : numpy.ndarray, optional
            A probability density at each redshift of `redshift_grid`, such as a photometric P(z), used as given.
        host_redshift_outlier : float, optional
            The chance that the host redshift is wrong, spread over every redshift; 0.05 by default.
        max_spectra : int, optional
            Use only the first this many usable spectra by date, to bound the time; the rest go to ``spectra_dropped``.
        peak_mjd, peak_mjd_error : float, optional
            A known peak date, in MJD, and its 1σ error in observer-frame days; give both. For SN Ia it is the
            B-band maximum. They override any the transient holds.
        peak_mjd_wrong : float, optional
            The chance that the peak date is wrong, spread over every date tried; 0.05 by default.

        Returns
        -------
        strider.Classification
        """
        max_spectra = _checked_max_spectra(max_spectra)
        selection = positions = None
        if flux is None:
            transient = data if isinstance(data, Transient) else Transient.from_table(data)
            data, flux, error, mjd, mask = _spectrum_columns(transient)
            selection, positions = transient.selection, _input_positions(transient)
            if host_redshift is None and host_redshift_error is None:
                host_redshift, host_redshift_error = transient.host_redshift, transient.host_redshift_error
            if peak_mjd is None and peak_mjd_error is None:
                peak_mjd, peak_mjd_error = (getattr(transient, name, None) for name in ("peak_mjd", "peak_mjd_error"))
        peak = _peak_prior(peak_mjd, peak_mjd_error, peak_mjd_wrong)
        host = _host(host_redshift, host_redshift_error, self.redshift_grid)
        priors = self._priors(classes, class_prior, redshift_range, redshift_prior, host_redshift_outlier)
        found, kept, reasons = self._limited(data, flux, error, mjd, mask, max_spectra)
        if peak is not None and np.min(np.abs(found.mjd - peak[0])) > PEAK_DATE_REACH:
            raise ValueError(
                f"peak_mjd {peak[0]:g} is more than {PEAK_DATE_REACH:g} days from every spectrum (MJD "
                f"{found.mjd.min():.1f} to {found.mjd.max():.1f}); give it as an MJD, or leave it out"
            )
        result = self._result(self._evaluate(found, peak_prior=peak), found, host, priors, kept, reasons, peak)
        result.selection = selection
        if positions is not None:  # chosen from more spectra (`strider.select`)
            _in_input(result, positions)
        allowed = None if classes is None else [classes] if isinstance(classes, str) else list(classes)
        given = {
            "classes": allowed,
            "redshift_range": None
            if redshift_range is None
            else tuple(float(end) if np.isfinite(end) else None for end in redshift_range),
            "host_redshift": host,
            "peak_mjd": peak and peak[:2],
            "max_spectra": max_spectra,
        }
        result.given = {name: value for name, value in given.items() if value is not None}
        result._class_prior_given = class_prior is not None  # for the figure's key only
        return result

    def classify_first(
        self,
        data,
        flux: Sequence[np.ndarray] | None = None,
        error: Sequence[np.ndarray] | None = None,
        mjd: Sequence[float] | None = None,
        mask: Sequence[np.ndarray | None] | None = None,
        *,
        steps: Sequence[int] | None = None,
        host_redshift: float | None = None,
        host_redshift_error: float | None = None,
        classes: Sequence[str] | None = None,
        class_prior: Mapping[str, float] | None = None,
        redshift_range: tuple[float, float] | None = None,
        redshift_prior: np.ndarray | None = None,
        host_redshift_outlier: float | None = None,
        peak_mjd: float | None = None,
        peak_mjd_error: float | None = None,
        peak_mjd_wrong: float | None = None,
    ) -> dict[int, Classification]:
        """Classify the first usable spectra by date, one `classify` for each number in ``steps``: how the result
        builds up spectrum by spectrum.

        Parameters
        ----------
        data, flux, error, mjd, mask
            The transient, as `classify` takes it.
        steps : sequence of int or "all", optional
            The numbers of spectra, increasing, such as ``range(3, 9)``, or ``"all"``. By default at most six of 1, 2,
            3, 5, 10 and 20, then all.
        host_redshift, host_redshift_error, classes, class_prior, redshift_range, redshift_prior, host_redshift_outlier
        peak_mjd, peak_mjd_error, peak_mjd_wrong
            The priors, as `classify` takes them.

        Returns
        -------
        dict of int to strider.Classification
            Each result by its number of spectra; ``spectra_used`` gives their positions in the input.
        """
        priors = {
            "host_redshift": host_redshift,
            "host_redshift_error": host_redshift_error,
            "classes": classes,
            "class_prior": class_prior,
            "redshift_range": redshift_range,
            "redshift_prior": redshift_prior,
            "host_redshift_outlier": host_redshift_outlier,
            "peak_mjd": peak_mjd,
            "peak_mjd_error": peak_mjd_error,
            "peak_mjd_wrong": peak_mjd_wrong,
        }
        transient = _transient(data, flux, error, mjd, mask)
        if host_redshift is None and host_redshift_error is None:
            _host(transient.host_redshift, transient.host_redshift_error, self.redshift_grid)
        else:
            _host(host_redshift, host_redshift_error, self.redshift_grid)
        self._priors(classes, class_prior, redshift_range, redshift_prior, host_redshift_outlier)
        _peak_prior(peak_mjd, peak_mjd_error, peak_mjd_wrong)
        order = rows(*_spectrum_columns(transient)).used.tolist()
        positions = _input_positions(transient) or range(len(transient.spectra))
        results = {}
        for k in _steps(steps, len(order)):
            if k == len(order):
                results[k] = self.classify(transient, **priors)
                continue
            first = replace(transient, spectra=[transient.spectra[i] for i in order[:k]], selection=None)
            results[k] = self.classify(first, **priors)
            results[k].selection = transient.selection
            _in_input(results[k], [positions[i] for i in order[:k]])
        return results

    def plot_accumulation(
        self,
        data,
        flux: Sequence[np.ndarray] | None = None,
        error: Sequence[np.ndarray] | None = None,
        mjd: Sequence[float] | None = None,
        mask: Sequence[np.ndarray | None] | None = None,
        *,
        steps: Sequence[int] | None = None,
        path: str | os.PathLike | None = None,
        name: str | None = None,
        true_redshift: float | None = None,
        true_peak_mjd: float | None = None,
        host_redshift: float | None = None,
        host_redshift_error: float | None = None,
        classes: Sequence[str] | None = None,
        class_prior: Mapping[str, float] | None = None,
        redshift_range: tuple[float, float] | None = None,
        redshift_prior: np.ndarray | None = None,
        host_redshift_outlier: float | None = None,
        peak_mjd: float | None = None,
        peak_mjd_error: float | None = None,
        peak_mjd_wrong: float | None = None,
    ):
        """Draw the result's figure with how it built up spectrum by spectrum (`classify_first`). Needs matplotlib.

        Parameters
        ----------
        data, flux, error, mjd, mask
            The transient, as `classify` takes it.
        steps : sequence of int, optional
            The numbers of spectra, as `classify_first` takes them; by default every number, one `classify` each.
        path : str or path-like, optional
            A file to save the figure to, such as ``arrival.png``.
        name : str, optional
            A title for the figure.
        true_redshift, true_peak_mjd : float, optional
            A simulated transient's true redshift and peak date (MJD), drawn as dashed lines.
        host_redshift, host_redshift_error, classes, class_prior, redshift_range, redshift_prior, host_redshift_outlier
        peak_mjd, peak_mjd_error, peak_mjd_wrong
            The priors, as `classify` takes them.

        Returns
        -------
        matplotlib.figure.Figure
        """
        if true_peak_mjd is not None and not (isinstance(true_peak_mjd, numbers.Real) and np.isfinite(true_peak_mjd)):
            raise ValueError(f"true_peak_mjd {true_peak_mjd!r} must be a finite number")
        if true_redshift is not None and not (
            isinstance(true_redshift, numbers.Real) and self.redshift_grid[0] <= true_redshift <= self.redshift_grid[-1]
        ):
            raise ValueError(
                f"true_redshift {true_redshift!r} must be a number within the model's redshifts, "
                f"{self.redshift_grid[0]:g} to {self.redshift_grid[-1]:g}"
            )
        from .plot import figure, pyplot

        pyplot()  # matplotlib is needed before the classifying starts
        priors = {
            "host_redshift": host_redshift,
            "host_redshift_error": host_redshift_error,
            "classes": classes,
            "class_prior": class_prior,
            "redshift_range": redshift_range,
            "redshift_prior": redshift_prior,
            "host_redshift_outlier": host_redshift_outlier,
            "peak_mjd": peak_mjd,
            "peak_mjd_error": peak_mjd_error,
            "peak_mjd_wrong": peak_mjd_wrong,
        }
        results = self.classify_first(data, flux, error, mjd, mask, steps="all" if steps is None else steps, **priors)
        drawn = figure(results[max(results)], name, results, true_redshift, true_peak_mjd)
        if path is not None:
            drawn.savefig(path, dpi=200, bbox_inches="tight")
        return drawn

    def _limited(self, data, flux, error, mjd, mask, max_spectra):
        """The binned spectra, only the first ``max_spectra`` usable by date, their input positions (None if all are
        kept) and why the others are left out."""
        found = rows(data, flux, error, mjd, mask)
        if max_spectra is None or len(found.used) <= max_spectra:
            return found, None, {}
        kept, later = found.used[:max_spectra].tolist(), found.used[max_spectra:].tolist()

        def chosen(values):
            return None if values is None else [values[i] for i in kept]

        shared = len(data) and np.ndim(next(iter(data))) == 0  # one wavelength array for every spectrum
        subset = (
            data if shared else chosen(data),
            chosen(flux),
            chosen(error),
            chosen(list(np.atleast_1d(mjd))),
            chosen(mask),
        )
        reasons = found.dropped | {i: f"after the first {max_spectra} spectra (--max-spectra)" for i in later}
        return rows(*subset), kept, reasons

    def _result(self, output, found, host, priors, kept=None, reasons=None, peak_prior=None):
        result = self._summarise(output, found, host, priors, peak_prior)
        if kept is not None:  # a subset of the spectra (max_spectra): positions in the input
            result.spectra_used = [kept[i] for i in result.spectra_used]
            moved = {kept[i]: reason for i, reason in result.spectra_dropped.items()}
            result.spectra_dropped = dict(sorted((reasons | moved).items()))
        result._source = (self, found, output)  # what result.plot() draws
        return result

    def classify_many(
        self,
        objects: Mapping[str, Transient] | Iterable[tuple[str, "Transient | str"]],
        output: str | os.PathLike | None = None,
        chunk: int = 100,
        plots: str | os.PathLike | None = None,
        *,
        probability_maps: str | os.PathLike | None = None,
        redshift_curves: str | os.PathLike | None = None,
        workers: int = 1,
        classes: Sequence[str] | None = None,
        class_prior: Mapping[str, float] | None = None,
        redshift_range: tuple[float, float] | None = None,
        redshift_prior: np.ndarray | None = None,
        host_redshift_outlier: float | None = None,
        keep: bool = True,
        job: tuple[int, int] | str | None = None,
        resume: bool = False,
        source: Mapping | None = None,
        max_spectra: int | None = None,
        peak_mjd: float | None = None,
        peak_mjd_error: float | None = None,
        peak_mjd_wrong: float | None = None,
        accumulate: bool = False,
    ) -> dict[str, Classification | str]:
        """Classify many transients, optionally writing the results as the batch goes. Running many transients, in
        the documentation (docs/ in the repository), explains runs, jobs and workers.

        Parameters
        ----------
        objects : mapping of str to strider.Transient, or iterable of (str, strider.Transient or str)
            The transients by distinct object id, as `strider.io.read_spectra` or `strider.io.iter_spectra` give
            them; a reason in place of a transient is that object's failure.
        output : str or path-like, optional
            A ``.parquet``, ``.csv`` or ``.json`` results file. A ``.parquet`` output is a run that can resume.
        chunk : int
            Transients classified between writes; results are also written at least every 5 minutes.
        plots : str or path-like, optional
            A folder for each object's figure, ``<object id>.png``.
        probability_maps, redshift_curves : str or path-like, optional
            Files for the probability maps (HDF5) and the redshift posteriors (qp).
        workers : int
            Transients classified at once, each in its own process on one CPU core with its own model (about 7 GB).
            In a script, call it under ``if __name__ == "__main__":``.
        classes, class_prior, redshift_range, redshift_prior, host_redshift_outlier : optional
            The priors, as `classify` takes them, for every object.
        max_spectra, peak_mjd, peak_mjd_error, peak_mjd_wrong : optional
            As `classify` takes them, for every object.
        accumulate : bool
            Also keep how each result built up (`classify_first`), at about one `classify` per spectrum used.
        keep : bool
            Keep every result in the returned dict; ``False`` keeps only the failures, so memory stays flat.
        job : tuple of int or str, optional
            Classify only job k of n, as (k, n) or ``"k/n"``.
        resume : bool
            Carry on a ``.parquet`` run that stopped, skipping the objects saved; with none, start one.
        source : mapping, optional
            The input file's ``path``, ``sha256``, ``columns``, ``wavelength_unit`` and ``flux_density``, recorded
            so that a stopped run can resume.

        Returns
        -------
        dict
            Each object's result, or the reason it failed, by object id in the input's order.
        """
        priors = {
            "classes": classes,
            "class_prior": class_prior,
            "redshift_range": redshift_range,
            "redshift_prior": redshift_prior,
            "host_redshift_outlier": host_redshift_outlier,
        }
        self._priors(**priors)  # a mistake in them stops the batch before it starts
        _peak_prior(peak_mjd, peak_mjd_error, peak_mjd_wrong)
        max_spectra = _checked_max_spectra(max_spectra)
        if not (isinstance(workers, numbers.Integral) and workers >= 1):
            raise ValueError(f"workers must be a whole number of at least 1, not {workers!r}")
        if not (isinstance(chunk, numbers.Integral) and chunk >= 1):
            raise ValueError(f"chunk must be a whole number of at least 1, not {chunk!r}")
        if workers > 1 and not self.device.startswith("cpu"):
            raise ValueError("workers runs on CPU cores: load the model with device='cpu', or use workers=1")
        workers = int(workers)  # a NumPy integer too, as a plain number for the run's record
        if plots is not None:
            from .plot import pyplot

            pyplot()  # matplotlib is needed before the batch starts
            Path(plots).mkdir(parents=True, exist_ok=True)
        chosen = [Path(p).resolve() for p in (output, probability_maps, redshift_curves) if p is not None]
        if len(set(chosen)) < len(chosen):
            raise ValueError("the results, probability maps and redshift curves need different files")
        if resume and (probability_maps is not None or redshift_curves is not None):
            raise ValueError("resume continues the results only; leave out the probability maps and redshift curves")
        job = None if job is None else checked_job(job)
        options = {
            "max_spectra": max_spectra,
            "peak_mjd": peak_mjd,
            "peak_mjd_error": peak_mjd_error,
            "peak_mjd_wrong": peak_mjd_wrong,
        }
        source = dict(source or {}) | {
            key: value for key, value in options.items() if key != "max_spectra" and value is not None
        }
        options["accumulate"] = source["accumulate"] = bool(accumulate)
        record = run_record(self, priors, source=source, job=job, workers=workers, max_spectra=max_spectra)
        results, writers, order = {}, [], []
        with contextlib.ExitStack() as files, _stop_on_sigterm():  # every file is finished, however the batch ends
            if output is not None:
                writers.append(ResultsFile(output, self, record, resume))
                # joined only if the batch ends without an error or a stop, with every object of the input done
                files.push(lambda stopped, *_, writer=writers[0]: writer.close(complete=stopped is None, seen=order))
            for kind, path in ((ProbabilityMapsFile, probability_maps), (RedshiftCurvesFile, redshift_curves)):
                if path is not None:
                    writers.append(files.enter_context(contextlib.closing(kind(path, self))))
            pending = [{} for _ in writers]  # each file's transients not yet written to it
            try:
                pairs = _distinct(objects, order)
                if job is not None:
                    pairs = ((key, transient) for key, transient in pairs if in_job(key, job))
                if resume:
                    pairs = _unsaved(pairs, writers[0].saved)
                progress, written = _Progress(workers), time.monotonic()

                def take(key, outcome):
                    for message in getattr(outcome, "warnings", ()):
                        LOG.warning("%s: %s", key, message)
                    result = outcome.result
                    if keep or isinstance(result, str):
                        results[key] = result
                    for writer, waiting in zip(writers, pending):
                        waiting[key] = outcome if isinstance(writer, ResultsFile) else result

                stream = self._each(pairs, priors, options, plots, workers)
                try:
                    for key, outcome in stream:
                        if outcome is not None:  # else a pause while workers run: a time to write what is due
                            take(key, outcome)
                            progress.add(key, outcome)
                        progress.report()
                        due = time.monotonic() - written >= SAVE_SECONDS
                        if pending and pending[0] and (len(pending[0]) >= chunk or due):
                            _write(writers, pending)
                            written = time.monotonic()
                except BaseException:  # a stop while handling a result: what workers had finished is kept too
                    for key, outcome in _finished_before_stop(stream):
                        take(key, outcome)
                    raise
                progress.finish()
            finally:  # a stopped batch (an error, Ctrl-C) first writes the transients done
                _write(writers, pending)
        return {key: results[key] for key in order if key in results}

    def _each(self, pairs, priors, options, plots, workers):
        """Each object's id and outcome (`_for_batch`), in order or, with workers, as each finishes."""
        if workers == 1:
            for key, transient in pairs:
                yield key, self._for_batch(key, transient, priors, options, plots)
            return
        pool = ProcessPoolExecutor(
            workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_start_worker,
            initargs=(Path(self.package.path).resolve(), self.files_sha256, plots is not None),
        )
        running = {}  # ids by future: up to twice as many as workers, so none waits and the input is read as needed
        try:  # a dead worker stops the batch with an error rather than leaving it waiting
            for key, transient in pairs:
                if isinstance(transient, str):
                    yield key, _Outcome(transient)
                    continue
                running[pool.submit(_worker_result, (key, transient, priors, options, plots))] = key
                while len(running) >= 2 * workers:
                    yield from _finished_jobs(running, TICK_SECONDS)
            while running:
                yield from _finished_jobs(running, TICK_SECONDS)
        except GeneratorExit:  # the batch takes no more results: end the workers
            _end(pool)
            raise
        except BaseException:  # a stop here: end the workers, hand over the results already finished, then stop
            _end(pool)
            for future in [future for future in running if future.done() and not future.cancelled()]:
                if future.exception() is None:
                    yield running.pop(future), future.result()
            raise
        pool.shutdown(wait=True)

    def _for_batch(self, key, transient, priors, options, plots):
        """One object's outcome in a batch, with the time and memory it took and the warnings it gave."""
        if isinstance(transient, str):
            return _Outcome(transient)
        self.joint_fit, self.time_series  # built outside the transient's try, so a failure to build stops the batch
        _reset_gpu_peak(self.device)
        started, cpu = time.perf_counter(), time.process_time()
        with warnings.catch_warnings(record=True) as caught:  # logged by name in the main process, not printed here
            warnings.simplefilter("always")
            options = dict(options)
            accumulate, steps = options.pop("accumulate", False), None
            try:
                transient = transient if isinstance(transient, Transient) else Transient.from_table(transient)
                result = self.classify(transient, **priors, **options)
            except Exception as error:
                transient, result = transient if isinstance(transient, Transient) else None, _reason(error)
            if accumulate and not isinstance(result, str):
                steps = self._built_up(transient, result, priors, options)
            elapsed, cpu = time.perf_counter() - started, time.process_time() - cpu
            result = self._finished(result, plots, key, steps)
        facts = _input_facts(transient, result)
        memory = _peak_memory_mb(), _gpu_peak_memory_mb(self.device)
        return _Logged(result, *facts, elapsed, cpu, *memory, [str(item.message) for item in caught])

    def _built_up(self, transient, result, priors, options):
        """Classify the first 1, 2, ... spectra a result used and keep the build-up in its ``accumulation``; None,
        with a warning, if that fails."""
        peak = {name: options[name] for name in ("peak_mjd", "peak_mjd_error", "peak_mjd_wrong")}
        try:
            steps = self.classify_first(transient, steps=range(1, len(result.spectra_used) + 1), **priors, **peak)
        except Exception as error:
            warnings.warn(f"the build-up could not be computed ({_reason(error)})")
            return None
        result.accumulation = accumulation(steps)
        result._build_up_classes = [step._ranked()[:3] for _, step in sorted(steps.items())]  # for the report only
        return steps

    def _finished(self, result, plots, key, steps=None):
        """A batch result, its figure saved first if ``plots`` is a folder, without the spectra it holds."""
        if not isinstance(result, str):
            if plots is not None:
                try:
                    _save_figure(result, Path(plots), key, steps)
                except Exception as error:
                    warnings.warn(f"the figure could not be saved ({type(error).__name__}: {error})")
            del result._source  # it holds the spectra: too much to keep for a batch
        return result

    def _priors(
        self, classes=None, class_prior=None, redshift_range=None, redshift_prior=None, host_redshift_outlier=None
    ):
        """The user's priors, checked, as `strider.posterior.summarise` takes them; an open end of a redshift range
        becomes the grid's."""
        found = {}
        allowed = np.ones(len(self.classes), dtype=bool)
        if classes is not None:
            classes = [classes] if isinstance(classes, str) else list(classes)
            if not classes or any(name not in self.classes for name in classes):
                raise ValueError(f"classes {classes} must be some of this model's classes: {', '.join(self.classes)}")
            allowed = np.isin(self.classes, classes)
            found["classes"] = allowed
        if class_prior is not None:
            unknown = sorted(set(class_prior) - set(self.classes))
            missing = [name for name, kept in zip(self.classes, allowed) if kept and name not in class_prior]
            if unknown or missing:
                raise ValueError(
                    f"class_prior must give a value for each class allowed, and only for classes of this "
                    f"model; it lacks {missing} and has the unknown {unknown}"
                )
            share = np.array([float(class_prior.get(name, 0.0)) for name in self.classes]) * allowed
            if not (np.isfinite(share).all() and (share >= 0.0).all() and share.sum() > 0.0):
                raise ValueError(f"class_prior {dict(class_prior)} must be finite and not negative, with some above 0")
            found["class_prior"], found["classes"] = share, allowed & (share > 0.0)
        change = np.zeros(len(self.redshift_grid))
        if redshift_range is not None:
            low, high = (float(value) for value in redshift_range)
            if not low < high:
                raise ValueError(f"redshift_range {tuple(redshift_range)} must be (lowest, highest), lowest first")
            change = posterior.redshift_range_log_prior(self.redshift_grid, low, high)
            if not np.isfinite(change).any():
                given = (
                    f"{low:g} to {high:g}"
                    if np.isfinite(low) and np.isfinite(high)
                    else f"from {low:g} up"
                    if np.isfinite(low)
                    else f"up to {high:g}"
                )
                raise ValueError(
                    f"the redshift range {given} is outside the model's redshifts, "
                    f"{self.redshift_grid[0]:g} to {self.redshift_grid[-1]:g}"
                )
            found["redshift_bounds"] = (max(low, self.redshift_grid[0]), min(high, self.redshift_grid[-1]))
        if redshift_prior is not None:
            density = np.asarray(redshift_prior, dtype=np.float64)
            if density.shape != self.redshift_grid.shape or not (
                np.isfinite(density).all() and (density >= 0.0).all() and density.sum() > 0.0
            ):
                raise ValueError(
                    f"redshift_prior must give a density at each of the {len(self.redshift_grid)} "
                    "redshifts of model.redshift_grid, finite and not negative, with some above 0"
                )
            change = change + posterior.redshift_density_log_prior(self.widths, self.measure, density)
        if redshift_range is not None or redshift_prior is not None:
            found["redshift_prior"] = change
        if host_redshift_outlier is not None:
            if not (isinstance(host_redshift_outlier, numbers.Real) and 0.0 <= host_redshift_outlier < 1.0):
                raise ValueError(f"host_redshift_outlier {host_redshift_outlier!r} must be a number from 0 up to 1")
            found["host_outlier"] = float(host_redshift_outlier)
        return found

    def _evaluate(self, found: Rows, factor: float | None = None, peak_prior=None) -> dict:
        """The two parts' scores of the binned spectra: ``fit`` (`strider.spectral_fit.FitResult`) and ``time_series``
        (classes, z), the latter reading the flux divided by ``factor`` (by default the transient's level). A part
        that fails is None, with its reason; if both fail, the transient fails."""
        import torch

        output = {"fit": None, "fit_failure": None, "time_series": None, "time_series_failure": None}
        joint_fit, time_series = self.joint_fit, self.time_series  # a part that cannot be built is the model's error
        try:
            with _exact_float32(self.device):
                output["fit"] = joint_fit.fit(found.mjd, found.flux, found.error, peak_prior)
        except ValueError as error:
            output["fit_failure"] = _reason(error)
        try:
            flux, error = network_rows(found, self.series_profile, factor)
            with torch.inference_mode(), _exact_float32(self.device):
                output["time_series"] = time_series.score(found.mjd, flux, error)
        except ValueError as error:  # a transient without a flux level too (`strider.preprocess.NoLevelError`)
            output["time_series_failure"] = _reason(error)
        if output["fit"] is None and output["time_series"] is None:
            raise ValueError(
                f"neither part could be used: the joint spectral fit ({output['fit_failure']}) "
                f"nor the time-series network ({output['time_series_failure']})"
            )
        parts = (
            ("fit", "joint spectral fit", "time-series network"),
            ("time_series", "time-series network", "joint spectral fit"),
        )
        for key, part, other in parts:
            if output[f"{key}_failure"] is not None:
                warnings.warn(
                    f"the {part} could not be used ({output[f'{key}_failure']}); the result uses only the {other}"
                )
        return output

    def _summarise(self, output, found, host=None, priors=None, peak_prior=None) -> Classification:
        """The result from the scores (`_evaluate`), the binned spectra, the host redshift and the user's priors,
        with the derived outputs if the joint spectral fit could be used."""
        from .derived import failed

        priors = priors or {}
        training = self.prior["training"]
        fit = output["fit"]
        free, tied, series = self._parts(output)
        log_joint = posterior.fuse(free + tied, series, training, *self.weights)
        matched = posterior.match(
            free,
            tied,
            series,
            training,
            *self.weights,
            self.redshift_grid,
            self.levels,
            classes=priors.get("classes"),
            redshift_bounds=priors.get("redshift_bounds"),
            groups=self.groups,
        )
        summary = posterior.summarise(
            log_joint, self.redshift_grid, self.widths, self.measure, self.prior, host, **priors
        )
        probabilities = dict(zip(self.classes, summary["class_probabilities"].tolist()))
        top = int(np.argmax(summary["class_probabilities"]))
        warned, codes = list(matched["warnings"]), list(matched["warning_codes"])
        peaks = summary["redshift_peaks"]
        if len(peaks) > 1:  # another redshift peak holds 10% of the probability or more (`posterior.redshift_peaks`)
            warned.append(SECOND_REDSHIFT.format(redshift=peaks[1][0], probability=peaks[1][1]))
            codes.append("second_redshift")
        if summary["redshift"] < self.training_start[top] - TRAINING_MARGIN:
            warned.append(TRAINING_RANGE_WARNING.format(name=self.classes[top], start=self.training_start[top]))
            codes.append("below_training_range")
        working = self.working_snr.get(self.classes[top], np.nan)  # NaN where the model gives none
        if priors.get("classes") is not None and priors["classes"].sum() == 1:
            working = np.nan  # the one class allowed: given, not found
        if working is None:
            warned.append(UNRELIABLE_WARNING.format(name=_name(self.classes[top])))
            codes.append("no_working_snr")
        elif found.snr_per_100A < working:  # never with a NaN: none given, or no S/N measured
            warned.append(WORKING_SNR_WARNING.format(name=_name(self.classes[top]), snr=working))
            codes.append("below_working_snr")
        if fit is None:
            derived, failures = failed(), {}
        else:  # at the grid redshift nearest the top class's own redshift
            z = summary["class_redshifts"][top]
            cell = int(np.argmin(np.abs(self.redshift_grid - (z if np.isfinite(z) else summary["redshift"]))))
            derived, failures = self._derived(found, fit, top, cell, peak_prior)
        flags = dict.fromkeys(FLAGS, False) | summary["flags"] | derived.flags
        flags |= {"fit_failed": fit is None, "time_series_failed": output["time_series"] is None}
        flags["derived_failed"] = bool(failures)
        if host is not None:  # outside the redshift's central 95% interval
            low, high = posterior.central_interval(
                self.redshift_grid, summary["redshift_posterior"], 0.95, summary["redshift_range"]
            )
            flags["host_redshift_overruled"] = not low <= host[0] <= high
        rows = np.isfinite(found.flux) & np.isfinite(found.error) & (found.error > 0)
        flags["low_coverage"] = bool(np.median(rows.sum(1)) < LOW_COVERAGE_ROWS)
        if flags["few_classes_trained"]:  # the classes trained there are too few to compare the best with
            matched |= dict.fromkeys(("class_confidence", "group_confidence"), "not assessed")
        following = matched["next_best_class"]
        used = (output["time_series"] is not None, fit is not None, fit is not None)
        network, shape, light_curve = (
            self.classes[found] if kept and found is not None else None
            for found, kept in zip(matched["preferred_classes"], used)
        )
        return Classification(
            model=self.name,
            fingerprint=self.fingerprint,
            class_probabilities=probabilities,
            equal_prior_probabilities=dict(zip(self.classes, summary["equal_prior_probabilities"].tolist())),
            p_ia=probabilities["Ia"],
            redshift=summary["redshift"],
            redshift_probability=summary["redshift_probability"],
            redshift_peaks=summary["redshift_peaks"],
            redshift_err_high=summary["redshift_err_high"],
            redshift_err_low=summary["redshift_err_low"],
            redshift_grid=self.redshift_grid,
            redshift_cell_widths=self.widths.astype(np.float64),
            redshift_posterior=summary["redshift_posterior"],
            class_redshift_posterior=summary["class_redshift_posterior"],
            class_redshifts=dict(zip(self.classes, summary["class_redshifts"].tolist())),
            log_evidence=summary["log_evidence"],
            trained_classes=[name for name, kept in zip(self.classes, summary["trained_here"]) if kept],
            flags=flags,
            closest_match=(self.classes[matched["best_class"]], matched["best_redshift"]),
            runner_up_class=None if following is None else self.classes[following],
            confidence_gap=matched["confidence_gap"],
            class_confidence=matched["class_confidence"],
            warnings=warned,
            spectra_used=found.used.tolist(),
            spectrum_mjd=found.mjd.tolist(),
            days_observed=float(found.mjd[-1] - found.mjd[0]),
            snr_per_100A=float(found.snr_per_100A),
            group_confidence=matched["group_confidence"],
            group_confidence_gap=matched["group_confidence_gap"],
            network_class=network,
            shape_class=shape,
            light_curve_class=light_curve,
            spectra_dropped=found.dropped,
            redshift_range=summary["redshift_range"],
            warning_codes=[code for code in WARNING_CODES if code in codes or flags.get(code)],
            fit_failure=output["fit_failure"],
            time_series_failure=output["time_series_failure"],
            derived_failures=failures,
            **derived.fields(),
        )

    def _parts(self, output):
        """The shape, light-curve and network scores (`_evaluate`) as the fusion weighs them, (classes, z) each; a part
        that failed adds nothing."""
        zero = np.where(np.isfinite(self.prior["training"]), 0.0, -np.inf)
        fit = output["fit"]
        free, tied = (
            (zero, zero) if fit is None else posterior.fit_parts(*fit.evidence, fit.exposure, *self.fit_settings)
        )
        return free, tied, zero if output["time_series"] is None else output["time_series"]

    def _derived(self, found, fit, cls, cell, peak_prior=None):
        """The derived outputs at class ``cls`` and grid redshift ``cell`` (indices), and the reason each that raised
        an error failed, each warned of."""
        prepared = self.joint_fit.prepare(found.mjd, found.flux, found.error, peak_prior)
        with _exact_float32(self.device):
            out, failures = self.derived(prepared, found.mjd, cls, cell, fit.exposure, float(found.snr_per_100A))
        for name, reason in failures.items():
            warnings.warn(f"the {name} could not be measured ({reason}); the class and redshift are kept")
        return out, failures


_worker_model = None


def _reason(error):
    return f"{type(error).__name__}: {error}"


@contextlib.contextmanager
def _stop_on_sigterm():
    """Let SIGTERM stop a batch as Ctrl-C does, so the transients done are written first (main thread only)."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL if previous is None else previous)


def _write(writers, pending):
    """Write each file's waiting transients, emptying its list first so that none is written twice; a stop that
    comes meanwhile is held until they are written."""
    with _stops_held():
        for n, writer in enumerate(writers):
            waiting, pending[n] = pending[n], {}
            if waiting:
                writer.write(waiting)


@contextlib.contextmanager
def _stops_held():
    """Hold Ctrl-C and SIGTERM until the block ends, then let them through (main thread only)."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    held, previous = [], {}
    for stop in (signal.SIGINT, signal.SIGTERM):
        previous[stop] = signal.getsignal(stop)
        signal.signal(stop, lambda number, _: held.append(number))
    try:
        yield
    finally:
        for stop, handler in previous.items():
            signal.signal(stop, signal.SIG_DFL if handler is None else handler)
        for number in held[:1]:
            signal.raise_signal(number)


@contextlib.contextmanager
def _exact_float32(device):
    """Turn TF32 off on a GPU for the block, so that results match a CPU's up to float32 rounding."""
    import torch

    if not str(device).startswith("cuda"):
        yield
        return
    saved = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


def _start_worker(path, files_sha256, plots):
    """Load the model in a worker process, on one core, and check it is the caller's."""
    global _worker_model
    if plots:
        import matplotlib

        matplotlib.use("Agg")
    _worker_model = Model.from_package(path, threads=1)
    if _worker_model.files_sha256 != files_sha256:
        raise RuntimeError(f"the model package at {path} changed after it was loaded")


class _Progress:
    """A batch's progress in the ``strider`` log: each object at DEBUG, a count every `PROGRESS_SECONDS` at INFO."""

    def __init__(self, workers):
        self.done = self.failed = 0
        self.memory = None  # the most memory a process has used, in MB
        self.started = self.reported = time.monotonic()
        self.last_line = None  # the counts the last progress line gave
        LOG.info("classifying on %d worker%s", workers, "s" if workers > 1 else "")

    def add(self, key, outcome):
        self.done += 1
        result = outcome.result
        self.failed += isinstance(result, str)
        if outcome.peak_memory_mb is not None:
            self.memory = max(self.memory or 0.0, outcome.peak_memory_mb)
        if LOG.isEnabledFor(logging.DEBUG):
            status = STATUS_WORDS["failed" if isinstance(result, str) else result.status]
            took = "" if outcome.seconds is None else f" in {_duration(outcome.seconds)}"
            memory = "" if outcome.peak_memory_mb is None else f", peak memory {outcome.peak_memory_mb:.0f} MB"
            LOG.debug("%s: %s%s%s", key, status, took, memory, extra=self._counts())

    def report(self):
        """Log the counts, if not logged for `PROGRESS_SECONDS`."""
        if time.monotonic() - self.reported >= PROGRESS_SECONDS:
            self.reported, self.last_line = time.monotonic(), (self.done, self.failed)
            took = _duration(self.reported - self.started)
            classified = self.done - self.failed
            LOG.info("%d classified, %d failed, after %s", classified, self.failed, took, extra=self._counts())

    def finish(self):
        """Log the end, with the counts unless the last progress line has just given them."""
        if self.last_line == (self.done, self.failed) and time.monotonic() - self.reported < 5.0:
            LOG.info("finished", extra=self._counts())
        else:
            took = _duration(time.monotonic() - self.started)
            classified = self.done - self.failed
            LOG.info("finished: %d classified, %d failed, in %s", classified, self.failed, took, extra=self._counts())

    def _counts(self):
        """The counts and the most memory so far, on each record, for `strider.terminal.LiveLine`."""
        return {"done": self.done, "failed": self.failed, "peak_memory_mb": self.memory}


def _duration(seconds):
    """Seconds as text: 12 s, 3 min 12 s, or 2 h 05 min."""
    seconds = round(seconds)
    if seconds < 60:
        return f"{seconds} s"
    if seconds < 3600:
        return f"{seconds // 60} min {seconds % 60:02d} s"
    return f"{seconds // 3600} h {seconds % 3600 // 60:02d} min"


def _peak_prior(date, error, wrong=None):
    """The joint fit's peak-date prior (`strider.spectral_fit.peak_prior_of`), or None."""
    from .spectral_fit import peak_prior_of

    if date is None and error is not None:
        raise ValueError("peak_mjd_error needs a peak_mjd")
    if date is not None and error is None:
        raise ValueError(f"peak_mjd needs its peak_mjd_error. {PEAK_ERROR_NEEDED}")
    if wrong is not None and not (isinstance(wrong, numbers.Real) and 0 <= wrong < 1):
        raise ValueError(f"peak_mjd_wrong {wrong!r} must be a number from 0 up to 1")
    prior = peak_prior_of(None if date is None else (date, error, wrong))
    if prior is not None and prior[0] >= JD_START:
        raise ValueError(
            f"peak_mjd {prior[0]:.15g} looks like a JD, not an MJD; give MJD = JD − 2400000.5, here "
            f"{prior[0] - 2400000.5:.15g}"
        )
    return prior


def _checked_max_spectra(value):
    if value is not None and not (isinstance(value, numbers.Integral) and value >= 1):
        raise ValueError(f"max_spectra must be a whole number of at least 1, or None for all, not {value!r}")
    return None if value is None else int(value)


def _distinct(objects, order):
    """The objects as (id, transient) pairs, each id added to ``order``; a repeated id stops the batch."""
    seen = set()
    for key, transient in objects.items() if isinstance(objects, Mapping) else objects:
        if str(key) in seen:
            raise ValueError(f"two transients have the id {str(key)!r}; give each a distinct id")
        seen.add(str(key))
        order.append(key)
        yield key, transient


def _unsaved(pairs, saved):
    """The (id, transient) pairs not saved by the run being resumed; one saved from another input stops it."""
    for key, transient in pairs:
        if str(key) not in saved:
            yield key, transient
            continue
        if isinstance(transient, str):
            given = None
        else:
            given = input_fingerprint(
                transient if isinstance(transient, Transient) else Transient.from_table(transient)
            )
        if given != saved[str(key)]:
            raise ValueError(
                f"transient {key} differs from the one the stopped run saved: the input changed; write to a new output"
            )


class _Stop(Exception):
    """Thrown into a batch's stream when the batch stops outside it (`_finished_before_stop`)."""


def _finished_before_stop(stream):
    """The results the workers had finished when the batch stopped outside the stream: thrown `_Stop`,
    `Model._each` ends its workers and hands them over."""
    found = []
    try:
        item = stream.throw(_Stop())
        while True:
            if item[1] is not None:
                found.append(item)
            item = next(stream)
    except (_Stop, StopIteration):
        return found


def _finished_jobs(running, timeout=None):
    """The id and outcome of each finished job, taken out of ``running``; (None, None) if none finishes within
    ``timeout``. A job whose worker died raises after the others are handed over."""
    done, _ = wait(running, timeout=timeout, return_when=FIRST_COMPLETED)
    if not done:
        yield None, None
        return
    failed = None
    for future in done:
        key = running.pop(future)
        if future.exception() is None:
            yield key, future.result()
        elif failed is None:
            failed = future.exception()
    if failed is not None:
        raise failed


def _end(pool):
    """Stop a pool's workers now, without waiting for the jobs they hold."""
    for process in list((getattr(pool, "_processes", None) or {}).values()):
        process.terminate()
    pool.shutdown(wait=False, cancel_futures=True)


def _worker_result(job):
    return _worker_model._for_batch(*job)


@dataclass
class _Logged(_Outcome):
    """A batch's outcome with the warnings classifying the object gave, to log under its name."""

    warnings: list[str] = field(default_factory=list)


def _input_facts(transient, result):
    """The input's fingerprint and the MJD of the last spectrum used (None where unknown)."""
    if transient is None:
        return None, None
    dates = [] if isinstance(result, str) else result.spectrum_mjd
    return input_fingerprint(transient), max(dates, default=None)


def _peak_memory_mb():
    """The most memory this process has held at once, in MB, not what one object needed; None on Windows."""
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS, KiB on Linux
    return (peak if sys.platform == "darwin" else peak * 1024) / 1e6


def _reset_gpu_peak(device):
    """Start measuring anew the most memory PyTorch allocates on a CUDA GPU (`_gpu_peak_memory_mb`)."""
    if str(device).startswith("cuda"):
        import torch

        torch.cuda.reset_peak_memory_stats(device)


def _gpu_peak_memory_mb(device):
    """On a CUDA GPU, the most memory PyTorch allocated since `_reset_gpu_peak`; on a Mac's GPU, the memory it holds
    for this process, which keeps what PyTorch frees for reuse and so is close to the most used; in MB. None on a
    CPU."""
    import torch

    device = str(device)
    if device.startswith("cuda"):
        return torch.cuda.max_memory_allocated(device) / 1e6
    if device.startswith("mps"):
        return torch.mps.driver_allocated_memory() / 1e6
    return None


def _save_figure(result, folder, key, steps=None):
    """Save a result's figure in ``folder`` (`figure_name`), with the build-up if ``steps`` are given."""
    import matplotlib.pyplot as plt

    from .plot import figure

    if steps is None:
        plt.close(result.plot(Path(folder) / figure_name(key), name=str(key)))
        return
    drawn = figure(result, str(key), steps)
    drawn.savefig(Path(folder) / figure_name(key), dpi=200, bbox_inches="tight")
    plt.close(drawn)


def figure_name(key):
    """``<key>.png``, other characters than letters, digits, '.', '-' and '_' as '_'. A short hash is added if any
    was replaced or the key has a capital, so that 'a/b' and 'a_b', or 'SN1' and 'sn1', never share a file."""
    key = str(key)
    safe = re.sub(r"[^\w.-]", "_", key)
    return f"{safe}.png" if safe == key.lower() else f"{safe}-{hashlib.sha256(key.encode()).hexdigest()[:8]}.png"


def _in_input(result, positions):
    """Give a result's spectra used and left out by their positions in the input, each spectrum's in ``positions``."""
    result.spectra_used = [positions[i] for i in result.spectra_used]
    result.spectra_dropped = dict(sorted((positions[i], reason) for i, reason in result.spectra_dropped.items()))


def _spectrum_columns(transient):
    """A transient's wavelength, flux, error, mjd and mask, each a list over its spectra."""
    names = ("wavelength", "flux", "error", "mjd", "mask")
    return [[getattr(spectrum, name) for spectrum in transient.spectra] for name in names]


def _transient(data, flux, error, mjd, mask):
    """The transient of `Model.classify`'s inputs, each spectrum's arrays as given."""
    if flux is None:
        return data if isinstance(data, Transient) else Transient.from_table(data)
    if error is None:
        raise ValueError("flux errors are required; give the 1σ error of every pixel")
    if len(data) and np.ndim(next(iter(data))) == 0:  # one wavelength array for every spectrum, as `rows` reads it
        data = [np.asarray(data, dtype=np.float64)] * len(flux)
    parts = (data, flux, error, mask if mask is not None else [None] * len(flux), np.atleast_1d(mjd))
    if len({len(part) for part in parts}) > 1:
        raise ValueError(
            "wavelength, flux, error, mask and mjd must give the same number of spectra; they give "
            + ", ".join(str(len(part)) for part in parts)
        )
    return Transient([Spectrum(w, f, e, t, m) for w, f, e, m, t in zip(*parts)])


def _steps(steps, count):
    """The numbers of spectra `Model.classify_first` uses, of the ``count`` it can use in all."""
    if steps is None:
        fewer = [k for k in (1, 2, 3, 5, 10, 20) if k < count]
        return [k for k in fewer if k != 2 or len(fewer) < 6] + [count]  # at most six
    if isinstance(steps, str) and steps == "all":
        return list(range(1, count + 1))
    if isinstance(steps, (numbers.Number, str)):
        raise ValueError(f"steps {steps!r} must be a sequence of numbers of spectra, such as [5] or range(3, 9)")
    steps = list(steps)
    whole = all(isinstance(k, numbers.Integral) and not isinstance(k, bool) and k >= 1 for k in steps)
    if not steps or not whole or steps != sorted(set(steps)):
        raise ValueError(f"steps {steps} must be numbers of spectra, whole and at least 1, in increasing order")
    if steps[-1] > count:
        raise ValueError(f"steps go up to {steps[-1]} spectra, but this transient has {count} that can be used")
    return steps


def _host(redshift, error, grid):
    """A host redshift and its error, or None; refused more than `HOST_REDSHIFT_LIMIT` errors outside the grid,
    where it would weigh no grid redshift."""
    if redshift is None and error is None:
        return None
    if redshift is None or error is None:
        raise ValueError("give host_redshift and host_redshift_error together, or neither")
    if not all(isinstance(value, numbers.Real) for value in (redshift, error)):
        raise ValueError(f"host_redshift {redshift!r} and host_redshift_error {error!r} must be numbers")
    if not (np.isfinite(redshift) and np.isfinite(error) and error > 0.0):
        raise ValueError(f"host_redshift {redshift} must be finite and host_redshift_error {error} positive")
    reach = HOST_REDSHIFT_LIMIT * error
    if not grid[0] - reach <= redshift <= grid[-1] + reach:
        raise ValueError(
            f"host_redshift {redshift} ± {error} lies more than {HOST_REDSHIFT_LIMIT:g} errors outside "
            f"the model's redshift range, {grid[0]:g} to {grid[-1]:g}; check it, or leave it out"
        )
    return float(redshift), float(error)


def load_model(
    name: str | os.PathLike | None = None, device: str = "cpu", sha256: str | None = None, threads: int | None = None
) -> Model:
    """Load a model. A released model is downloaded on first use.

    Parameters
    ----------
    name : str or path-like, optional
        A released model's name (``strider models``), ``"test"`` for the bundled test model, or a package's path;
        the default model if left out.
    device : str
        ``cpu``, ``cuda`` or ``mps`` (a Mac's GPU), or one with its index, such as ``cuda:1``.
    sha256 : str, optional
        A package file's expected sha256. A released model is always checked against its own.
    threads : int, optional
        How many CPU threads PyTorch uses in this process; by default PyTorch's choice.

    Returns
    -------
    strider.Model

    Raises
    ------
    FileNotFoundError
        If ``name`` looks like a path and there is no package there.
    ValueError
        If ``name`` is not a released model, or the package cannot be read.
    """
    named = name is None or str(name) in (*registry.MODELS, registry.TEST_MODEL)
    if not named and (Path(name).exists() or len(Path(name).parts) > 1 or str(name).endswith(".tar.gz")):
        if sha256 is not None:
            if not Path(name).is_file():
                raise ValueError("sha256 checks a package file; give the .tar.gz, not its directory")
            found = hashlib.sha256(Path(name).read_bytes()).hexdigest()
            if found != sha256.lower():
                raise ValueError(f"{name} has sha256 {found}, not the {sha256} expected")
        return Model.from_package(Path(name), device, threads)
    return Model.from_package(registry.fetch(name), device, threads)
