"""Results built from fixed numbers, as the model fills them in, and a stand-in for the model that writes them: for
the tests of the report, the results files and the command line, without loading a model.

``data/report_cases.json`` holds four transients: a clear SN Ia, two IIL (``dusty`` and ``clean``) and a faint,
ambiguous transient whose closest match differs from its top class, whose S/N is below its top class's working S/N and
whose peak date is unreliable.
"""

import json
from pathlib import Path

import numpy as np

from strider.io import FLAGS, Classification

CASES = json.loads((Path(__file__).parent / "data" / "report_cases.json").read_text())
CLASSES = ["Ia", "91bg", "Iax", "IIP", "IIL", "IIb", "IIn", "Ib", "Ic", "Ic-BL", "SLSN", "TDE", "ILOT", "KN", "PISN"]
GRID = np.expm1(np.linspace(np.log1p(0.01), np.log1p(3.0), 60))
WIDTHS = np.diff(np.concatenate([GRID[:1], 0.5 * (GRID[:-1] + GRID[1:]), GRID[-1:]]))
DERIVED = (
    "derived_class",
    "derived_redshift",
    "peak_mjd",
    "peak_mjd_err_high",
    "peak_mjd_err_low",
    "peak_unreliable_reason",
    "phase",
    "phase_err_high",
    "phase_err_low",
    "match_quality",
    "match_quality_p",
    "match_quality_part",
    "match_quality_group",
    "network_class",
    "shape_class",
    "light_curve_class",
)


def result(name, **changes) -> Classification:
    """The result of case ``name``, with ``changes`` to its fields."""
    case = CASES[name]
    probabilities = {label: case["class_probabilities"].get(label, 0.0) for label in CLASSES}
    peak = int(np.argmin(np.abs(GRID - case["redshift"])))
    shape = np.exp(-0.5 * ((np.arange(len(GRID)) - peak) / 2.0) ** 2)
    shape /= shape.sum()
    posterior = np.array([shape if p > 0 else np.full(len(GRID), np.nan) for p in probabilities.values()])
    spectra = len(case["spectrum_mjd"])
    flags = {flag: False for flag in FLAGS} | {"peak_unreliable": case["peak_unreliable"]}
    found = Classification(
        model="strider-test-1.0",
        fingerprint="0123456789abcdef" * 4,
        class_probabilities=probabilities,
        equal_prior_probabilities=probabilities,
        p_ia=probabilities["Ia"],
        redshift=case["redshift"],
        redshift_probability=case["redshift_probability"],
        redshift_peaks=[(case["redshift"], case["redshift_probability"])],
        redshift_err_high=case["redshift_err_high"],
        redshift_err_low=case["redshift_err_low"],
        redshift_grid=GRID,
        redshift_cell_widths=WIDTHS,
        redshift_posterior=shape,
        class_redshift_posterior=posterior,
        class_redshifts={label: case["redshift"] if p > 0 else np.nan for label, p in probabilities.items()},
        log_evidence=np.where(
            np.isfinite(posterior), np.log(np.where(np.isfinite(posterior), posterior, 1.0)), -np.inf
        ),
        trained_classes=list(CLASSES),
        flags=flags,
        closest_match=tuple(case["closest_match"]),
        runner_up_class=case["runner_up_class"],
        confidence_gap=case["confidence_gap"],
        class_confidence=case["class_confidence"],
        group_confidence=case["group_confidence"],
        group_confidence_gap=case["group_confidence_gap"],
        warnings=list(case["warnings"]),
        spectra_used=list(range(spectra)),
        spectrum_mjd=case["spectrum_mjd"],
        days_observed=case["days_observed"],
        snr_per_100A=case["snr_per_100A"],
        warning_codes=[*case.get("warning_codes", []), *(code for code in FLAGS if flags[code])],
        closest_templates=[tuple(pair) for pair in case.get("closest_templates", [])],
        **{key: case[key] for key in DERIVED if key in case},
    )
    for key, value in changes.items():
        setattr(found, key, value)
    return found


class Model:
    """A stand-in for `strider.Model` with what the results files read, a ``classify_many`` that gives the cases in
    turn and writes them as the model does, and a ``classify`` that gives the first case. It keeps the options it was
    last given."""

    name, fingerprint, files_sha256 = "strider-test-1.0", "0123456789abcdef" * 4, "fedcba9876543210" * 4
    classes, redshift_grid, widths = CLASSES, GRID, WIDTHS
    prior = {"survey_mass": np.zeros((len(CLASSES), len(GRID)))}

    def classify(self, transient, **options):
        self.options, self.transient = options, transient
        return result(next(iter(CASES)), selection=transient.selection)

    def classify_many(self, objects, output=None, **options):
        from strider.io import ProbabilityMapsFile, ResultsFile
        from strider.runs import run_record

        self.options, names = options, list(CASES)
        self.objects = dict(objects.items() if isinstance(objects, dict) else objects)
        results = {
            key: found if isinstance(found, str) else result(names[n % len(names)], selection=found.selection)
            for n, (key, found) in enumerate(self.objects.items())
        }
        writers = []
        if output is not None:
            record = run_record(self, options, options.get("source"), options.get("job"), options.get("workers", 1))
            writers.append(ResultsFile(output, self, record, options.get("resume", False)))
        if options.get("probability_maps") is not None:
            writers.append(ProbabilityMapsFile(options["probability_maps"], self))
        for writer in writers:
            writer.write(results)
            writer.close()
        return results if output is None else {key: found for key, found in results.items() if isinstance(found, str)}
