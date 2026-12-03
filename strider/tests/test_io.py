"""Reading one transient from a table, a CSV or ECSV file or SMDC files; the report; and writing results by the file's
ending."""

import json
import re
from importlib.resources import files

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

import strider  # noqa: E402
from strider.io import (  # noqa: E402
    FLAGS,
    INDENT,
    LABEL,
    VALUE,
    WIDTH,
    Spectrum,
    Transient,
    _percent,
    read_smdc,
    read_transient,
    results_table,
    write_probability_maps,
    write_redshift_curves,
    write_results,
)
from strider.tests.report_cases import CASES, Model, result  # noqa: E402
from strider.tests.synthetic_package import ARCHIVE  # noqa: E402

CSV = files("strider") / "data" / "example.csv"
SPECTRUM_ROW = re.compile(r"  \d+ +\d+\.\d\d +[-+]\d+\.\d")
# each case's full report as it should read: a "…" row stands for the spectrum rows left out here, and a line
# "(not compared)" for a line the case does not fix
REPORTS = {
    "sn_ia": """
sn_ia
  Class          SN Ia           >99%
  Redshift       1.265 (+0.006, -0.007)
  Peak date      MJD 62828.7 (+3.6, -3.9 days)
  Confidence     High            next best Iax
  Data           16 spectra      over 95 days, S/N 4.1 per 100 A

Report: SN Ia at z 1.26
  Peak date      MJD 62828.7 (+3.6, -3.9 days)
  Stretch        1.08 (+/- 0.75)
  Colour         -0.012 (+/- 0.036)
  Match quality  (not compared)

  Spectrum  Observed (MJD)  Phase (rest-frame days from the peak)
  1         62787.02        -18.4
  2         62797.61        -13.7
  3         62802.73        -11.5
  4         62807.12         -9.5
  5         62812.90         -7.0
…      (6 more spectra)
  12        62860.65        +14.1
  13        62865.92        +16.5
  14        62871.59        +19.0
  15        62877.23        +21.5
  16        62881.89        +23.5
  Each phase is uncertain by (+1.7, -1.6) days, from the peak date.
""",
    "dusty": """
dusty
  Class          IIL             >99%
  Redshift       0.686 (+0.005, -0.004)
  Peak date      MJD 62186.7 (+3.5, -3.4 days)
  Confidence     High            next best IIn
  Data           20 spectra      over 141 days, S/N 5.3 per 100 A
  Notes          dusty: E(B-V) 0.29 (+/- 0.12)

Report: IIL at z 0.69
  Peak date      MJD 62186.7 (+3.5, -3.4 days)
  Host dust      E(B-V) 0.29 (+/- 0.12)  dusty: P(> 0.1) 95%
  Match quality  (not compared)

  Spectrum  Observed (MJD)  Phase (rest-frame days from the peak)
  1         62185.05         -1.0
  2         62190.87         +2.5
  3         62196.57         +5.8
  4         62206.70        +11.8
  5         62212.41        +15.2
…      (10 more spectra)
  16        62291.00        +61.8
  17        62296.01        +64.8
  18        62301.58        +68.1
  19        62306.42        +71.0
  20        62325.68        +82.4
  Each phase is uncertain by (+2.0, -2.1) days, from the peak date.
""",
    "clean": """
clean
  Class          IIL             97%, IIn 3%
  Redshift       1.173 (+0.014, -0.011)
  Peak date      MJD 62766.8 (+/- 5.2 days)
  Confidence     Medium          next best IIn
  Data           17 spectra      over 120 days, S/N 5.3 per 100 A

Report: IIL at z 1.17
  Peak date      MJD 62766.8 (+/- 5.2 days)
  Host dust      E(B-V) < 0.13   most probable: no dust
  Closest known  SN 2013by, SN 2007od, SN 2014G
  Match quality  (not compared)

  Spectrum  Observed (MJD)  Phase (rest-frame days from the peak)
  1         62768.02         +0.6
  2         62775.94         +4.2
  3         62781.46         +6.8
  4         62786.96         +9.3
  5         62792.95        +12.0
…      (7 more spectra)
  13        62860.59        +43.2
  14        62865.89        +45.6
  15        62877.20        +50.9
  16        62881.85        +53.0
  17        62887.87        +55.8
  Each phase is uncertain by (+/- 2.4) days, from the peak date.
""",
    "ambiguous": """
ambiguous
  Class          IIP             66%, IIL 22%, IIb 5%
  Redshift       1.000 (+0.097, -0.052)
  Peak date      MJD 62020.5 (+43.0, -27.8 days)
  Confidence     Low             best match IIL, next best IIP
  Data           62 spectra      over 324 days, S/N 0.8 per 100 A
  Notes          peak date unreliable: it may lie outside the dates tried

Report: IIP at z 1.00
  Peak date      MJD 62020.5 (+43.0, -27.8 days)
  Host dust      not measured    S/N per 100 A below 1
  Match quality  not assessed    S/N per 100 A below 4

  Spectrum  Observed (MJD)  Phase (rest-frame days from the peak)
  1         62139.36         +59.3
  2         62143.75         +61.5
  3         62147.92         +63.6
  4         62154.88         +67.1
  5         62158.54         +68.9
…      (52 more spectra)
  58        62434.15        +206.5
  59        62438.93        +208.9
  60        62443.52        +211.2
  61        62452.89        +215.9
  62        62463.38        +221.1
  Each phase is uncertain by (+13.9, -21.5) days, from the peak date.
""",
}


@pytest.fixture(scope="module")
def model():
    return strider.load_model(ARCHIVE)


def pixel_rows(transient):
    """The transient as columns with one row per pixel."""
    spectra = transient.spectra
    return {
        "mjd": np.concatenate([np.full(len(spectrum.flux), spectrum.mjd) for spectrum in spectra]),
        **{
            name: np.concatenate([getattr(spectrum, name) for spectrum in spectra])
            for name in ("wavelength", "flux", "error")
        },
    }


def same_spectra(found, expected):
    return len(found.spectra) == len(expected.spectra) and all(
        a.mjd == b.mjd
        and all(np.array_equal(getattr(a, name), getattr(b, name), equal_nan=True) for name in ("wavelength", "flux"))
        for a, b in zip(found.spectra, expected.spectra)
    )


def test_the_example_is_one_transient_or_a_batch_and_the_csv_holds_the_same_transient():
    transient = strider.load_example()
    assert isinstance(transient, Transient) and len(transient.spectra) == 11
    assert list(strider.load_example(batch=True)) == ["sn_ia", "masked_and_bad_pixels", "a_masked_block"]
    assert same_spectra(read_transient(CSV), transient)


def test_a_table_takes_the_common_column_names_and_groups_rows_into_spectra():
    transient = strider.load_example()
    rows = pixel_rows(transient)
    renamed = {"TIME": rows["mjd"], "Wavelength": rows["wavelength"], "flux": rows["flux"], "fluxerr": rows["error"]}
    found = Transient.from_table(
        renamed
        | {"host_redshift": np.full(len(rows["mjd"]), 0.5), "host_redshift_error": np.full(len(rows["mjd"]), 0.01)}
    )
    assert same_spectra(found, transient) and np.array_equal(found.spectra[3].error, transient.spectra[3].error)
    assert (found.host_redshift, found.host_redshift_error) == (0.5, 0.01)
    with pytest.raises(ValueError, match="the table has no error column; its columns are TIME, Wavelength, flux"):
        Transient.from_table({key: value for key, value in renamed.items() if key != "fluxerr"})
    with pytest.raises(ValueError, match="repeat a wavelength; give each spectrum its own MJD"):
        Transient.from_table(renamed | {"TIME": np.full(len(rows["mjd"]), 60000.0)})
    with pytest.raises(ValueError, match="gives 2 values of host_redshift"):
        Transient.from_table(renamed | {"host_redshift": np.arange(len(rows["mjd"])) % 2})


def test_pandas_and_astropy_tables_with_units():
    pandas = pytest.importorskip("pandas")
    units = pytest.importorskip("astropy.units")
    from astropy.table import Table

    transient = strider.load_example()
    rows = pixel_rows(transient)
    assert same_spectra(Transient.from_table(pandas.DataFrame(rows).rename(columns={"error": "flux_err"})), transient)
    table = Table(rows)
    table["wavelength"].unit = units.micron
    table["wavelength"] /= 1e4
    table["flux"].unit = table["error"].unit = units.erg / units.s / units.cm**2 / units.AA
    found = Transient.from_table(table)
    np.testing.assert_allclose(found.spectra[0].wavelength, transient.spectra[0].wavelength, rtol=1e-12)
    np.testing.assert_allclose(found.spectra[0].flux, transient.spectra[0].flux, rtol=1e-12)
    from astropy.constants import c

    fnu = (units.Quantity(rows["flux"], table["flux"].unit) * (rows["wavelength"] * units.AA) ** 2 / c).to(units.mJy)
    table["flux"], table["error"] = fnu, fnu * rows["error"] / rows["flux"]
    np.testing.assert_allclose(Transient.from_table(table).spectra[0].flux, transient.spectra[0].flux, rtol=1e-9)


def test_csv_and_ecsv_files(tmp_path):
    pytest.importorskip("astropy")
    from astropy.table import Table

    transient = strider.load_example()
    Table(pixel_rows(transient)).write(tmp_path / "one.ecsv")
    assert same_spectra(read_transient(tmp_path / "one.ecsv"), transient)
    assert same_spectra(read_transient(CSV), transient)
    with pytest.raises(ValueError, match="reads a .csv or .ecsv file"):
        read_transient(tmp_path / "one.txt")


def test_an_ecsv_file_s_units_and_the_options_each_apply_to_their_own_columns(tmp_path):
    units = pytest.importorskip("astropy.units")
    from astropy.table import Table

    transient = strider.load_example()
    rows = pixel_rows(transient)
    to_f_nu = rows["wavelength"] ** 2 / strider.io.SPEED_OF_LIGHT
    # wavelength with its unit, flux per unit frequency without one
    table = Table(rows | {"flux": rows["flux"] * to_f_nu, "error": rows["error"] * to_f_nu})
    table["wavelength"] = table["wavelength"] / 1e4
    table["wavelength"].unit = units.micron
    table.write(tmp_path / "a.ecsv")
    # wavelength without a unit, in microns, flux with its unit
    table = Table(rows | {"wavelength": rows["wavelength"] / 1e4})
    table["flux"].unit = table["error"].unit = units.erg / units.s / units.cm**2 / units.AA
    table.write(tmp_path / "c.ecsv")

    def close(found):
        return all(
            np.allclose(getattr(a, name), getattr(b, name), rtol=1e-9, atol=0)
            for a, b in zip(found.spectra, transient.spectra)
            for name in ("wavelength", "flux", "error")
        )

    assert close(read_transient(tmp_path / "a.ecsv", flux_density="f_nu"))
    assert close(read_transient(tmp_path / "a.ecsv", wavelength_unit="micron", flux_density="f_nu"))
    assert close(read_transient(tmp_path / "c.ecsv", wavelength_unit="micron"))
    with pytest.raises(ValueError, match="the wavelength column is in micron, not the nm that --wavelength-unit gives"):
        read_transient(tmp_path / "a.ecsv", wavelength_unit="nm", flux_density="f_nu")
    with pytest.raises(ValueError, match=r"the flux column is in erg / \(Angstrom s cm2\), not a flux per unit freq"):
        read_transient(tmp_path / "c.ecsv", wavelength_unit="micron", flux_density="f_nu")


def test_a_csv_file_classifies_as_the_table_it_came_from(model):
    result = model.classify(read_transient(CSV))
    assert result.class_probabilities == model.classify(strider.load_example()).class_probabilities


def test_smdc_files_one_per_spectrum(tmp_path):
    h5py = pytest.importorskip("h5py")
    transient = strider.load_example()
    paths = []
    for index, spectrum in enumerate(transient.spectra[:3]):
        paths.append(tmp_path / f"spectrum{index}.h5")
        with h5py.File(paths[-1], "w") as file:
            for name, values in (("lamb", spectrum.wavelength), ("flam", spectrum.flux), ("func", spectrum.error)):
                file[f"combined/data/{name}"] = values
    found = read_smdc(paths, [spectrum.mjd for spectrum in transient.spectra[:3]], 0.5, 0.01)
    assert same_spectra(found, Transient(transient.spectra[:3])) and found.host_redshift == 0.5
    with pytest.raises(ValueError, match="give one MJD for each file: there are 3 files and 1 MJDs"):
        read_smdc(paths, [60000.0])
    with h5py.File(tmp_path / "other.h5", "w") as file:
        file["flux"] = np.ones(3)
    with pytest.raises(ValueError, match="has no combined/data/lamb"):
        read_smdc([tmp_path / "other.h5"], [60000.0])


def reads_as(found, expected):
    """Check a report against ``expected`` line for line: a row ``…`` stands for that many spectrum rows, and a line
    marked ``(not compared)`` for any line with its label."""
    found, k = found.splitlines(), 0
    for line in expected.strip("\n").splitlines():
        if line.startswith("…"):
            skipped = int(line.split("(")[1].split()[0])
            assert all(SPECTRUM_ROW.fullmatch(row) for row in found[k : k + skipped]), found[k : k + skipped]
            k += skipped
        elif line.endswith("(not compared)"):
            assert found[k].startswith(line[: INDENT + LABEL]), (found[k], line)
            k += 1
        else:
            assert found[k] == line
            k += 1
    assert k == len(found)


def labels(text):
    return [line[INDENT : INDENT + LABEL].strip() for line in text.splitlines()[1:]]


@pytest.mark.parametrize("name", list(REPORTS))
def test_each_case_s_report_reads_as_it_should(name):
    one = result(name)
    reads_as(one.report(name), REPORTS[name])
    assert one.report(name).startswith(one.summary(name) + "\n\nReport: ")
    assert str(one) == one.summary() and one.summary().startswith("STRIDER result\n")
    assert one.report(name).isascii() and all(len(line) <= WIDTH for line in one.report(name).splitlines())
    assert (
        labels(one.summary())
        == ["Class", "Redshift", "Peak date", "Confidence", "Data", "Notes"][
            : 6 if name in ("dusty", "ambiguous") else 5
        ]
    )
    assert "68%" not in one.report(name)


def test_every_line_stays_within_79_characters_in_plain_ascii():
    long = "Ia-but-with-a-name-far-too-long-for-any-report"
    one = result(
        "ambiguous",
        class_probabilities={long: 0.4, "IIP-like-and-long-as-well": 0.35, "IIb": 0.25},
        best_match=(long, 1.0),
        next_best_class="IIP-like-and-long-as-well",
        group="stripped-envelope",
        group_confidence="high",
        class_confidence="medium",
        warnings=[
            "second redshift near z 2.10",
            "shape and light curve disagree",
            "z below the IIL training range (z ≥ 0.65)",
        ],
        derived_class=long,
        closest_templates=[("SN 2013by", 0.6), ("a template with a very long name indeed, from somewhere", 0.3)],
        trained_classes=["Ia", "Iax", "KN"],
        flags={flag: True for flag in FLAGS},
        ebv=0.3,
        ebv_err_high=0.1,
        ebv_err_low=0.1,
        p_dusty=0.996,
        ebv_status="measured",
        derived_failures={"closest templates": "ValueError: no template"},
    )
    text = one.report("x" * 120)
    assert all(len(line) <= WIDTH for line in text.splitlines()) and text.isascii()
    assert text.splitlines()[0] == "x" * 76 + "..."
    summary = one.summary()
    for warning in one.warnings[:2]:
        assert f"{' ' * (INDENT + LABEL + VALUE)}{warning}" in summary.splitlines()
    assert "z below the IIL training range (z >= 0.65)" in summary
    assert "  Group          High            stripped-envelope as a whole" in summary.splitlines()
    notes = [
        line[INDENT + LABEL :]
        for line in summary.splitlines()[
            summary.splitlines().index(next(line for line in summary.splitlines() if line.startswith("  Notes"))) :
        ]
    ]
    assert notes[:3] == [
        "joint fit failed",
        "time-series network failed",
        "not measured after an error: closest templates",
    ]
    assert notes[-3:] == [
        "dusty: E(B-V) 0.30 (+/- 0.10)",
        "only SN Ia, Iax, KN trained here; P(Ia) is against these alone",
        "host redshift overruled by the spectra",
    ]
    assert "  Host dust      E(B-V) 0.30 (+/- 0.10)  dusty: P(> 0.1) >99%" in text.splitlines()


def test_one_class_allowed_has_no_next_best_and_no_gap(tmp_path):
    one = result(
        "sn_ia",
        next_best_class=None,
        confidence_gap=np.nan,
        group_confidence_gap=np.inf,
        class_confidence="not assessed",
    )
    assert one.summary().splitlines()[4] == "  Confidence     Not assessed    only class allowed"
    found = json.loads(json.dumps(one.to_dict(), allow_nan=False))
    assert (
        found["next_best_class"] is None and found["confidence_gap"] is None and found["group_confidence_gap"] is None
    )
    row = results_table({"one": one}, Model()).to_pylist()[0]
    assert row["next_best_class"] is None and row["confidence_gap"] is None and row["group_confidence_gap"] is None


def test_where_few_classes_are_trained_the_confidence_line_says_so_and_the_table_keeps_it():
    few = result(
        "sn_ia",
        class_confidence="not assessed",
        group_confidence="not assessed",
        trained_classes=["Ia", "Iax", "KN"],
        flags=dict.fromkeys(FLAGS, False) | {"few_classes_trained": True},
        warning_codes=["few_classes_trained"],
    )
    line = "  Confidence     Not assessed    few classes trained at this redshift"
    assert few.summary().splitlines()[4] == line and few.report().splitlines()[4] == line
    note = "  Notes          only SN Ia, Iax, KN trained here; P(Ia) is against these alone"
    assert few.summary().splitlines()[-1] == note
    found = json.loads(json.dumps(few.to_dict(), allow_nan=False))
    assert found["class_confidence"] == found["group_confidence"] == "not assessed"
    assert found["flags"]["few_classes_trained"] and found["warning_codes"] == ["few_classes_trained"]
    row = results_table({"few": few}, Model()).to_pylist()[0]
    assert row["class_confidence"] == row["group_confidence"] == "not assessed" and row["few_classes_trained"]
    few.next_best_class = None  # nothing to compare comes first
    assert few.summary().splitlines()[4] == "  Confidence     Not assessed    only class allowed"


def test_the_peak_date_reads_as_a_spread_either_side():
    def peak(up, down):
        found = result("sn_ia", peak_mjd=60000.0, peak_mjd_err_high=up, peak_mjd_err_low=down)
        return found.summary().splitlines()[3][INDENT + LABEL :]

    assert peak(3.94, 3.86) == "MJD 60000.0 (+/- 3.9 days)"  # the sides round alike
    assert peak(3.9, 3.8) == "MJD 60000.0 (+3.9, -3.8 days)"
    assert peak(0.4, 0.04) == "MJD 60000.00 (+0.40, -0.04 days)"  # at least one figure on the smaller side
    assert peak(43.0, 28.0) == "MJD 60000.0 (+43.0, -28.0 days)"  # a tenth of a day, as the phases
    assert peak(1.0, 1.0) == "MJD 60000.0 (+/- 1.0 days)"
    assert peak(5.0, -0.3) == "MJD 60000.0 (+5.0, -0.0 days)"  # a negative error shows as 0
    x1 = result("sn_ia", sn_ia_x1=0.78, sn_ia_x1_err_high=0.42, sn_ia_x1_err_low=0.41).report().splitlines()
    assert "  Stretch        0.78 (+0.42, -0.41)" in x1  # two figures, at most two decimals for x1


def test_rounding_error_on_one_side_sets_no_decimals_and_zero_has_no_sign():
    from strider.io import _uncertain

    assert _uncertain(-0.29999994, 0.017, 6e-8) == ("−0.300", "(+0.017, −0.000)")  # a colour at the edge of its range
    assert _uncertain(0.5, 1e-10, 2e-11) == ("0.500", "(± 0.000)")
    assert _uncertain(1.0, 0.0006, 0.2) == ("1.0000", "(+0.0006, −0.2000)")  # one figure, so at most one more decimal
    assert _uncertain(1.0, 0.00004, 0.2) == ("1.00", "(+0.00, −0.20)")
    assert _uncertain(-0.001, 0.02, 0.03, most=2) == ("0.00", "(+0.02, −0.03)")
    assert _uncertain(-0.04, 2.0, 3.0, most=1, signed=True)[0] == "+0.0"
    colour = result("sn_ia", sn_ia_c=-0.29999994, sn_ia_c_err_high=0.017, sn_ia_c_err_low=6e-8).report()
    assert "  Colour         -0.300 (+0.017, -0.000)" in colour.splitlines()


def test_without_a_measured_s_n_the_data_line_gives_none_and_nothing_is_assessed():
    one = result(
        "ambiguous", snr_per_100A=np.nan, match_quality="not assessed: no S/N", ebv_status="not measured: no S/N"
    )
    assert one.summary().splitlines()[5] == "  Data           62 spectra      over 324 days"
    assert one.to_dict()["snr_per_100A"] is None
    report = one.report().splitlines()
    assert "  Match quality  not assessed    no S/N per 100 A" in report
    assert "  Host dust      not measured    no S/N per 100 A" in report
    data = lambda **changes: result("sn_ia", **changes).summary().splitlines()[5]  # noqa: E731
    assert data(snr_per_100A=-0.4).endswith("S/N 0.0 per 100 A")
    assert data(spectra_used=[3], spectrum_mjd=[60000.0], phase=[1.0], phase_err_high=[0.5], phase_err_low=[0.5]) == (
        "  Data           1 spectrum      S/N 4.1 per 100 A"
    )
    assert data(spectra_used=[0, 1], days_observed=1.2).endswith("2 spectra       over 1 day, S/N 4.1 per 100 A")
    assert data(spectra_used=[0, 1], days_observed=0.1).endswith("on one night, S/N 4.1 per 100 A")
    chosen = {"start": 62800.0, "end": None, "spectra_given": 20}
    assert data(selection=chosen).endswith("16 of 20 observed spectra  over 95 days, S/N 4.1 per 100 A")


def test_no_probability_reads_as_0_or_100_percent():
    found = [_percent(p) for p in (0.0, 0.005, 0.0099, 0.01, 0.5, 0.994, 0.995, 1.0)]
    assert found == ["<1%", "<1%", "<1%", "1%", "50%", "99%", ">99%", ">99%"]


def test_dust_is_an_upper_limit_where_its_posterior_peaks_at_none():
    clean = result("clean")
    assert "  Host dust      E(B-V) < 0.13   most probable: no dust" in clean.report().splitlines()
    dusty = result("clean", flags=clean.flags | {"dusty": True}, p_dusty=0.91)
    assert dusty.summary().splitlines()[-1] == "  Notes          dusty: E(B-V) 0.06 (+0.08, -0.04)"
    lines = dusty.report().splitlines()
    first = lines.index("  Host dust      E(B-V) < 0.13   most probable: no dust")
    assert lines[first + 1] == " " * (INDENT + LABEL + VALUE) + "dusty: P(> 0.1) 91%"
    low = result("clean", ebv_status="not measured: S/N below 1").report().splitlines()
    assert "  Host dust      not measured    S/N per 100 A below 1" in low  # it applies, but could not be measured
    for status, name in (("not measured: class", "SLSN"), ("not measured: SN Ia", "Ia")):
        assert "Host dust" not in result("clean", ebv_status=status, derived_class=name).report()  # not for the class


def test_without_the_joint_fit_there_is_no_peak_date_and_no_derived_output(tmp_path):
    one = result("sn_ia")
    for name in (
        "derived_class",
        "derived_redshift",
        "peak_mjd",
        "peak_mjd_err_high",
        "peak_mjd_err_low",
        "phase",
        "phase_err_high",
        "phase_err_low",
        "sn_ia_x1",
        "sn_ia_x1_err_high",
        "sn_ia_x1_err_low",
        "sn_ia_c",
        "sn_ia_c_err_high",
        "sn_ia_c_err_low",
    ):
        setattr(one, name, None)
    one.flags = one.flags | {"fit_failed": True}
    one.fit_failure, one.sn_ia_status = "ValueError: no row is usable", "not measured: joint fit failed"
    lines = one.report().splitlines()
    assert lines[3] == "  Peak date      not measured    joint fit failed"
    assert lines[6] == "  Notes          joint fit failed"
    assert lines[8:11] == ["Report: no derived outputs, the joint fit failed", "", "  Spectrum  Observed (MJD)"]
    assert lines[11] == "  1         62787.02" and len(lines) == 11 + 16
    assert one.status == "time_series_only" and result("sn_ia", flags={"time_series_failed": True}).status == "fit_only"
    row = results_table({"one": one}, Model()).to_pylist()[0]
    assert row["status"] == "time_series_only" and row["peak_mjd"] is None and row["phase"] is None
    assert row["fit_failure"] == "ValueError: no row is usable" and row["fit_failed"] is True


def test_the_group_shows_only_when_clearer_and_the_warnings_sit_under_the_confidence():
    def rows(group, level="medium", warnings=()):
        found = result(
            "clean",
            group="hydrogen-rich SN II",
            group_confidence=group,
            class_confidence=level,
            warnings=list(warnings),
        )
        return found.summary().splitlines()[4:-1]

    assert rows("high") == [
        "  Confidence     Medium          next best IIn",
        "  Group          High            hydrogen-rich SN II as a whole",
    ]
    assert rows("medium") == rows("low") == rows(None) == ["  Confidence     Medium          next best IIn"]
    assert rows("medium", "low")[1] == "  Group          Medium          hydrogen-rich SN II as a whole"
    assert rows("high", warnings=["second redshift near z 2.10"]) == [
        "  Confidence     Medium          next best IIn",
        "                                 second redshift near z 2.10",
        "  Group          High            hydrogen-rich SN II as a whole",
    ]


def test_with_one_class_allowed_no_other_class_is_named_second():
    only = {name: float(name == "Ia") for name in result("sn_ia").class_probabilities}
    one = result("sn_ia", class_probabilities=only, next_best_class=None, confidence_gap=np.nan)
    assert one.second_class is None and one.second_probability is None
    assert one.to_dict()["second_class"] is None
    assert one.summary().splitlines()[1] == "  Class          SN Ia           >99%"
    row = results_table({"one": one}, Model()).to_pylist()[0]
    assert row["second_class"] is row["second_probability"] is row["second_class_redshift"] is None
    assert result("clean").second_class == "IIn"


def test_a_spectrum_without_a_phase_shows_a_dash_and_numpy_scalars_write_as_numbers(tmp_path):
    import pyarrow.csv

    from strider.io import _json_safe

    one = result("sn_ia")
    one.phase, one.phase_err_high = [np.nan, *one.phase[1:]], [np.nan, *one.phase_err_high[1:]]
    rows = one.report().splitlines()
    first = rows.index("  Spectrum  Observed (MJD)  Phase (rest-frame days from the peak)") + 1
    assert rows[first] == "  1         62787.02            -" and rows[first + 1] == "  2         62797.61        -13.7"
    assert rows[first + 16] == "  Each phase is uncertain by (+1.7, -1.6) days, from the peak date."
    assert "nan" not in one.report().lower()
    write_results({"one": one}, tmp_path / "results.csv", Model())
    text = (tmp_path / "results.csv").read_text()
    assert not re.search(r"\b(nan|inf|none)\b", text, re.IGNORECASE)
    phases = pyarrow.csv.read_csv(tmp_path / "results.csv")["phase"][0].as_py().split(" ")
    assert phases[0] == "" and float(phases[1]) == one.phase[1]  # an empty field for the missing phase
    assert _json_safe(np.array(2.5)) == 2.5 and _json_safe(np.array(np.inf)) is None
    assert _json_safe({"n": np.array(3), "ok": np.array(True)}) == {"n": 3, "ok": True}
    assert result("sn_ia", snr_per_100A=np.array(4.1)).to_dict()["snr_per_100A"] == 4.1


def test_the_spectrum_table_numbers_each_spectrum_by_its_place_in_the_input():
    chosen = {"start": 62780.0, "end": None, "spectra_given": 20}
    rows = result("sn_ia", spectra_used=list(range(4, 20)), selection=chosen).report().splitlines()
    first = rows.index("  Spectrum  Observed (MJD)  Phase (rest-frame days from the peak)") + 1
    assert rows[first] == "  5         62787.02        -18.4"
    assert rows[first + 15] == "  20        62881.89        +23.5"


def test_warnings_and_notes_read_plainly():
    from strider.io import NOTE_ORDER, PEAK_NOTES, TRAINING_RANGE_WARNING

    assert TRAINING_RANGE_WARNING.format(name="IIL", start=0.648830235) == "z below the IIL training range (z ≥ 0.65)"
    texts = {  # most serious first
        "fit_failed": "joint fit failed",
        "time_series_failed": "time-series network failed",
        "derived_failed": "not measured after an error: peak date",
        "errors_mismatch": "the stated errors do not match the scatter in the spectra",
        "low_coverage": "the spectra cover too little of the prism's range",
        "poor_match": "poor match to the best template",
        "peak_unreliable": "peak date unreliable: very bright, S/N 150 or more per 100 A",
        "dusty": "dusty: E(B-V) 0.29 (+/- 0.12)",
        "few_classes_trained": "no class trained here",
        "host_redshift_overruled": "host redshift overruled by the spectra",
    }
    assert tuple(texts) == NOTE_ORDER and set(NOTE_ORDER) == set(FLAGS) - {"several_redshift_peaks"}
    dusty = result(
        "dusty",
        trained_classes=[],
        peak_unreliable_reason="very bright",
        derived_failures={"peak date": "ValueError: no date"},
    )
    for flag, text in texts.items():
        dusty.flags = {name: name == flag for name in FLAGS}
        assert dusty.summary().splitlines()[6:] == [f"  Notes          {text}"], flag
    dusty.flags = {name: True for name in FLAGS}
    assert [line[INDENT + LABEL :] for line in dusty.summary().splitlines()[6:]] == list(texts.values())
    assert "Notes" not in str(result("sn_ia")) and PEAK_NOTES["outside the dates tried"] in str(result("ambiguous"))


def test_match_quality_and_closest_templates_in_the_report():
    def report(**changes):
        found = result("clean", **changes).report().splitlines()
        return {line[INDENT : INDENT + LABEL].strip(): line[INDENT + LABEL :] for line in found if line[:2] == "  "}

    assert report(match_quality="good", match_quality_p=0.43)["Match quality"] == "good"
    poor = report(match_quality="poor", match_quality_p=0.012, match_quality_part="light curve")["Match quality"]
    assert poor == "poor            light curve, p 0.012"
    rare = report(match_quality="poor", match_quality_p=1e-5, match_quality_part="spectra")["Match quality"]
    assert rare == "poor            spectra, p < 0.001"
    assert report(match_quality="not assessed: S/N below 4")["Match quality"] == "not assessed    S/N per 100 A below 4"
    assert "Match quality" not in report(match_quality="not assessed: class", derived_class="SLSN")
    assert report()["Closest known"] == "SN 2013by, SN 2007od, SN 2014G"  # names only: the weights are in the files
    unnamed = [("SN 2013by", 0.6), ("IIP template 0", 0.3), ("SN 2014G", 0.1)]
    assert report(closest_templates=unnamed)["Closest known"] == "SN 2013by, SN 2014G"  # real supernovae only
    assert "Closest known" not in report(closest_templates=[("IIP template 0", 1.0)])
    assert "Closest known" not in report(closest_templates=[])
    ia = report(derived_class="Ia", sn_ia_status="not measured: S/N below 1")
    assert ia["Stretch/colour"] == "not measured    S/N per 100 A below 1" and "Closest known" not in ia
    assert "Stretch/colour" not in report() and "Stretch" not in report()  # not SN Ia: left out


def test_select_keeps_the_spectra_taken_between_two_dates_and_says_so():
    from strider.io import select

    transient = strider.load_example()
    dates = sorted(spectrum.mjd for spectrum in transient.spectra)
    assert select(transient) is transient
    found = select(transient, start=dates[2], end=dates[6])
    assert [spectrum.mjd for spectrum in found.spectra] == [
        mjd for mjd in (v.mjd for v in transient.spectra) if dates[2] <= mjd <= dates[6]
    ]
    chosen = {"start": dates[2], "end": dates[6], "best": None, "drop": None, "spectra_given": 11}
    assert found.selection == chosen | {"positions": [2, 3, 4, 5, 6]}
    assert len(select(transient, end=dates[0]).spectra) == 1 and len(select(transient, start=dates[-1]).spectra) == 1
    again = select(found, start=dates[4])
    assert len(again.spectra) == 3 and again.selection["spectra_given"] == 11  # counted from what was first given
    assert again.selection["positions"] == [4, 5, 6]  # positions in what was first given
    with pytest.raises(ValueError, match=r"no spectrum was taken from MJD 70000.0; its spectra run from MJD 6"):
        select(transient, start=70000.0)
    with pytest.raises(ValueError, match="no spectrum was taken up to MJD 1.0"):
        select(transient, end=1.0)
    with pytest.raises(ValueError, match="is after the end"):
        select(transient, start=2.0, end=1.0)
    assert strider.select is select and transient.selection is None


def test_select_keeps_the_spectra_with_the_highest_s_n_after_the_dates():
    from dataclasses import replace

    from strider.io import _snr, select

    transient = strider.load_example()
    snr = np.array([_snr(spectrum) for spectrum in transient.spectra])
    found, top = select(transient, best=3), sorted(np.argsort(-snr)[:3].tolist())
    assert found.selection["positions"] == top  # kept in input order
    assert [spectrum.mjd for spectrum in found.spectra] == [transient.spectra[n].mjd for n in top]
    assert found.selection["best"] == 3 and found.selection["spectra_given"] == 11
    assert select(transient, best=1).selection["positions"] == [int(np.argmax(snr))]
    late = select(transient, start=transient.spectra[5].mjd, best=2)  # the dates first, then the best of those
    assert late.selection["positions"] == sorted((5 + np.argsort(-snr[5:])[:2]).tolist())
    assert len(select(transient, best=40).spectra) == 11
    first = transient.spectra[2]
    twins = replace(transient, spectra=[first, replace(first, mjd=first.mjd - 1.0)])
    assert select(twins, best=1).selection["positions"] == [1]  # a tie goes to the earlier
    with pytest.raises(ValueError, match="best keeps at least 1 spectrum, not 0"):
        select(transient, best=0)


def test_select_leaves_out_spectra_by_number_before_the_other_choices():
    from strider.io import select

    transient = strider.load_example()
    found = select(transient, drop=[5, 2])
    assert found.selection["drop"] == [2, 5] and found.selection["positions"] == [0, 2, 3, 5, 6, 7, 8, 9, 10]
    assert select(transient, drop=[3], best=1).selection["positions"] == [1]  # spectrum 3 is the best, but left out
    later = select(transient, start=transient.spectra[3].mjd)
    assert select(later, drop=[4]).selection["positions"] == list(range(4, 11))  # numbers stay those of the input
    with pytest.raises(ValueError, match="there is no spectrum 12 to leave out: the input has 11 spectra"):
        select(transient, drop=[12])
    with pytest.raises(ValueError, match="no spectrum 2 to leave out: the spectra kept are numbered 4, 5, 6"):
        select(later, drop=[2])
    with pytest.raises(ValueError, match="leaving out spectra 1, 2, .* and 11 leaves no spectrum"):
        select(transient, drop=range(1, 12))
    with pytest.raises(ValueError, match="no spectrum was taken up to MJD"):
        select(transient, drop=[1], end=transient.spectra[0].mjd)


def test_select_keeps_earlier_choices_and_refuses_what_is_not_a_choice():
    from strider.io import select

    transient = strider.load_example()
    dates = sorted(spectrum.mjd for spectrum in transient.spectra)
    twice = select(select(transient, drop=[1]), best=2)
    assert (twice.selection["drop"], twice.selection["best"]) == ([1], 2) and len(twice.spectra) == 2
    assert twice.selection["positions"] == select(transient, drop=[1], best=2).selection["positions"]
    narrowed = select(select(transient, start=dates[2], drop=[4], best=5), end=dates[8], drop=[6], best=3)
    expected = {"start": dates[2], "end": dates[8], "best": 3, "drop": [4, 6], "spectra_given": 11}
    assert {key: narrowed.selection[key] for key in expected} == expected
    assert select(transient, best=np.int64(2), drop=np.array([1])).selection["best"] == 2
    for wrong in ({"best": 2.0}, {"best": True}, {"drop": [True]}, {"drop": [1.0]}, {"start": "61900"}):
        with pytest.raises(TypeError):
            select(transient, **wrong)
    with pytest.raises(ValueError, match="drop takes spectrum numbers counting from 1, as the report numbers them"):
        select(transient, drop=[0, 2])
    for wrong in ({"start": float("nan")}, {"end": np.inf}):
        with pytest.raises(ValueError, match="must be a finite MJD"):
            select(transient, **wrong)


def test_wavelengths_in_microns_or_nm_are_refused_with_the_fix(tmp_path):
    transient = strider.load_example()
    rows = pixel_rows(transient)
    for factor, unit in ((1e-4, "microns"), (0.1, "nm")):
        with pytest.raises(ValueError, match=f"the wavelengths look like {unit} .median [0-9.]+.; STRIDER reads Å"):
            Transient.from_table(rows | {"wavelength": rows["wavelength"] * factor})
    spectra_table(
        {"one": transient},
        tmp_path / "microns.parquet",
        lambda row: row | {"wavelength": [w / 1e4 for w in row["wavelength"]]},
    )
    from strider.io import iter_spectra

    reason = dict(iter_spectra(tmp_path / "microns.parquet"))["one"]
    assert reason.startswith("the wavelengths look like microns") and "--wavelength-unit micron" in reason
    assert len(dict(iter_spectra(tmp_path / "microns.parquet", wavelength_unit="micron"))["one"].spectra) == 11


@pytest.mark.parametrize("ending", ["parquet", "csv", "json"])
def test_results_read_back_as_a_table_in_every_format(ending, tmp_path):
    pytest.importorskip("pandas")
    from strider.io import read_results

    results = {name: result(name) for name in CASES} | {"failed": "ValueError: no usable spectrum"}
    results["sn_ia"].phase = [np.nan, *results["sn_ia"].phase[1:]]
    results["clean"].selection = {"start": None, "end": None, "best": 2, "drop": [3, 7], "spectra_given": 19}
    write_results(results, tmp_path / f"results.{ending}", Model())
    table = read_results(tmp_path / f"results.{ending}")
    assert list(table["object_id"]) == [*CASES, "failed"] and strider.read_results is read_results
    rows = table.set_index("object_id")
    dusty = results["dusty"]
    assert rows.loc["dusty", "top_class"] == "IIL" and rows.loc["dusty", "peak_mjd"] == dusty.peak_mjd
    assert rows.loc["dusty", "phase"] == dusty.phase and rows.loc["dusty", "spectrum_mjd"] == dusty.spectrum_mjd
    first = rows.loc["clean", "closest_templates"][0]
    assert (first["name"] if ending == "json" else first) == "SN 2013by"
    assert np.isnan(rows.loc["sn_ia", "phase"][0] if ending != "json" else np.nan)
    if ending == "json":
        assert rows.loc["sn_ia", "phase"][0] is None and rows.loc["dusty", "class_probabilities"]["IIL"] > 0.99
        return
    assert rows.loc["clean", "closest_templates"] == ["SN 2013by", "SN 2007od", "SN 2014G"]
    assert rows.loc["ambiguous", "warning_codes"] == ["peak_unreliable"] and rows.loc["sn_ia", "warnings"] == []
    assert rows.loc["dusty", "spectra_used"] == list(range(20))
    assert rows.loc["clean", "selection_drop"] == [3, 7] and rows.loc["clean", "selection_best"] == 2
    exploded = table.explode(["spectrum_mjd", "phase", "phase_err_high", "phase_err_low"])
    assert (exploded["object_id"] == "dusty").sum() == 20
    if ending == "parquet":
        assert table.attrs["redshift_grid"] == pytest.approx(Model.redshift_grid.tolist())
        assert table.attrs["record"]["settings"]["schema_version"] == 4
    with pytest.raises(ValueError, match="give a .parquet, .csv or .json file"):
        read_results(tmp_path / "results.txt")


def test_codes_and_flags_are_stable_lists():
    from strider.io import WARNING_CODES

    assert FLAGS == WARNING_CODES[3:] and WARNING_CODES[:3] == (
        "second_redshift",
        "shape_light_curve_disagree",
        "below_training_range",
    )
    assert {"poor_match", "dusty", "peak_unreliable", "fit_failed", "errors_mismatch", "low_coverage"} <= set(FLAGS)


def test_results_follow_the_file_ending(tmp_path):
    import pyarrow.csv

    model = Model()
    results = {name: result(name) for name in CASES} | {"failed": "ValueError: no usable spectrum"}
    results["sn_ia"].confidence_gap = np.inf  # never written as Infinity
    for ending in ("parquet", "csv", "json"):
        write_results(results, tmp_path / f"results.{ending}", model)
    table = pq.read_table(tmp_path / "results.parquet")
    text = (tmp_path / "results.json").read_text()
    found = json.loads(text, parse_constant=lambda name: pytest.fail(f"{name} in the json"))
    summary = pyarrow.csv.read_csv(tmp_path / "results.csv")
    assert "redshift_posterior" not in summary.column_names and summary.column_names[:2] == ["object_id", "top_class"]
    assert summary.column_names == [name for name in table.column_names if name != "redshift_posterior"]
    assert table.schema.metadata[b"schema_version"] == b"4" and set(table.column("schema_version").to_pylist()) == {4}
    renamed = {"class_confidence", "confidence_gap", "snr_per_100A", "best_match_class", "next_best_class"}
    new = {"peak_mjd", "peak_mjd_err_low", "peak_unreliable", "sn_ia_x1", "ebv_upper_limit", "p_dusty", "dusty"}
    new |= {"closest_templates", "match_quality", "phase", "phase_err_high", "spectrum_mjd", "fit_failed", "group"}
    new |= {"redshift_err_high", "redshift_err_low", "redshift_ia_err_high", "sn_ia_c_err_low", "ebv_err_high"}
    assert not [name for name in table.column_names if name.endswith(("_lower", "_upper", "_95"))]
    assert renamed | new <= set(table.column_names)
    for column in table.columns:  # an empty cell, never NaN or infinite
        values = column.combine_chunks()
        if values.type in (pa.float64(), pa.list_(pa.float64())):
            flat = values.flatten() if values.type != pa.float64() else values
            assert np.isfinite(np.asarray(flat.drop_null(), dtype=float)).all(), column
    assert not re.search(r"\b(nan|inf|infinity|none)\b", (tmp_path / "results.csv").read_text(), re.IGNORECASE)
    rows = {row["object_id"]: row for row in table.to_pylist()}
    one, row = results["dusty"], rows["dusty"]
    assert row["top_class"] == one.top_class == found["dusty"]["top_class"] == summary["top_class"][1].as_py()
    assert row["class_confidence"] == one.class_confidence == summary["class_confidence"][1].as_py() == "high"
    assert (row["best_match_class"], row["best_match_redshift"]) == one.best_match
    assert found["dusty"]["best_match"] == {"class": one.best_match[0], "redshift": one.best_match[1]}
    errors = (one.peak_mjd, one.peak_mjd_err_high, one.peak_mjd_err_low)
    assert (row["peak_mjd"], row["peak_mjd_err_high"], row["peak_mjd_err_low"]) == errors
    assert row["spectrum_mjd"] == one.spectrum_mjd and row["phase"] == one.phase and len(row["phase_err_low"]) == 20
    assert row["phase_err_high"] == one.phase_err_high
    assert (row["redshift_err_high"], row["redshift_err_low"]) == (one.redshift_err_high, one.redshift_err_low)
    assert found["dusty"]["redshift_ia_err_high"] == row["redshift_ia_err_high"]
    assert row["dusty"] is True and row["p_dusty"] == one.p_dusty and row["ebv_status"] == "measured"
    assert row["sn_ia_x1"] is None and row["sn_ia_status"] == "not measured: not SN Ia" and row["fit_failed"] is False
    clean = rows["clean"]
    assert clean["closest_templates"] == ["SN 2013by", "SN 2007od", "SN 2014G"] and clean["ebv_upper_limit"] is True
    assert summary["closest_templates"][2].as_py() == "SN 2013by; SN 2007od; SN 2014G"
    assert found["clean"]["closest_templates"][0] == {
        "name": "SN 2013by",
        "weight": results["clean"].closest_templates[0][1],
    }
    assert rows["sn_ia"]["confidence_gap"] is None and found["sn_ia"]["confidence_gap"] is None
    assert (
        rows["ambiguous"]["peak_unreliable"] is True
        and rows["ambiguous"]["peak_unreliable_reason"] == "outside the dates tried"
    )
    assert rows["ambiguous"]["warning_codes"] == ["peak_unreliable"] and found["ambiguous"]["status"] == "ok"
    assert "log_evidence" not in found["dusty"]
    assert len(found["dusty"]["redshift_posterior"]) == len(found["dusty"]["redshift_grid"])
    assert found["failed"]["failure"].startswith("ValueError") and summary["failure"][4].as_py().startswith("Value")
    assert rows["failed"]["status"] == "failed" and rows["failed"]["p_ia"] is None and rows["failed"]["dusty"] is None
    with pytest.raises(ValueError, match="give a file ending in .parquet, .csv, .json"):
        write_results(results, tmp_path / "results.txt", model)


def test_probability_maps_hold_each_transient_s_scores(tmp_path):
    h5py = pytest.importorskip("h5py")
    results = {name: result(name) for name in CASES} | {"failed": "ValueError: no usable spectrum"}
    write_probability_maps(results, tmp_path / "evidence.h5", Model())
    with h5py.File(tmp_path / "evidence.h5") as found:
        assert [name.decode() for name in found["object_id"]] == list(CASES)
        assert set(found) == {
            "redshift_posterior",
            "log_evidence",
            "object_id",
            "classes",
            "redshift_grid",
            "redshift_cell_widths",
            "log_survey_prior",
        }
        np.testing.assert_array_equal(found["log_evidence"][1], results["dusty"].log_evidence.astype(np.float32))
    with pytest.raises(ValueError, match="no transient was classified"):
        write_probability_maps({"failed": "ValueError: no usable spectrum"}, tmp_path / "none.h5", Model())


def test_probability_maps_give_the_posterior_under_any_prior(model, tmp_path):
    h5py = pytest.importorskip("h5py")
    results = model.classify_many(strider.load_example(batch=True)) | {"failed": "ValueError: no usable spectrum"}
    write_probability_maps(results, tmp_path / "evidence.h5", model)
    with h5py.File(tmp_path / "evidence.h5") as found:
        names = [name.decode() for name in found["object_id"]]
        evidence, prior = found["log_evidence"][:], found["log_survey_prior"][:]
        assert names == ["sn_ia", "masked_and_bad_pixels", "a_masked_block"]
        assert [name.decode() for name in found["classes"]] == model.classes and found.attrs["model"] == model.name
    one = results["sn_ia"]
    np.testing.assert_allclose(evidence[0], one.log_evidence, rtol=1e-6)
    # where the model trained, the evidence with the survey prior is the result's posterior
    joint = np.nan_to_num(one.class_redshift_posterior) * np.array(list(one.class_probabilities.values()))[:, None]
    trained = np.isfinite(prior)
    rebuilt = np.exp(evidence[0][trained] + prior[trained])
    np.testing.assert_allclose(rebuilt / rebuilt.sum(), joint[trained] / joint[trained].sum(), rtol=1e-5, atol=1e-9)


def test_redshift_curves_in_qp(tmp_path):
    qp = pytest.importorskip("qp")
    model = Model()
    results = {name: result(name) for name in CASES}
    write_redshift_curves(results, tmp_path / "redshifts.hdf5", model)
    found = qp.read(str(tmp_path / "redshifts.hdf5"))
    assert found.npdf == 4 and list(found.ancil["object_id"]) == list(results)
    one = results["sn_ia"]
    np.testing.assert_allclose(
        found.pdf(model.redshift_grid[1:-1])[0], (one.redshift_posterior / model.widths)[1:-1], rtol=1e-6
    )


def test_a_batch_writes_its_probability_maps_as_it_goes_and_keeps_them_if_it_stops(model, tmp_path, monkeypatch):
    h5py = pytest.importorskip("h5py")
    objects = strider.load_example(batch=True)
    results = model.classify_many(objects, probability_maps=tmp_path / "all.h5", chunk=1)
    with h5py.File(tmp_path / "all.h5") as found:
        assert [name.decode() for name in found["object_id"]] == list(objects)
        assert found["log_evidence"].chunks[0] == 1 and found["log_evidence"].compression == "gzip"
        np.testing.assert_allclose(found["log_evidence"][2], results["a_masked_block"].log_evidence, rtol=1e-6)
    each = model._each

    def stops(*args):
        for n, item in enumerate(each(*args)):
            if n == 2:
                raise KeyboardInterrupt
            yield item

    monkeypatch.setattr(model, "_each", stops)
    with pytest.raises(KeyboardInterrupt):
        model.classify_many(objects, probability_maps=tmp_path / "stopped.h5", chunk=1)
    with h5py.File(tmp_path / "stopped.h5") as found:
        assert [name.decode() for name in found["object_id"]] == list(objects)[:2]


def test_object_ids_need_not_be_text(tmp_path):
    h5py = pytest.importorskip("h5py")
    model = Model()
    results = {n: result(name) for n, name in enumerate(list(CASES)[:3])}
    write_results(results, tmp_path / "results.parquet", model)
    assert pq.read_table(tmp_path / "results.parquet")["object_id"].to_pylist() == ["0", "1", "2"]
    numpy_ids = {np.int64(key): found for key, found in results.items()}
    write_results(numpy_ids, tmp_path / "results.json", model)
    assert list(json.loads((tmp_path / "results.json").read_text())) == ["0", "1", "2"]
    with pytest.raises(ValueError, match="two transients have the id '0'"):
        write_results({0: results[0], "0": results[0]}, tmp_path / "twice.json", model)
    write_probability_maps(results, tmp_path / "evidence.h5", model)
    with h5py.File(tmp_path / "evidence.h5") as found:
        assert [name.decode() for name in found["object_id"]] == ["0", "1", "2"]


def test_a_result_writes_json_without_nan_and_pickles_without_its_spectra():
    import pickle

    one = result("clean", snr_per_100A=np.nan, phase=np.array([np.inf] * 17))
    one._source = "the model and the spectra"
    found = json.loads(json.dumps(one.to_dict(), allow_nan=False))
    assert found["snr_per_100A"] is None and found["phase"] == [None] * 17 and found["redshift_ia"] is None
    assert found["phase_err_high"] == one.phase_err_high and found["ebv_upper_limit"] is True
    assert "redshift_interval_95" not in found and found["redshift_err_low"] == one.redshift_err_low
    assert found["class_redshift_posterior"]["Ia"] == [None] * len(one.redshift_grid)
    copied = pickle.loads(pickle.dumps(one))
    assert copied.class_probabilities == one.class_probabilities and copied.report() == one.report()
    assert not hasattr(copied, "_source") and hasattr(one, "_source")


def test_spectra_written_with_no_host_redshift_read_back(tmp_path):
    """The table keeps an all-empty host_redshift column."""
    from strider.io import read_spectra, write_spectra

    objects = strider.load_example(batch=True)
    assert all(transient.host_redshift is None for transient in objects.values())
    write_spectra(objects, tmp_path / "spectra.parquet")
    found = read_spectra(tmp_path / "spectra.parquet")
    assert list(found) == list(objects)
    assert all(found[key].host_redshift is None and found[key].host_redshift_error is None for key in found)
    assert all(len(found[key].spectra) == len(objects[key].spectra) for key in found)


def test_redshift_curves_need_a_file_qp_can_write(tmp_path):
    from strider.io import RedshiftCurvesFile

    with pytest.raises(ValueError, match="cannot write redshift curves"):
        RedshiftCurvesFile(tmp_path / "curves.csv", Model())


def test_a_fixed_size_list_column_reads_like_a_list_column():
    from strider.io import _rows

    column = pa.array([[1.0, 2.0], [3.0, 4.0]], type=pa.list_(pa.float64(), 2))
    assert [row.tolist() for row in _rows(column)] == [[1.0, 2.0], [3.0, 4.0]]


def spectra_table(objects, path, change=lambda row: row):
    """Write the transients to a table of spectra, one row per spectrum, each row first passed through ``change``."""
    import pyarrow as pa
    from strider.io import write_spectra

    write_spectra(objects, path)
    pq.write_table(pa.Table.from_pylist([change(row) for row in pq.read_table(path).to_pylist()]), path)


def pixels_table(objects, path):
    """Write the transients to a table of spectra, one row per pixel, each spectrum's position its spectrum_id."""
    import pyarrow as pa

    columns = {"object_id": [], "spectrum_id": [], "mjd": [], "wavelength": [], "flux": [], "error": []}
    for key, transient in objects.items():
        for n, spectrum in enumerate(transient.spectra):
            size = len(spectrum.flux)
            for name, values in (
                ("object_id", [key] * size),
                ("spectrum_id", [n] * size),
                ("mjd", [spectrum.mjd] * size),
            ):
                columns[name] += values
            for name in ("wavelength", "flux", "error"):
                columns[name] += getattr(spectrum, name).tolist()
    pq.write_table(pa.table(columns), path)


def test_either_layout_with_its_own_column_names_and_units_reads_the_same_transients(tmp_path):
    from strider.io import SPEED_OF_LIGHT, input_fingerprint, iter_spectra, read_spectra

    objects = strider.load_example(batch=True)

    def own_names_microns_and_f_nu(row):
        wavelength = np.array(row["wavelength"])
        to_f_nu = wavelength**2 / SPEED_OF_LIGHT
        return {
            "SNID": row["object_id"],
            "mjd": row["mjd"],
            "lam": (wavelength / 1e4).tolist(),
            "flux": (np.array(row["flux"]) * to_f_nu).tolist(),
            "flux_error": (np.array(row["error"]) * to_f_nu).tolist(),
            "mask": row["mask"],
        }

    spectra_table(objects, tmp_path / "own.parquet", own_names_microns_and_f_nu)
    mapping = {"object_id": "SNID", "wavelength": "lam", "error": "flux_error"}
    found = dict(iter_spectra(tmp_path / "own.parquet", mapping, wavelength_unit="micron", flux_density="f_nu"))
    assert list(found) == list(objects)
    spectra_table(objects, tmp_path / "no_masks.parquet", lambda row: row | {"mask": None})  # an empty column
    assert all(
        spectrum.mask is None for t in read_spectra(tmp_path / "no_masks.parquet").values() for spectrum in t.spectra
    )
    for key, transient in objects.items():
        for a, b in zip(found[key].spectra, transient.spectra):
            for name in ("wavelength", "flux", "error"):
                np.testing.assert_allclose(getattr(a, name), getattr(b, name), rtol=1e-12)
            assert a.mjd == b.mjd and (a.mask is None) == (b.mask is None)
    one = {"sn_ia": objects["sn_ia"]}
    pixels_table(one, tmp_path / "pixels.parquet")
    found = dict(iter_spectra(tmp_path / "pixels.parquet"))
    assert same_spectra(found["sn_ia"], one["sn_ia"])
    assert input_fingerprint(found["sn_ia"]) == input_fingerprint(one["sn_ia"])


def test_with_one_row_per_pixel_the_spectrum_id_tells_apart_spectra_on_one_date(tmp_path):
    from strider.io import iter_spectra

    transient = strider.load_example()
    same_date = Transient([Spectrum(v.wavelength, v.flux, v.error, 60000.0) for v in transient.spectra[:2]])
    pixels_table({"twice": same_date}, tmp_path / "pixels.parquet")
    found = dict(iter_spectra(tmp_path / "pixels.parquet"))["twice"]
    assert [spectrum.mjd for spectrum in found.spectra] == [60000.0, 60000.0]
    table = pq.read_table(tmp_path / "pixels.parquet").drop_columns(["spectrum_id"])
    pq.write_table(table, tmp_path / "no_spectrum_id.parquet")
    reason = dict(iter_spectra(tmp_path / "no_spectrum_id.parquet"))["twice"]
    assert reason.startswith("the rows at MJD 60000.0 repeat a wavelength")


def test_rows_out_of_order_read_into_one_object_but_cannot_be_streamed(tmp_path):
    import pyarrow as pa
    from strider.io import iter_spectra, read_spectra

    objects = strider.load_example(batch=True)
    spectra_table(objects, tmp_path / "spectra.parquet")
    rows = pq.read_table(tmp_path / "spectra.parquet").to_pylist()
    first, rest = rows[:3], rows[3:]  # sn_ia's first 3 spectra move after the others
    pq.write_table(pa.Table.from_pylist(rest + first), tmp_path / "unsorted.parquet")
    found = read_spectra(tmp_path / "unsorted.parquet")
    assert sorted(found) == sorted(objects) and len(found["sn_ia"].spectra) == 11
    assert [v.mjd for v in found["sn_ia"].spectra] == [
        row["mjd"] for row in rest + first if row["object_id"] == "sn_ia"
    ]
    stream = iter_spectra(tmp_path / "unsorted.parquet")
    with pytest.raises(ValueError, match="the rows of object sn_ia are not together; sort the table by object id"):
        next(stream)  # refused before any object is given, so none is classified from part of its rows


def test_a_problem_with_the_whole_table_stops_the_read(tmp_path):
    from strider.io import iter_spectra, read_spectra

    import pyarrow as pa

    objects = strider.load_example(batch=True)
    spectra_table(objects, tmp_path / "spectra.parquet")
    rows = pq.read_table(tmp_path / "spectra.parquet").to_pylist()
    rows[2]["object_id"] = None
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "no_id.parquet")
    for read in (read_spectra, lambda path: list(iter_spectra(path))):
        with pytest.raises(ValueError, match="row 2 has no object_id; give every row its object's id"):
            read(tmp_path / "no_id.parquet")
    for mapping, message in (
        ({"name": "SNID"}, "cannot map name: STRIDER's column names are object_id"),
        ({"object_id": "SNID"}, "has no column for object_id=SNID"),
        ({"error": "flux"}, r"the column\(s\) flux are given for two of STRIDER's names"),
    ):
        with pytest.raises(ValueError, match=message):
            read_spectra(tmp_path / "spectra.parquet", mapping)
    with pytest.raises(ValueError, match="wavelength_unit must be one of angstrom, nm, micron"):
        read_spectra(tmp_path / "spectra.parquet", wavelength_unit="um")
    with pytest.raises(ValueError, match="flux_density must be one of f_lambda, f_nu"):
        read_spectra(tmp_path / "spectra.parquet", flux_density="fnu")
    spectra_table(objects, tmp_path / "mixed.parquet", lambda row: row | {"error": 1.0})
    with pytest.raises(ValueError, match="must all be lists .one row per spectrum. or all numbers .one row per pixel."):
        read_spectra(tmp_path / "mixed.parquet")


def test_an_object_that_cannot_be_read_gets_its_reason_and_the_others_are_read(tmp_path):
    from strider.io import iter_spectra, read_spectra

    objects = strider.load_example(batch=True)
    late = objects["masked_and_bad_pixels"].spectra[1].mjd

    def broken(row):
        if row["object_id"] == "masked_and_bad_pixels" and row["mjd"] == late:
            return row | {"mjd": None}
        if row["object_id"] == "a_masked_block":
            return row | {"host_redshift": 0.5 if row["mask"] is None else 0.6, "host_redshift_error": 0.01}
        return row

    spectra_table(objects, tmp_path / "broken.parquet", broken)
    found = dict(iter_spectra(tmp_path / "broken.parquet"))
    assert same_spectra(found["sn_ia"], objects["sn_ia"])
    assert found["masked_and_bad_pixels"] == "a spectrum has no finite mjd; give every row its MJD"
    assert found["a_masked_block"].startswith("its host_redshift differs between rows")
    with pytest.raises(ValueError, match="object masked_and_bad_pixels: a spectrum has no finite mjd"):
        read_spectra(tmp_path / "broken.parquet")


def test_an_object_read_across_several_batches_is_the_same(tmp_path, monkeypatch):
    from strider.io import _SpectraTable, iter_spectra

    objects = strider.load_example(batch=True)
    spectra_table(objects, tmp_path / "spectra.parquet")
    pixels_table(objects, tmp_path / "pixels.parquet")
    monkeypatch.setattr(_SpectraTable, "batch_rows", {"spectra": 2, "pixels": 97})
    for name in ("spectra", "pixels"):
        found = dict(iter_spectra(tmp_path / f"{name}.parquet"))
        assert list(found) == list(objects)
        assert all(same_spectra(found[key], objects[key]) for key in objects)


def test_the_input_fingerprint_depends_on_the_input_alone():
    from dataclasses import replace

    from strider.io import input_fingerprint

    transient = strider.load_example()
    fingerprint = input_fingerprint(transient)
    assert fingerprint == "6cc7522e721ba13db274b1022752baa08db2bc7d44d59fde2f8f49b459dadc3b"  # the same on any machine
    first = transient.spectra[0]
    changed = [
        Transient([replace(first, flux=first.flux + np.eye(1, len(first.flux), 7)[0]), *transient.spectra[1:]]),
        Transient([replace(first, mask=np.zeros(len(first.flux), bool)), *transient.spectra[1:]]),
        Transient(transient.spectra[::-1]),
        Transient(transient.spectra, 0.5, 0.01),
    ]
    assert len({fingerprint, *(input_fingerprint(other) for other in changed)}) == 5


def test_each_row_says_how_its_object_was_run(model, tmp_path):
    from strider.io import input_fingerprint

    objects = strider.load_example(batch=True)
    objects["empty"] = Transient([Spectrum(np.arange(3.0), np.ones(3), np.ones(3), 60000.0)])
    model.classify_many(objects, tmp_path / "one.parquet")
    rows = {row["object_id"]: row for row in pq.read_table(tmp_path / "one.parquet").to_pylist()}
    one, result = rows["sn_ia"], model.classify(objects["sn_ia"])
    assert one["status"] == "ok" and one["schema_version"] == 4
    assert one["warning_codes"] == result.warning_codes and one["n_spectra_used"] == len(result.spectra_used)
    assert one["input_fingerprint"] == input_fingerprint(objects["sn_ia"])
    assert one["last_mjd_used"] == max(objects["sn_ia"].spectra[i].mjd for i in result.spectra_used)
    assert one["seconds"] > 0 and one["cpu_seconds"] > 0 and one["peak_memory_mb"] > 50
    assert one["gpu_peak_memory_mb"] is None  # on a CPU
    failed = rows["empty"]
    assert failed["status"] == "failed" and failed["failure"] and failed["p_ia"] is None
    assert failed["input_fingerprint"] == input_fingerprint(objects["empty"]) and failed["seconds"] > 0


def test_inputs_that_differ_where_it_matters_are_read_apart(tmp_path):
    import pyarrow as pa
    from dataclasses import replace

    from strider.io import input_fingerprint, iter_spectra

    transient = strider.load_example()
    first = transient.spectra[0]
    masked = [np.zeros(len(first.flux), np.uint16) for _ in range(2)]
    masked[1][5] = 256  # masks the pixel, as any nonzero value does, though its low byte is 0
    found = [input_fingerprint(Transient([replace(first, mask=mask)])) for mask in masked]
    assert found[0] != found[1]
    big = 2**53 + 1  # the first integer a float64 cannot hold
    size = len(first.flux)
    table = {
        "object_id": ["one"] * 2 * size,
        "spectrum_id": pa.array([big] * size + [big + 1] * size, type=pa.int64()),
        "mjd": [60000.0] * 2 * size,
        "wavelength": [*first.wavelength] * 2,
        "flux": [*first.flux] * 2,
        "error": [*first.error] * 2,
    }
    pq.write_table(pa.table(table), tmp_path / "ids.parquet")
    assert len(dict(iter_spectra(tmp_path / "ids.parquet"))["one"].spectra) == 2
    spectra_table({"one": transient}, tmp_path / "host.parquet", lambda row: row | {"host_redshift": float("inf")})
    reason = dict(iter_spectra(tmp_path / "host.parquet"))["one"]
    assert reason == "its host_redshift is infinite; give a finite value, or leave it empty"


def test_a_missing_numeric_spectrum_id_is_missing(tmp_path):
    import pyarrow as pa

    from strider.io import iter_spectra

    spectrum = strider.load_example().spectra[0]
    size = len(spectrum.flux)
    table = {
        "object_id": ["one"] * size,
        "spectrum_id": pa.array([1.0] * (size - 1) + [float("nan")], type=pa.float64()),
        "mjd": [spectrum.mjd] * size,
        "wavelength": spectrum.wavelength,
        "flux": spectrum.flux,
        "error": spectrum.error,
    }
    pq.write_table(pa.table(table), tmp_path / "nan_id.parquet")
    assert dict(iter_spectra(tmp_path / "nan_id.parquet"))["one"].startswith("a row has no spectrum_id")


def test_a_peak_date_is_read_with_each_transient_like_its_host_redshift(tmp_path):
    from strider.io import input_fingerprint, iter_spectra, read_spectra, write_spectra

    transient = strider.load_example()
    rows = pixel_rows(transient)
    given = Transient.from_table(rows | {"peak_mjd": np.full(len(rows["mjd"]), 61942.2)})
    assert (given.peak_mjd, given.peak_mjd_error) == (61942.2, None) and given.host_redshift is None
    with pytest.raises(ValueError, match="gives 2 values of peak_mjd"):
        Transient.from_table(rows | {"peak_mjd": np.arange(len(rows["mjd"])) % 2 + 61942.0})
    objects = {"dated": Transient(transient.spectra, peak_mjd=61942.2, peak_mjd_error=4.0), "plain": transient}
    write_spectra(objects, tmp_path / "spectra.parquet")
    found = read_spectra(tmp_path / "spectra.parquet")
    assert (found["dated"].peak_mjd, found["dated"].peak_mjd_error) == (61942.2, 4.0)
    assert found["plain"].peak_mjd is None and found["plain"].peak_mjd_error is None
    spectra_table({"one": transient}, tmp_path / "differs.parquet", lambda row: row | {"peak_mjd": row["mjd"]})
    reason = dict(iter_spectra(tmp_path / "differs.parquet"))["one"]
    assert reason == "its peak_mjd differs between rows; give the same peak_mjd on every row of an object"
    # without a peak date the fingerprint survives the round trip; a peak date and its error change it
    assert input_fingerprint(transient) == input_fingerprint(found["plain"])
    assert input_fingerprint(found["dated"]) not in {
        input_fingerprint(transient),
        input_fingerprint(Transient(transient.spectra, peak_mjd=61942.2, peak_mjd_error=5.0)),
    }


def test_a_csv_results_file_keeps_its_ids_and_one_item_lists(tmp_path):
    pytest.importorskip("pandas")
    from strider.io import read_results

    one = result("sn_ia", spectra_used=[4], spectrum_mjd=[62787.0195], phase=[-18.4], phase_err_high=[1.7])
    one.phase_err_low = [1.6]
    write_results({"00123": one, "7": result("dusty")}, tmp_path / "results.csv", Model())
    table = read_results(tmp_path / "results.csv")
    assert table["object_id"].tolist() == ["00123", "7"]
    first = table.iloc[0]
    assert first["spectra_used"] == [4] and first["spectrum_mjd"] == [62787.0195] and first["phase"] == [-18.4]
    assert first["warnings"] == [] and table.iloc[1]["spectra_used"] == list(range(20))


def test_a_transient_level_column_must_hold_numbers(tmp_path):
    from strider.io import iter_spectra

    transient = strider.load_example()
    spectra_table({"words": transient}, tmp_path / "words.parquet", lambda row: row | {"peak_mjd": "soon"})
    assert dict(iter_spectra(tmp_path / "words.parquet"))["words"] == "its peak_mjd must be a number"
    spectra_table({"text": transient}, tmp_path / "text.parquet", lambda row: row | {"host_redshift": "0.85"})
    assert dict(iter_spectra(tmp_path / "text.parquet"))["text"].host_redshift == 0.85  # a number given as text
    rows = pixel_rows(transient)
    with pytest.raises(ValueError, match="its peak_mjd must be a number"):
        Transient.from_table(rows | {"peak_mjd": np.array(["soon"] * len(rows["mjd"]), dtype=object)})
    with pytest.raises(ValueError, match="it gives a peak_mjd_error without a peak_mjd"):
        Transient(transient.spectra, peak_mjd_error=5.0)
    spectra_table({"half": transient}, tmp_path / "half.parquet", lambda row: row | {"peak_mjd_error": 5.0})
    assert dict(iter_spectra(tmp_path / "half.parquet"))["half"].startswith("it gives a peak_mjd_error")
    empty = tmp_path / "empty.csv"  # a CSV whose host_redshift and peak_mjd columns are empty
    lines = CSV.read_text().splitlines()
    empty.write_text("\n".join([lines[0] + ",host_redshift,peak_mjd", *(line + ",," for line in lines[1:])]) + "\n")
    found = read_transient(empty)
    assert found.host_redshift is None and found.peak_mjd is None


def test_without_a_peak_date_the_report_says_why():
    ilot = {"ILOT": 0.9, "TDE": 0.1}
    one = result("clean", class_probabilities=ilot, derived_class="ILOT", peak_mjd=None, peak_mjd_err_high=None)
    one.phase = one.phase_err_high = one.phase_err_low = one.peak_mjd_err_low = None
    assert one.summary().splitlines()[3] == "  Peak date      not measured    no template for ILOT"
    assert "  Peak date      not measured    no template for ILOT" in one.report().splitlines()
    one.derived_failures = {"peak date": "ValueError: no trial date"}
    assert one.summary().splitlines()[3] == "  Peak date      not measured    ValueError: no trial date"
    one.derived_class = None
    one.derived_failures = {}
    assert one.summary().splitlines()[3] == "  Peak date      not measured"


def test_the_given_line_says_what_was_given_besides_the_spectra():
    def given(**changes):
        lines = result("sn_ia", **changes).summary().splitlines()
        first = next((n for n, line in enumerate(lines) if line.startswith("  Given")), len(lines))
        return [line[INDENT + LABEL :] for line in lines[first:] if not line.startswith("  Notes")]

    assert given() == []
    assert given(selection={"best": 1, "spectra_given": 20}) == ["the best spectrum by S/N"]
    assert given(selection={"best": 3, "spectra_given": 20}) == ["the 3 best spectra by S/N"]
    assert given(selection={"drop": [3, 7], "spectra_given": 20}) == ["without spectra 3, 7"]
    both = {"drop": [3], "best": 2, "spectra_given": 20}
    assert given(selection=both) == ["without spectrum 3; the 2 best spectra by S/N"]
    row = results_table({"one": result("sn_ia", selection={"best": 3, "spectra_given": 20})}, Model()).to_pylist()[0]
    assert (row["selection_best"], row["selection_start"], row["spectra_given"]) == (3, None, 20)
    assert given(redshift_range=(1.5, 3.0)) == ["z 1.5 - 3"]
    assert given(redshift_range=(-np.inf, 1.2), given={"classes": ["Ia"]}) == ["class SN Ia; z <= 1.2"]
    chosen = {"start": 62800.0, "end": 62850.5, "spectra_given": 20}
    full = given(
        given={"classes": ["Ia", "Iax"], "host_redshift": (1.27, 0.01), "peak_mjd": (62829.0, 3.0), "max_spectra": 3},
        redshift_range=(1.0, np.inf),
        selection=chosen,
    )
    assert " ".join(full) == (
        "classes SN Ia, Iax; z >= 1; host z 1.270 (+/- 0.010); peak date MJD 62829.0 (+/- 3.0 days); spectra from MJD "
        "62800 to 62850.5; first 3 spectra"
    )


def test_the_given_line_gives_the_dates_and_redshifts_as_given():
    def given(**changes):
        lines = result("sn_ia", **changes).summary().splitlines()
        first = next(n for n, line in enumerate(lines) if line.startswith("  Given"))
        return " ".join(line[INDENT + LABEL :] for line in lines[first:] if not line.startswith("  Notes"))

    chosen = {"start": 61929.48812345, "end": 62100.123456789, "spectra_given": 20}
    assert given(selection=chosen) == "spectra from MJD 61929.48812345 to 62100.123456789"
    # the result's range is clipped to the model's redshifts; the Given line says what was given
    assert given(redshift_range=(0.0, 0.3), given={"redshift_range": (None, 0.3)}) == "z <= 0.3"
    assert given(redshift_range=(0.5, 3.0), given={"redshift_range": (0.5, None)}) == "z >= 0.5"
    assert given(redshift_range=(0.5, 3.0), given={"redshift_range": (0.5, 9.0)}) == "z 0.5 - 9"
    few = {"best": 50, "spectra_given": 16, "positions": list(range(16))}
    assert given(selection=few) == "all 16 spectra (fewer than 50)"
    assert given(selection=few | {"best": 16}) == "the 16 best spectra by S/N"


def test_a_host_redshift_the_spectra_overrule_is_noted():
    near = result("sn_ia", given={"host_redshift": (1.26, 0.01)})
    assert "overruled" not in near.summary()
    far = result("sn_ia", given={"host_redshift": (0.5, 0.01)})
    far.flags["host_redshift_overruled"] = True
    assert far.summary().splitlines()[-1] == "  Notes          host redshift 0.500 overruled by the spectra"
    row = results_table({"far": far}, Model()).to_pylist()[0]
    assert row["host_redshift_overruled"] is True


def test_what_was_given_has_columns_of_its_own(tmp_path):
    pytest.importorskip("pandas")
    from strider.io import read_results

    given = {
        "classes": ["Ia", "Iax"],
        "redshift_range": (None, 1.5),
        "host_redshift": (1.27, 0.01),
        "peak_mjd": (62829.0, 3.0),
    }
    results = {"given": result("sn_ia", given=given), "plain": result("sn_ia"), "failed": "no usable spectrum"}
    names = ["given_classes", "given_redshift_min", "given_redshift_max", "given_host_redshift"]
    names += ["given_host_redshift_error", "given_peak_mjd", "given_peak_mjd_error"]
    rows = {row["object_id"]: row for row in results_table(results, Model()).to_pylist()}
    assert [rows["given"][name] for name in names] == [["Ia", "Iax"], None, 1.5, 1.27, 0.01, 62829.0, 3.0]
    assert all(rows[key][name] is None for key in ("plain", "failed") for name in names)
    write_results(results, tmp_path / "results.csv", Model())
    table = read_results(tmp_path / "results.csv").set_index("object_id")
    assert table.loc["given", "given_classes"] == ["Ia", "Iax"] and table.loc["given", "given_peak_mjd"] == 62829.0


def test_spectra_left_out_are_counted_as_given():
    dropped = {n: "after the first 16 spectra (max_spectra)" for n in range(16, 20)}
    one = result("sn_ia", spectra_dropped=dropped)
    assert one.spectra_given == 20 and "16 of 20 observed spectra  over 95 days" in one.summary()
    row = results_table({"one": one, "all": result("sn_ia")}, Model()).to_pylist()
    assert (row[0]["spectra_given"], row[1]["spectra_given"]) == (20, 16)
    assert row[0]["spectra_dropped"][0] == "spectrum 17: after the first 16 spectra (max_spectra)"  # numbered from 1
    chosen = result("sn_ia", selection={"start": 62800.0, "end": None, "spectra_given": 30}, spectra_dropped=dropped)
    assert chosen.spectra_given == 30  # counted before the spectra were chosen by date


def test_the_closest_known_are_named_for_every_class_but_sn_ia():
    names = [("SN 2013by", 0.6), ("a template with a very long name indeed, from somewhere", 0.3), ("SN 2014G", 0.1)]
    lines = result("clean", closest_templates=names).report().splitlines()
    first = next(n for n, line in enumerate(lines) if line.startswith("  Closest known"))
    assert lines[first : first + 2] == [
        "  Closest known  SN 2013by, a template with a very long name indeed, from",
        "                 somewhere, SN 2014G",
    ]
    assert not any(
        ("Closest" in line or "SALT3 x1 0" in line)
        for line in result("sn_ia", closest_templates=[("SALT3 x1 0, c -0.1", 1.0)]).report().splitlines()
    )


def built_up(name="ambiguous", counts=(1, 2, 3, 30, 62), **changes):
    """A case's result with a build-up made of the case itself at each number of spectra."""
    from strider.io import accumulation

    one = result(name, **changes)
    steps = {k: result(name, spectrum_mjd=one.spectrum_mjd[:k], spectra_used=list(range(k)), **changes) for k in counts}
    one.accumulation = accumulation(steps)
    return one


def test_a_build_up_prints_as_a_table_after_the_report():
    one = built_up()
    lines = one.report("ambiguous").splitlines()
    first = lines.index("How it built up as the spectra arrived")
    assert lines[first + 1].split() == [
        "Spectra",
        "Last",
        "MJD",
        "Class",
        "Redshift",
        "Peak",
        "MJD",
        "(days)",
        "P(Ia)",
    ]
    assert lines[first + 2] == "  1       62139.36 IIP 66% 1.000 (+0.097, -0.052) 62020.5 (+43.0, -27.8) <1%"
    assert len(lines) == first + 7 and all(len(line) <= WIDTH for line in lines)
    assert "How it built up" not in result("ambiguous").report() and "How it built up" not in one.summary()
    long = {"Ia-but-with-a-long-name": 0.9, "IIP": 0.1}
    wide = built_up(class_probabilities=long).report().splitlines()
    first = wide.index("How it built up as the spectra arrived")
    assert wide[first + 1].endswith("P(Ia)") and all(len(line) <= WIDTH for line in wide)  # P(Ia) is always given
    assert wide[first + 2] == "  1       62139.36 Ia-but-with... 1.000 (+0.097, -0.052) 62021 (+43, -28) <1%"


def test_a_wide_build_up_gives_its_peak_dates_to_the_day_and_keeps_each_class_whole():
    wide = {"redshift_err_high": 0.789, "redshift_err_low": 0.042, "peak_mjd_err_high": 105.1}
    lines = built_up("sn_ia", counts=(1, 2, 16), class_probabilities={"Ia": 0.97, "IIP": 0.03}, **wide).report()
    table = lines.splitlines()[lines.splitlines().index("How it built up as the spectra arrived") + 1 :]
    assert all(len(line) <= WIDTH for line in table)
    assert table[1] == "  1        62787.02  SN Ia 97%  1.265 (+0.789, -0.042)  62829 (+105, -4)  >99%"
    narrow = built_up("sn_ia", counts=(1, 16)).report().splitlines()
    assert narrow[-1].endswith("62828.7 (+3.6, -3.9) >99%")  # to a tenth of a day when it fits


def test_a_build_up_travels_in_the_results_row_and_has_a_file_of_its_own(tmp_path):
    pytest.importorskip("pandas")
    from strider.io import BUILD_UP, read_results, write_accumulation

    results = {"slow": built_up(), "plain": result("sn_ia"), "failed": "no usable spectrum"}
    write_results(results, tmp_path / "results.parquet", Model())
    write_results(results, tmp_path / "results.csv", Model())
    rows = {row["object_id"]: row for row in pq.read_table(tmp_path / "results.parquet").to_pylist()}
    assert rows["slow"]["accumulation_spectra"] == [1, 2, 3, 30, 62]
    assert rows["slow"]["accumulation_top_class"] == ["IIP"] * 5 and rows["plain"]["accumulation_spectra"] is None
    back = read_results(tmp_path / "results.csv").set_index("object_id")
    assert back.loc["slow", "accumulation_last_mjd"][-1] == results["slow"].accumulation[-1]["last_mjd"]
    assert write_accumulation(tmp_path / "results.parquet", tmp_path / "accumulation.parquet") == 5
    table = read_results(tmp_path / "accumulation.parquet")
    assert list(table.columns) == ["object_id", *BUILD_UP] and set(table["object_id"]) == {"slow"}
    assert table["spectra"].tolist() == [1, 2, 3, 30, 62] and table["top_class"].tolist() == ["IIP"] * 5
