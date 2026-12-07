Running STRIDER
===============

Classify one transient with ``model.classify``, or many with ``model.classify_many``. On the command line, use
``strider classify``. The `tutorial <tutorial.ipynb>`__ shows each step, and `Reading a result <reading.rst>`__
explains what comes back.

Inputs
------

Correct the spectra for Milky Way dust and subtract the host galaxy's light; the model was trained without either.
Give each transient's spectra in one flux unit, with 1σ errors that describe the noise; errors far from the true noise
mislead both parts (``errors_mismatch`` flags it). Flux per unit frequency works with ``--flux-density f_nu``.

STRIDER reads a transient's prism spectra, each taken on one date. For each pixel of each spectrum, it needs:

- ``mjd``: the date of the spectrum, as an MJD in days;
- ``wavelength``: the observer-frame wavelength, in Å;
- ``flux``: the flux per unit wavelength (f_λ), in any units, the same for every spectrum of a transient;
- ``error``: the 1σ error of the flux, in the same units;
- ``mask`` (optional): True for pixels to ignore.

Spectra can come in any order. With one spectrum, any MJD will do. STRIDER ignores pixels whose flux or error is not
finite, or whose error is not positive.

STRIDER uses the prism's range, 7,600 to 17,800 Å, and ignores pixels outside it. It rebins each spectrum onto 70
wavelength bins. A spectrum with data in fewer than 20 bins is left out, and the result says why. Spectra whose
pixels are wider than STRIDER's wavelength bins, such as JWST's prism near 1 µm, must be rebinned onto finer pixels
first; STRIDER refuses them.

The S/N per 100 Å that STRIDER reports is the S/N of all the spectra used, combined, per 100 Å of wavelength,
averaged over 1.0-1.6 µm; it grows as spectra are added.

One transient
-------------

A CSV file with one row per pixel is the simplest. The rows with one MJD are one spectrum.

.. code-block:: python

    import strider
    from strider.io import read_transient

    model = strider.load_model()
    result = model.classify(read_transient("my_transient.csv"))
    print(result)  # the summary; print(result.report()) gives the full report
    result.plot("my_transient.png")

Other inputs work the same way:

- An ECSV file. If its columns have units, STRIDER converts them. This needs astropy.
- A pandas or astropy table: ``model.classify(table)``.
- Lists with one array per spectrum: ``model.classify(wavelength, flux, error, mjd)``.

In a table of one transient, ``time`` can stand for ``mjd``, and ``flux_err`` or ``fluxerr`` for ``error``.

Many transients
---------------

For many transients, use a parquet table with one row per spectrum. Its columns are ``object_id``, ``mjd``,
``wavelength``, ``flux``, ``error`` and, optionally, ``mask``, ``host_redshift`` and ``host_redshift_error``, and
``peak_mjd`` and ``peak_mjd_error``. Each row of ``wavelength``, ``flux``, ``error`` and ``mask`` is a list.
``strider.io.write_spectra`` writes such a table:

.. code-block:: python

    from strider import Spectrum, Transient
    from strider.io import iter_spectra, write_spectra

    spectra = [Spectrum(wavelength, flux, error, mjd) for wavelength, flux, error, mjd in my_spectra]
    write_spectra({"my-transient": Transient(spectra)}, "spectra.parquet")
    results = model.classify_many(iter_spectra("spectra.parquet"), "results.parquet", plots="figures")

A table from elsewhere, or a CSV or ECSV file of one transient, can keep its own column names and units:

- ``columns={"object_id": "SNID", "error": "flux_error"}`` (``--columns object_id=SNID,error=flux_error``) gives the
  table's name for any column it names differently.
- ``wavelength_unit="micron"`` (``--wavelength-unit micron``) reads wavelength in microns; ``nm`` and ``angstrom``
  (the default) work too.
- ``flux_density="f_nu"`` (``--flux-density f_nu``) reads flux per unit frequency, in any units.
- One row per pixel also works: ``wavelength``, ``flux`` and ``error`` are then numbers, not lists. The rows with one
  ``spectrum_id`` are one spectrum, or, without that column, the rows with one ``mjd``.

``strider.io.iter_spectra`` reads one transient at a time, so memory does not grow with the table, and
``classify_many`` takes what it gives. A transient that cannot be read, such as one with a spectrum without a date,
gets the reason as its result, and the others carry on. It needs the rows of each transient together, so sort the
table by ``object_id`` first. ``strider classify`` reads a parquet table this way. ``strider.io.read_spectra`` reads
the whole table, its rows in any order, but stops at the first transient it cannot read.

The clone's ``strider/data`` folder has the bundled example in these layouts too: ``example_by_pixel.parquet``, one
row per pixel, and ``example_own_names.parquet``, with its own column names, wavelength in microns and flux per unit
frequency:

.. code-block:: console

    strider classify strider/data/example_own_names.parquet -o results.parquet \
        --columns object_id=SNID,wavelength=lam,error=flux_error --wavelength-unit micron --flux-density f_nu

The results file's ending sets its format (``.csv``, ``.parquet`` or ``.json``), and
``strider.read_results("results.parquet")`` reads it back as a pandas table. ``plots=`` saves each transient's figure
in a folder.

On the command line, ``-o`` can also be a folder, which then holds everything the run writes:

.. code-block:: console

    strider classify spectra.parquet -o run --plot --probability-maps

    run/results.parquet         one row per transient
    run/run.json                the run's model, settings and versions
    run/probability_maps.h5     each transient's combined score for every class and redshift
    run/<object_id>.png ...     each transient's figure

`Running many transients <running_at_scale.rst>`__ explains long runs, jobs, workers and GPUs.

If you already know something about the transient
--------------------------------------------------

What is already known enters as priors:

- **The class.** ``--class Ia`` (``classes=["Ia"]``) gives the result for a known class: its redshift, peak date and
  other outputs. Several, such as ``--class Ia,91bg,Iax``, rule out the others. The class confidence then compares
  only the classes allowed.
- **A redshift range** rules out redshifts outside it: ``--zmin 0.5 --zmax 1.5`` (``redshift_range=(0.5, 1.5)``).
  The class confidence is then read within the range.
- **The host galaxy's redshift**: ``--host-z 0.87,0.01``, or ``host_redshift=0.87, host_redshift_error=0.01``. The
  error is 0.001 if left out, as for a spectroscopic redshift, so always give the error of a photometric one. STRIDER
  allows a 5% chance that the host redshift is wrong, so strong data can overrule it. ``--host-z-wrong 0.03``
  (``host_redshift_outlier=0.03``) suits a spectroscopic redshift.
- **The peak date**: ``--peak-date 61942,5`` (``peak_mjd=61942, peak_mjd_error=5``), always with its 1σ error in
  observer-frame days: about 3 for a SALT3 t0 of a known SN Ia, 1-3 weeks from photometry of an unknown transient.
  For other classes the peak date is the templates' reference date, not the observed maximum, and a tight peak date
  leans the result toward SN Ia. STRIDER allows a 5% chance that the date is wrong (``peak_mjd_wrong=``), so the
  spectra can overrule a date far off, but not one a little off.

In a table, the columns ``host_redshift``, ``host_redshift_error``, ``peak_mjd`` and ``peak_mjd_error`` give these for
each transient; a ``peak_mjd`` needs its ``peak_mjd_error``. ``--host-z`` and ``--peak-date`` give every transient
the same one, in place of the table's columns.

In Python, there are two more priors, which ``classify_many`` applies to every transient:

- ``redshift_prior=`` takes one value per redshift of ``model.redshift_grid``, such as a photometric redshift's
  likelihood. It multiplies the survey prior's redshift distribution, so it should not include one. Unlike a host
  redshift, it has no allowance for being wrong.
- ``class_prior=`` replaces the survey prior's class mix, such as with one from a photometric classifier or the host
  galaxy; each class keeps its redshift distribution. It needs a value for every class allowed:
  ``classes=["Ia", "IIP"], class_prior={"Ia": 0.6, "IIP": 0.4}``.

Which spectra to use
--------------------

- ``--start`` and ``--end`` (MJD) keep only the spectra taken in that time, such as what was taken by a given date.
  Either can be given without the other. The SN Ia templates end 50 rest-frame days after peak, so for a likely SN Ia,
  ``--end`` can leave out the later spectra.
- ``--max-spectra N`` keeps the first N usable spectra. The time a transient takes grows with its number of spectra,
  so this also bounds it. The later spectra matter most for distant, faint transients, so a limit costs most there.
- ``--best N`` keeps the N spectra with the highest S/N, and ``--best`` with no number keeps the best one. It cannot
  be given with ``--max-spectra`` or ``--accumulate``.
- ``--drop-spectra 3,7`` leaves out spectra 3 and 7, numbered from 1 in the order of the input.

The spectra are left out first, then chosen by date, then by S/N. In Python, ``strider.select(transient, start=...,
end=..., best=..., drop=[3, 7])`` gives the transient with only the chosen spectra, and ``max_spectra=`` goes to
``model.classify``. The result says which spectra were used. A choice that leaves a transient no spectra fails it,
with the reason.

``--only`` and ``--omit`` choose transients by name. An id given to ``--only`` that is not in the input stops the
run before it starts.

Spectrum by spectrum
--------------------

``model.plot_accumulation`` classifies the first spectrum STRIDER can use, then the first two, and so on, and adds
panel (f) to the figure: the class, the redshift and the peak date, spectrum by spectrum.
``model.classify_first`` gives those results without the figure. ``--accumulate`` does it for every transient of a
run. A transient with N spectra then takes about N times as long. The summary and the report then end with a table,
one row for each number of spectra: the last one's date, the three most likely classes with 1% or more, the redshift
and the peak date. For the bundled example, ``strider classify strider/data/example.csv --accumulate`` ends with this
table, shortened here:

.. code-block:: text

      Spectrum by spectrum
      Spectra Last MJD Top classes                 Redshift               Peak date
      1       61929.5  SN Ia 44%, IIn 20%, IIL 14% 0.882 (+0.196, -0.043) MJD 61947
      2       61933.5  SN Ia 99%                   0.858 (+0.005, -0.010) MJD 61942
      3       61937.9  SN Ia >99%                  0.860 (+0.006, -0.005) MJD 61941
      4       61963.1  SN Ia >99%                  0.862 (+0.005, -0.004) MJD 61941
      ...
      11      62029.2  SN Ia >99%                  0.864 (+/- 0.004)      MJD 61942

A table of more than 20 steps shows the first five and the last five.

.. code-block:: python

    model.plot_accumulation(transient, path="arrival.png", true_redshift=0.868, true_peak_mjd=61942.2)

.. code-block:: python

    for count, result in model.classify_first(transient, steps=range(1, 6)).items():
        print(count, result.p_ia, result.redshift, result.peak_mjd)

The command line
----------------

- ``strider classify my_transient.csv``: classify one transient and print its summary. ``--report`` prints the full
  report.
- ``strider classify spectra.parquet -o results.parquet``: classify many and write the results. ``-o`` can also be a
  folder (above).
- ``strider merge job*.parquet -o results.parquet``, or ``strider merge run``: join the results of a run split into
  jobs.
- ``strider info``: describe this install. ``strider info results.parquet``: describe the run behind a results file,
  with the time and memory it took.
- ``strider models``: list the released models. ``--card NAME`` prints a model's card, downloading the model first
  if it is not there yet.
- ``strider check``: check the install and a model.

Give the input first: an option that can be given without its value, such as ``--plot [FOLDER]``,
``--probability-maps [FILE]``, ``--redshift-curves [FILE]`` or ``--best [N]``, would otherwise take the input as its
value.

``strider classify --help`` lists every option. ``--model`` takes a released model's name, the path to a model file,
or ``test``: a small built-in model for checking a setup offline, whose results mean nothing. Without it, STRIDER uses
the default model.

When something goes wrong
-------------------------

Each error message says what was wrong and what to do. A transient that cannot be classified gets the reason as its
result, and the others carry on. ``strider classify`` exits with an error only if no transient could be classified.
A result that could use only one of STRIDER's two parts says so in its notes.

To report a problem, open an issue at https://github.com/Roman-Supernova-PIT/strider/issues. Give what ``strider
info`` prints (for a run, ``strider info results.parquet``), the command and its output and, where possible, a saved
transient that shows the problem:

.. code-block:: console

    strider classify spectra.parquet --only SNID123 --save-transient saved [the run's other options]

This saves a folder with the transient's spectra, settings and result; zip it and attach it to the issue.
