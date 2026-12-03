Running STRIDER
===============

Classify one transient with ``model.classify``, or many with ``model.classify_many``. On the command line, use
``strider classify``. The `tutorial <tutorial.ipynb>`__ shows each step, and `Reading the results <results.rst>`__
explains what comes back.

Inputs
------

STRIDER reads a transient's prism spectra, each taken on one date. For each pixel of each spectrum, it needs:

- ``mjd``: the date of the spectrum, as an MJD in days;
- ``wavelength``: the observer-frame wavelength, in Å;
- ``flux``: the flux per unit wavelength (f_λ), in any units, the same for every spectrum of a transient;
- ``error``: the 1σ error of the flux, in the same units;
- ``mask`` (optional): True for pixels to ignore.

Spectra can come in any order. With one spectrum, any MJD will do. STRIDER ignores pixels whose flux or error is not
finite, or whose error is not positive.

STRIDER uses the prism's range, 7,600 to 17,800 Å, and ignores pixels outside it. It rebins each spectrum onto 70
wavelength bins. A spectrum with data in fewer than 20 bins is left out, and the result says why.

What the spectra need
---------------------

Give each transient's spectra in one flux unit, with their 1σ errors. Any unit per unit wavelength works, or per unit
frequency with ``--flux-density f_nu`` (below).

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
    from strider.io import read_spectra, write_spectra

    spectra = [Spectrum(wavelength, flux, error, mjd) for wavelength, flux, error, mjd in my_spectra]
    write_spectra({"my-transient": Transient(spectra)}, "spectra.parquet")
    results = model.classify_many(read_spectra("spectra.parquet"), "results.parquet", plots="figures")

A table from elsewhere, or a CSV or ECSV file of one transient, can keep its own column names and units:

- ``columns={"object_id": "SNID", "error": "flux_error"}`` (``--columns object_id=SNID,error=flux_error``) gives the
  table's name for any column it names differently.
- ``wavelength_unit="micron"`` (``--wavelength-unit micron``) reads wavelength in microns; ``nm`` and ``angstrom``
  (the default) work too.
- ``flux_density="f_nu"`` (``--flux-density f_nu``) reads flux per unit frequency, in any units.
- One row per pixel also works: ``wavelength``, ``flux`` and ``error`` are then numbers, not lists. The rows with one
  ``spectrum_id`` are one spectrum, or, without that column, the rows with one ``mjd``.

``strider.io.read_spectra`` reads the whole table, its rows in any order. For a large table,
``strider.io.iter_spectra`` reads one transient at a time, so memory does not grow with the table, and
``classify_many`` takes what it gives. It needs the rows of each transient together, so sort the table by
``object_id`` first. ``strider classify`` reads a parquet table this way. A transient that cannot be read, such as one
with a spectrum without a date, gets the reason as its result, and the others carry on.

The clone's ``strider/data`` folder has the bundled example in these layouts too: ``example_by_pixel.parquet``, one
row per pixel, and ``example_own_names.parquet``, with its own column names, wavelength in microns and flux per unit
frequency:

.. code-block:: console

    strider classify strider/data/example_own_names.parquet -o results.parquet \
        --columns object_id=SNID,wavelength=lam,error=flux_error --wavelength-unit micron --flux-density f_nu

The results file's ending sets its format: ``.parquet``, ``.csv`` or ``.json`` (`Reading the results
<results.rst>`__). ``strider.read_results("results.parquet")`` reads any of them back as a pandas table, one row per
transient. ``plots=`` saves each transient's figure in a folder.

On the command line, ``-o`` can also be a folder, which then holds everything the run writes:

.. code-block:: console

    strider classify spectra.parquet -o run --plot --probability-maps

    run/results.parquet         one row per transient
    run/run.json                the run's model, settings and versions
    run/probability_maps.h5     each transient's combined score for every class and redshift
    run/sn_ia.png ...           each transient's figure

`Running many transients <running_at_scale.rst>`__ explains long runs, jobs, workers and GPUs.

If you already know something about the transient
--------------------------------------------------

What is already known enters as priors:

- **The class.** ``--class Ia`` (``classes=["Ia"]``) gives the result for a known class: its redshift, peak date and
  other outputs. Several, such as ``--class Ia,91bg,Iax``, rule out the others. The class confidence then compares
  only the classes allowed.
- **A redshift range** rules out redshifts outside it: ``--zmin 0.5 --zmax 1.5`` (``redshift_range=(0.5, 1.5)``).
  The class confidence is then read within the range.
- **The host galaxy's redshift**: ``--host-z 0.82,0.01``, or ``host_redshift=0.82, host_redshift_error=0.01``. The
  error is 0.001 if left out, as for a spectroscopic redshift, so always give the error of a photometric one. STRIDER
  allows a 5% chance that the host redshift is wrong, so strong data can overrule it. ``--host-z-wrong 0.03``
  (``host_redshift_outlier=0.03``) suits a spectroscopic redshift.
- **The peak date**: ``--peak-date 61942,5`` (``peak_mjd=61942, peak_mjd_error=5``), with its error in observer-frame
  days, 3 if left out. Give a tight one only when the class is known, such as a SALT3 fit's t0 for a SN Ia. Otherwise
  give an error of 2 to 3 weeks. For other classes the peak date is the templates' reference date, not the observed
  maximum, and a tight prior leans the result toward SN Ia. STRIDER allows a 5% chance that the date is wrong
  (``peak_mjd_wrong=``), so the spectra can overrule a date far off, but not one a little off.

In a table, the columns ``host_redshift``, ``host_redshift_error``, ``peak_mjd`` and ``peak_mjd_error`` give these for
each transient. ``--host-z`` and ``--peak-date`` give every transient the same one.

In Python, there are two more priors, which ``classify_many`` applies to every transient:

- ``redshift_prior=`` takes one value per redshift of ``model.redshift_grid``, such as a photometric redshift's
  likelihood. It multiplies the survey's redshift distribution, so it should not include one.
- ``class_prior=`` sets how common each class is, such as from a photometric classifier or the host galaxy. It keeps
  each class's redshift distribution, and needs a value for every class allowed:
  ``classes=["Ia", "IIP"], class_prior={"Ia": 0.6, "IIP": 0.4}``.

Which spectra to use
--------------------

- ``--start`` and ``--end`` (MJD) keep only the spectra taken in that time, such as what was taken by a given date.
  Either can be given alone. The SN Ia templates end 50 rest-frame days after peak, so for a likely SN Ia, ``--end``
  can leave out spectra long after peak.
- ``--max-spectra N`` keeps the first N usable spectra. The time a transient takes grows with its number of spectra,
  so this also bounds it. The later spectra matter most for distant, faint transients, so a limit costs most there.
- ``--best N`` keeps the N spectra with the highest S/N, and ``--best`` alone the best one. It cannot be given with
  ``--max-spectra`` or ``--accumulate``.
- ``--drop-spectra 3,7`` leaves out spectra 3 and 7, numbered from 1 as in the report.

The spectra are left out first, then chosen by date, then by S/N. In Python, ``strider.select(transient, start=...,
end=..., best=..., drop=[3, 7])`` gives the transient with only the chosen spectra, and ``max_spectra=`` goes to
``model.classify``. The result says which spectra were used. A choice that leaves a transient no spectra fails it,
with the reason.

``--only`` and ``--omit`` choose transients by name.

As the spectra arrive
---------------------

``model.plot_accumulation`` classifies the first spectrum STRIDER can use, then the first two, and so on. It draws the
figure with a fourth panel: how the class, the redshift and the peak date built up as the spectra arrived.
``model.classify_first`` gives those results without the figure. ``--accumulate`` does it for every transient of a
run. A transient with N spectra then takes about N times as long.

.. code-block:: python

    model.plot_accumulation(transient, path="arrival.png", true_redshift=0.868, true_peak_mjd=61942.2)

.. code-block:: python

    for count, result in model.classify_first(transient, steps=range(1, 6)).items():
        print(count, result.p_ia, result.redshift, result.peak_mjd)

The command line
----------------

- ``strider classify my_transient.csv``: classify one transient and print its summary. ``--report`` prints the full
  report.
- ``strider classify spectra.parquet -o results.parquet``: classify many and write the results. ``-o`` can also end
  in ``.csv`` or ``.json``, or be a folder (above).
- ``strider merge job*.parquet -o results.parquet``, or ``strider merge run``: join the results of a run split into
  jobs (`Running many transients <running_at_scale.rst>`__).
- ``strider info``: describe this install. ``strider info results.parquet``: describe the run behind a results file,
  with the time and memory it took.
- ``strider rerun FOLDER``: classify saved transients again and compare (below).
- ``strider models``: list the released models. ``--card NAME`` prints a model's card.
- ``strider check``: check the install and a model.

``strider classify --help`` lists every option. ``--model`` takes a released model's name, ``test`` for the bundled
test model, or the path to a model file. Without it, STRIDER uses the default model.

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

A saved transient is a folder with the spectra, the settings and the result. ``strider rerun saved`` classifies it
again and says whether the result is the same, and if not, what changed. Zip the folder and attach it to the issue.
