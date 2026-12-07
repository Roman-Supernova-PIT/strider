Result fields and files
=======================

This page lists what a result holds and the files STRIDER writes. `Reading a result <reading.rst>`__ says what the
main outputs mean and how to read them together.

The full report
---------------

``result.report()``, or ``strider classify --report``, gives the summary that `Reading a result <reading.rst>`__
explains, then a Report block: the fit, the phases, the class each score prefers, similar supernovae and the class
probabilities as bars. For the bundled example:

.. code-block:: text

    Report: SN Ia at z 0.86
      Fit            Good            fits as well as simulated SN Ia of similar S/N
      Phases         -6.6 to +46.9   rest-frame days from the peak, each +0.7, -0.6
      Scores         Network         Shape           Light curve
                     SN Ia           SN Ia           SN Ia

      Class probabilities
      SN Ia   ##############################  >99%
      Ib                                       <1%
      IIb                                      <1%
      others <1%

The peak date, phases, similar supernovae and fit come from the joint spectral fit, run again for the top class at its
most likely redshift, and do not change the class probabilities. The Report line names the class and redshift. The
report gives only the outputs that apply to the class. One that could not be read, as at low S/N, reads "not measured"
or "not assessed" with the reason. A results file holds them all.

**Peak date** (on the summary's Peak date line). The date of the class template's peak that the light-curve score
favours, in MJD, with its range. For SN Ia it is the B-band maximum. For other classes it is their templates'
reference date, not the brightest point in Roman's bands; in Roman's redder bands a core-collapse supernova can peak
weeks later. The fit tries peak dates from 100 rest-frame days before the spectrum with the highest S/N to 30 days
after it. The peak date is unreliable (``peak_unreliable``) when 5% or more of its probability lies on the first or
last date tried, or when the transient is very bright, with an `S/N per 100 Å <usage.rst#inputs>`__ of 150 or more.
An unreliable peak date is approximate, and a note says why.

**Phases.** Each spectrum's days from the peak date in the transient's rest frame, (MJD − peak date) / (1 + z)
(``phase``). The report gives the first and the last, and the uncertainty each has: the peak date's, in rest-frame
days, without the redshift's. The results keep every spectrum's phase.

**Similar supernovae** (the report's Similar to line). For every class but SN Ia, the supernovae behind the three
templates of the top class that match the data best, such as SN 2013by. They are the closest analogues in the
library, not an identification. Templates not made from a named supernova are left out. The results keep the three
templates with their weights (``closest_templates``), which rank them and are not probabilities. The SN Ia templates
are SALT3 models, not supernovae, so none are named.

**Fit** (``match_quality``). How well the best template fits the data, compared with simulated transients of
similar S/N and the same group of classes, kept apart from training, or with all of them when the group has too few
at that S/N (``match_quality_group``). It is ``poor`` when the spectra or the light curve fit worse than all but 5%
of them (p below 0.05), and ``good`` otherwise. For a poor fit, the report gives p and the part that fits worse. At
most 5 in 100 ordinary simulated transients read poor, and real ones will more often. Below an S/N per 100 Å of 4, or
when the spectra cover too little, it is ``not assessed``. A poor fit can mean a transient none of the classes
describes, host light, or errors that do not describe the noise: look at the figure and treat the class with care. A
good fit does not confirm the class.

**Scores.** The class each of STRIDER's three scores prefers (``network_class``, ``shape_class``,
``light_curve_class``). A score whose part was not used reads "not used", and one that scored none of the classes and
redshifts allowed reads "no score". `Reading a result <reading.rst>`__ says how to read them.

**Class probabilities.** Each class with 1% or more, and at least three, as bars, then the others under 1%.

The figure
----------

``result.plot()`` draws the figure. At the top it gives the result in six tiles, each with at most two lines of
detail:

- **Class**: the most likely class, and the next with its probability, or "Others <1%".
- **Group**: the most likely group, and the next with its probability, or "Others <1%".
- **Redshift** and **Peak date**, with their ranges.
- **Confidence**: the class confidence. Under it are the closest match, when it is not the most likely class, and the
  runner-up, unless the runner-up is the most likely class.
- **Data**: the spectra used, with the days they span and their S/N per 100 Å on two lines.

Any warnings and notes follow. Below are:

- **(a)** the spectra in the rest frame, each against the most likely class's best template at its phase, as the
  joint spectral fit predicts it. Up to twelve are shown, those it predicts at the highest S/N. With four
  spectra or more the panel is twice as tall.
- **(b)** the closest match and the runner-up, each at the redshift where it matches best, on the spectrum where
  they differ most, in the observed frame.
- **(c)** each spectrum's brightness, measured on the most likely class's template, against the class's light curve
  and its spread, in days from the peak date, with the peak date's range shaded. An open point is a poorly measured
  brightness.
- **(d)** the probability of each class and redshift, relative to the most likely, with the main redshift ringed.
- **(e)** the three most likely classes, and the redshift probability of all classes and of the most likely class,
  its central 68% shaded.

``model.plot_accumulation``, or ``--plot`` with ``--accumulate``, adds **(f)**, spectrum by spectrum: the class
probabilities, the redshift and the peak date after each spectrum, for a transient with more than one spectrum. A key
under the panels says what the probabilities allow for and what the confidence measures.

.. image:: _static/example.png
   :alt: The figure for the bundled example, a simulated SN Ia at redshift 0.868: the result, its spectra, the closest
         match and runner-up, the light curve, the probabilities, and the result spectrum by spectrum,
         with its true redshift and peak date as dashed lines.

The fields
----------

Each ``*_posterior`` field is a set of probabilities over the model's redshifts. Numbers that do not apply are None.
`Reading a result <reading.rst>`__ says what the main ones mean.

- ``class_probabilities``: the probability of each class.
- ``p_ia``: the probability of SN Ia (normal SN Ia, without 91bg or Iax). It equals the results files'
  ``probability_Ia`` column, which is a column only, not a field of a result.
- ``top_class`` and ``top_probability``: the most likely class and its probability. ``second_class`` and
  ``second_probability``: the next one, or none.
- ``group_probabilities``: the probability of each group of classes, the sum of its classes'. The groups are SN Ia
  (Ia); Peculiar Ia (91bg, Iax); SN II (IIP, IIL, IIn); Stripped-envelope (IIb, Ib, Ic, Ic-BL); and Rare (SLSN, TDE,
  ILOT, KN, PISN).
- ``group`` and ``group_probability``: the most likely group and its probability.
- ``equal_prior_probabilities``: the class probabilities if every class were equally common.
- ``redshift``: the most likely redshift: the peak where the most probability lies within 0.1 of it.
- ``redshift_probability``: the probability that the true redshift is within 0.1 of ``redshift``.
- ``redshift_peaks``: the main redshift peak, then any clearly separate peak holding at least 10% within 0.1 of it,
  each as (redshift, probability).
- ``redshift_err_high`` and ``redshift_err_low``: the redshift's errors. With two peaks the range can span both.
- ``redshift_posterior``: the probability that the redshift is in each cell. It sums to 1.
- ``redshift_grid`` and ``redshift_cell_widths``: each cell's centre and width. Divide ``redshift_posterior`` by the
  widths to get a density.
- ``class_redshift_posterior``: one row per class, the redshift probabilities if the transient is of that class, each
  summing to 1. A row is NaN for a class with no probability at the redshifts allowed.
- ``class_redshifts``: each class's most likely redshift.
- ``log_evidence``: each class's combined score at each redshift, before any prior (the survey prior, a
  host redshift or anything given); -inf where the
  class had no training. Add the log of another prior and normalise to get the probabilities under that prior.
- ``trained_classes``: the classes the model had training transients of at ``redshift``.
- ``closest_match``: the closest match, as its class and redshift.
- ``runner_up_class``: the runner-up, at its own best redshift. ``second_class`` is the next by probability, so the
  two can differ.
- ``class_confidence`` and ``confidence_gap``: the class confidence, ``high``, ``medium``, ``low`` or ``not
  assessed``, and its score gap.
- ``closest_match_group``, ``group_confidence`` and ``group_confidence_gap``: the closest match's group, which may
  not be ``group``, and its group confidence and score gap. The summary does not give them.
- ``network_class``, ``shape_class`` and ``light_curve_class``: the class each score prefers (Scores, above), or
  none where its part was not used.
- ``warnings``: the warnings, as the summary gives them; `Reading a result <reading.rst>`__ says what each means.
- ``flags``: each note as True or False.
- ``warning_codes``: a fixed code for each warning and flag raised, for counting results by kind:
  ``second_redshift``, ``shape_light_curve_disagree``, ``below_training_range``, ``below_working_snr``,
  ``no_working_snr``, ``few_classes_trained``, ``fit_failed``, ``time_series_failed``, ``derived_failed``,
  ``peak_unreliable``, ``poor_match``, ``errors_mismatch``, ``low_coverage`` and
  ``host_redshift_overruled``.
- ``fit_failure`` and ``time_series_failure``: why the joint spectral fit or the time-series network could not be
  used. ``derived_failures``: why the peak date, closest templates, match quality or error scale could not be
  measured, by name; parquet and CSV files keep only the ``derived_failed`` flag.
- ``spectra_used``: the spectra used, by position in the input counting from 0, in time order.
- ``spectrum_mjd``: the date of each spectrum used.
- ``days_observed``: the days from the first spectrum used to the last.
- ``snr_per_100A``: the `S/N per 100 Å <usage.rst#inputs>`__ of the spectra used. It is NaN (empty in a file) if the
  spectra cover less than 90% of 1.0 to 1.6 µm.
- ``spectra_dropped``: the spectra left out, each with the reason.
- ``selection``: how the spectra were chosen, if they were: ``start``, ``end``, ``best``, ``drop``, ``spectra_given``
  (the number given) and ``positions`` (the position in the input of each spectrum kept).
- ``given``: what was given besides the spectra: ``classes``, ``redshift_range``, ``host_redshift`` and ``peak_mjd``
  with their errors, and ``max_spectra``.
- ``redshift_range``: the redshift range the result was restricted to, or none.
- ``derived_class`` and ``derived_redshift``: the class and redshift the peak date, phases, closest templates and
  match quality are given for: the top class, at the grid redshift nearest its own.
- ``peak_mjd``, ``peak_mjd_err_high`` and ``peak_mjd_err_low``: the peak date and its errors.
  ``peak_unreliable_reason``: ``outside the dates tried`` or ``very bright``.
- ``phase``, ``phase_err_high`` and ``phase_err_low``: each spectrum's phase and its errors, in the order of
  ``spectra_used``.
- ``closest_templates``: the three closest templates, each with its weight, which the report gives as similar
  supernovae.
- ``match_quality``: ``good``, ``poor``, or ``not assessed:`` and why. ``match_quality_p``: p.
  ``match_quality_part``: the part that fits worse, ``spectra`` or ``light curve``. ``match_quality_group``: the
  group of classes the fit was compared with, or ``all``.
- ``accumulation``: how the result built up, with ``--accumulate`` (below).
- ``error_scale``: the factor the joint spectral fit scales the errors by, as the median over the spectra. It is
  about 1 when the errors describe the noise.
- ``model`` and ``fingerprint``: the model's name and version, such as ``strider-15class-0.5``, and a code that
  identifies it.

The results file
----------------

The file's ending sets its format:

- ``.parquet``: one row per transient, with ``redshift_posterior``. Use it for many transients and long runs.
- ``.csv``: the same rows, without ``redshift_posterior``. Use it for a quick look.
- ``.json``: each transient's full result, with the redshift grid and all the redshift probabilities.

``strider.read_results(path)`` reads any of them back as a pandas table, one row per transient. From a JSON file the
table holds each result's fields as they are, with the probabilities by class and the like as nested dictionaries;
read a parquet or CSV file for the flat columns below. Besides the fields above that are single values, a parquet or
CSV file's columns are:

- ``object_id``: the transient's name in the input, as text. Cast it, such as with ``table.object_id.astype(int)``,
  before joining it with numeric ids;
- ``probability_<class>`` and ``equal_prior_<class>``: one column for each class;
- ``group_probability_<group>``: one column for each group, spaces and hyphens in its name as underscores, such as
  ``group_probability_SN_II``;
- ``redshift_ia``, ``redshift_ia_err_high`` and ``redshift_ia_err_low``: the redshift if the transient is a SN Ia;
- ``second_peak_redshift`` and ``second_peak_probability``: the second redshift peak, or empty;
- ``closest_match_class`` and ``closest_match_redshift``: the closest match;
- ``top_class_redshift`` and ``second_class_redshift``: the redshift of each of the two most likely classes;
- one column for each warning code, named by the code, such as ``below_working_snr``: True when the result has
  that warning or note;
- ``closest_templates`` and ``closest_template_weights``: the templates' names and their weights;
- ``spectrum_mjd``, ``phase``, ``phase_err_high`` and ``phase_err_low``: one entry per spectrum used;
- ``selection_start``, ``selection_end``, ``selection_best``, ``selection_drop`` and ``spectra_given``: how the
  spectra were chosen, or empty;
- ``given_classes``, ``given_redshift_min``, ``given_redshift_max``, ``given_host_redshift``,
  ``given_host_redshift_error``, ``given_peak_mjd`` and ``given_peak_mjd_error``: what was given besides the spectra,
  each empty where not given;
- ``accumulation_spectra``, ``accumulation_top_class`` and so on: the build-up, with ``--accumulate``, or empty;
- ``failure``: why the transient could not be classified, or empty;
- ``status``: ``ok``; ``fit_only`` if the time-series network could not be used, or ``time_series_only`` if the joint
  spectral fit could not; or ``failed``;
- ``n_spectra_used`` and ``last_mjd_used``: how many spectra were used, and the date of the last;
- ``seconds`` and ``cpu_seconds``: how long the transient took, and its CPU time;
- ``peak_memory_mb``: the most memory its process had used by then, in MB. ``gpu_peak_memory_mb``: the GPU memory
  used, in MB, or empty on a CPU;
- ``strider_version``, ``package_sha256``, ``input_fingerprint``, ``settings_fingerprint`` and ``schema_version``: the
  STRIDER version, and codes for the model package, input, settings and columns that ``--resume`` and ``strider
  merge`` check.

The values for each spectrum are lists in the transient's row. For one row per spectrum, use
``table.explode(["spectrum_mjd", "phase", "phase_err_high", "phase_err_low"])``. A CSV file writes the lists as text,
and ``strider.read_results`` turns them back into lists. In a file, ``spectra_dropped`` numbers the spectra from 1, in
the order of the input, as ``--drop-spectra`` does. For a parquet file, ``table.attrs`` holds ``redshift_grid`` and
``redshift_cell_widths``.

With ``--accumulate``, each result also keeps how it built up, spectrum by spectrum: one row for each number of
first spectra used, with ``spectra``, ``last_mjd``, ``top_class``, ``top_probability``, ``p_ia``, ``redshift`` and
``peak_mjd``, and their errors. The last row is the result itself. The summary and report end with these rows as a
table, spectrum by spectrum (`Spectrum by spectrum <usage.rst#spectrum-by-spectrum>`__). With ``-o`` they also go to
a file of their own, one row per transient and number of spectra:
``accumulation.parquet`` in a folder, or ``results_accumulation.csv`` beside ``results.csv``. ``strider.read_results``
reads it.

Two more files are for analysis:

- **Probability maps** (``--probability-maps``, or ``probability_maps=`` in ``classify_many``; an HDF5 file): each
  transient's ``log_evidence`` and ``redshift_posterior``, with ``object_id``, ``classes``, the redshift grid and the
  model's survey prior, ``log_survey_prior``. They let you apply another class mix or other redshift information
  without running STRIDER again.
- **Redshift curves** (``--redshift-curves``, or ``redshift_curves=``): the redshift probabilities in the format of
  qp, which LSST and DESC redshift tools read.

Both need the optional extras: ``pip install ".[io]"`` in the clone. A parquet results file is written as the run
goes and can resume (``--resume``). A CSV file keeps the rows written before a
stop, but cannot resume. JSON results and redshift curves are written only at the end, so use parquet for long runs.
