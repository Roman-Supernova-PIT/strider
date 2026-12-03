Reading the results
===================

``print(result)`` gives its summary (``result.summary()`` as text). For the bundled example:

.. code-block:: text

    STRIDER result
      Class          SN Ia           >99%
      Redshift       0.864 (+/- 0.004)
      Peak date      MJD 61942.1 (+1.1, -1.4 days)
      Confidence     High            next best IIb
      Data           11 spectra      over 100 days, S/N 6.4 per 100 A

Each line gives a value, with its range or context beside it:

- **Class**: the most likely class and its probability, then up to two more classes with at least 1%.
- **Redshift**: the most likely redshift and its range.
- **Peak date**: the date of the class template's peak, in MJD, and how far its range reaches either side.
- **Confidence**: the class confidence, high, medium or low: how clearly the data pick the best class over the next
  best, which is named. It is read before how common each class is and without a host redshift. High means the data
  separate the classes clearly, not that the class must be right. It is not assessed with one class allowed, or below
  redshift 0.5, where few classes were trained. If the best match is not the most likely class, it is named too. Any
  warnings follow, one a line. When the class's group is clearer than the class, a **Group** line gives its level.
- **Data**: the spectra used (of how many observed, when some were left out), the days they span, and their S/N per
  100 Å.
- **Given**, when something besides the spectra was given: the classes allowed, the redshift range, the host redshift,
  the peak date, and how the spectra were chosen.
- **Notes**, when something needs attention (below).

The errors in brackets give the central 68% range, from the 16th to the 84th percentile: (+a, −b) reaches a above the
value and b below it, and (± a) the same both ways. The results keep a and b as ``<name>_err_high`` and
``<name>_err_low``, such as ``redshift_err_high`` and ``redshift_err_low``. In rare cases a value lies outside its
range, such as when the probability piles up at the edge of a redshift range. One of the two is then negative, and the
report shows 0.

The probabilities include a prior: how common each class is at each redshift among the transients Roman is expected
to find. It gives core-collapse supernovae no probability below redshift 0.5, a limit of the model, not of Roman's
population (`Models <models.rst>`__).

The full report
---------------

``result.report()``, or ``strider classify --report``, gives the summary, then a Report block with the derived
outputs and each spectrum's phase:

.. code-block:: text

    STRIDER result
      Class          SN Ia           >99%
      Redshift       0.864 (+/- 0.004)
      Peak date      MJD 61942.1 (+1.1, -1.4 days)
      Confidence     High            next best IIb
      Data           11 spectra      over 100 days, S/N 6.4 per 100 A

    Report: SN Ia at z 0.86
      Peak date      MJD 61942.1 (+1.1, -1.4 days)
      Stretch        0.68 (+0.30, -0.29)
      Colour         -0.029 (+/- 0.043)
      Match quality  good

      Spectrum  Observed (MJD)  Phase (rest-frame days from the peak)
      1         61929.49         -6.7
      2         61933.49         -4.6
      3         61937.93         -2.2
      4         61963.14        +11.3
      5         61969.01        +14.5
      6         61974.39        +17.4
      7         61977.67        +19.1
      8         61984.22        +22.6
      9         62019.74        +41.7
      10        62025.01        +44.5
      11        62029.23        +46.8
      Each phase is uncertain by (+0.8, -0.6) days, from the peak date.

The derived outputs come from the joint spectral fit, run again for the top class at its most likely redshift. The
Report line names them (``derived_class`` and ``derived_redshift``). They do not change the class probabilities. The
report gives only the outputs that apply to the class. One that could not be measured, as at low S/N, reads "not
measured" with the reason. A results file holds them all.

**Peak date.** The date of the class template's peak that the light-curve score favours, in MJD, with its range. For
SN Ia it is the B-band maximum. For other classes it is their templates' reference date, not the brightest point in
Roman's bands; in Roman's redder bands a core-collapse supernova can peak weeks later. The fit tries peak dates from
100 rest-frame days before the spectrum with the highest S/N to 30 days after it. The peak date is unreliable
(``peak_unreliable``) when 5% or more of its probability lies on the first or last date tried, or when the transient
is very bright, with an S/N per 100 Å of 150 or more. An unreliable peak date is approximate.

**Phase.** Each spectrum's days from the peak date in the transient's rest frame, (MJD − peak date) / (1 + z)
(``phase``). All phases share the peak date's uncertainty, in rest-frame days, given in one line under the table; it
leaves out the redshift's uncertainty. Each spectrum keeps its number in the input, counting from 1.

**SN Ia stretch and colour.** When the top class is SN Ia, its SALT3 stretch x1 and colour c, with their ranges. They
are fitted to the shapes of the prism spectra and how they change, not to photometry, so they are not the x1 and c of
a light-curve fit. They are not measured below an S/N per 100 Å of 1, and need about 2 to say more than the range
allowed. `Models <models.rst>`__ says how they were checked.

**Host dust (experimental).** The total reddening by the host galaxy's dust, E(B−V), with R_V = 3.1, as its median
and range. When its most probable value is no dust, it is given as an upper limit, "E(B−V) < x" (the 84th
percentile). It counts the dust the class's templates already show, so a transient as red as its class's templates
reads as having their typical dust. A transient is ``dusty`` when the probability that E(B−V) is above 0.1 is 0.9 or
more. It can tell little dust from an A_V of about 1 mag or more, but nothing finer. Most dusty transients are not
flagged, and below an S/N per 100 Å of 3 a ``dusty`` flag is about even odds. Host dust is not measured for SN Ia,
whose colour is c; for SLSN and TDE, whose nearly featureless spectra make dust hard to tell from temperature; for
ILOT, KN and PISN, which have too few templates; or below an S/N per 100 Å of 1.

**Closest known.** For every class but SN Ia, the supernovae behind the three templates of the top class that match
the data best, such as SN 2013by. They are the closest analogues in the library, not an identification. Templates not
made from a named supernova are left out. The results keep the three templates with their weights
(``closest_templates``), which rank them and are not probabilities. For SN Ia, the stretch and colour take their
place.

**Match quality.** How well the best template fits the data, compared with simulated transients of similar S/N and
the same class group, kept apart from training. It is ``poor`` when the spectra or the light curve fit worse than all
but 5% of them (p below 0.05), and ``good`` otherwise. For a poor match, the report names the part that fits worse
and p. A few in 100 ordinary simulated transients read poor, and real ones will more often. Below an S/N per 100 Å of
4, or when the spectra cover too little, it is ``not assessed``. A poor match can mean a transient none of the classes
describes, host light, or errors that do not describe the noise: look at the figure and treat the class with care. A
good match does not confirm the class.

Warnings and notes
------------------

The warnings under the Confidence line say why the class may be less clear than its confidence says:

- **second redshift near z ...** (``second_redshift``): another redshift peak holds 10% of the probability or more. A
  host redshift often settles it.
- **shape and light curve disagree** (``shape_light_curve_disagree``): the shape and light-curve scores favour
  different classes or redshifts. Host light, a calibration problem between spectra or an unusual transient can do
  this.
- **z below the ... training range** (``below_training_range``): the redshift is below the lowest at which the model
  saw the top class in training. A host redshift helps.

The Notes line gives what needs attention, the most serious first:

- **joint fit failed** or **time-series network failed** (``fit_failed``, ``time_series_failed``): the result uses
  the other part alone, and ``fit_failure`` or ``time_series_failure`` says why. The network fails, for example, when
  no spectrum has data from 1.0 to 1.6 µm.
- **not measured after an error: ...** (``derived_failed``): a derived output could not be measured. The class and
  redshift stand.
- **the stated errors do not match the scatter in the spectra** (``errors_mismatch``): the spectra scatter more or
  less than their errors say, so the result may be too confident or not confident enough. Check how the errors were
  made.
- **the spectra cover too little of the prism's range** (``low_coverage``): the result rests on the wavelengths that
  are there.
- **poor match to the best template** (``poor_match``): see Match quality above.
- **peak date unreliable** (``peak_unreliable``): see Peak date above. ``peak_unreliable_reason`` says why.
- **dusty: E(B−V) ...** (``dusty``): the spectra look reddened by host dust, which matters when comparing the
  transient's brightness or colour with others.
- **only ... trained here; P(Ia) is against these alone** (``few_classes_trained``): fewer than half the classes had
  training transients at this redshift. The others get no probability there, though the transient may be one of them.
  P(Ia) weighs SN Ia only against the classes trained there, and the class and group confidence are not assessed.
- **host redshift ... overruled by the spectra** (``host_redshift_overruled``): the host redshift lies outside the
  redshift's 95% range. Check that the host is the right galaxy.

The figure
----------

``result.plot()`` draws the figure. At the top it gives the result as the summary does. Below are:

- **(a)** the spectra in the rest frame, each against the most likely class's best template at its phase, as the
  joint spectral fit predicts it. Up to eight are shown, those it predicts at the highest S/N.
- **(b)** each spectrum's brightness, measured on that template, against the class's light curve and its spread, in
  days from the peak date, with the peak date's range shaded. An open point is a poorly measured brightness. A ring
  marks a spectrum more than 3σ from the light curve.
- **(c)** the probability of each class and redshift, relative to the most likely, with the main redshift ringed.

``model.plot_accumulation``, or ``--plot`` with ``--accumulate``, adds **(d)**: the class probabilities, the redshift
and the peak date after each spectrum (`As the spectra arrive <usage.rst>`__).

.. image:: _static/example.png
   :alt: The figure for the bundled example, a simulated SN Ia at redshift 0.87, with how its result built up as the
         spectra arrived and its true redshift and peak date as dashed lines.

Which numbers to use
--------------------

- Read the notes and warnings first. A note means the result needs care.
- To select SN Ia, cut on ``p_ia``. A higher cut gives a purer but smaller sample; the purity on real data is not yet
  known. Below redshift 0.65 the model has seen no core-collapse supernovae, and below 0.5 ``p_ia`` weighs SN Ia
  against SN Iax and kilonovae only. So for a SN Ia sample, leave out results with ``few_classes_trained`` or
  ``below_training_range`` set, or with a redshift below 0.65.
- For the class, use ``top_class`` with ``top_probability``. A low ``top_probability`` means the class is uncertain.
- ``class_confidence`` and ``warnings`` say how clearly the data pick one class, whatever the class mix.
  ``group_confidence`` says whether the group is clear when the class within it is not.
- For the redshift, use ``redshift`` with ``redshift_err_high`` and ``redshift_err_low``. It combines all classes, and
  ``redshift_peaks`` lists any other peaks. For a transient taken to be a SN Ia, use ``result.redshift_given("Ia")``
  (``redshift_ia`` in a results file): its redshift if it is a SN Ia. ``redshift_given`` takes any class.
- For the peak date, use ``peak_mjd`` and its errors, unless ``peak_unreliable`` is set.

The fields
----------

Each ``*_posterior`` field is a set of probabilities over the model's redshifts. Numbers that do not apply are None.

- ``class_probabilities``: the probability of each class.
- ``p_ia``: the probability of SN Ia (normal SN Ia, without 91bg or Iax), the same as ``probability_Ia``.
- ``top_class`` and ``top_probability``: the most likely class and its probability. ``second_class`` and
  ``second_probability``: the next one, or none.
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
- ``log_evidence``: each class's combined score at each redshift, before how common each class is; -inf where the
  class had no training. Add the log of another prior and normalise to get the probabilities under that prior.
- ``trained_classes``: the classes the model had training transients of at ``redshift``.
- ``best_match``: the class and redshift that match the data best, before how common each class is.
- ``next_best_class``: the best other class by match, at its own best redshift. ``second_class`` is the next by
  probability, so the two can differ.
- ``confidence_gap``: how far the best match leads the next-best class, in log units. It is not a probability.
- ``class_confidence``: ``high`` (a gap of 5 or more), ``medium`` (2 to 5), ``low`` (under 2) or ``not assessed``
  (above). It leaves out a host redshift; to read it at one, also give a redshift range around it.
- ``group``: the best match's group: SN Ia; peculiar SN Ia (91bg, Iax); hydrogen-rich SN II (IIP, IIL, IIn);
  stripped-envelope (IIb, Ib, Ic, Ic-BL); or rare classes (SLSN, TDE, ILOT, KN, PISN).
- ``group_confidence`` and ``group_confidence_gap``: the same for the group.
- ``warnings``: the warnings, as the summary gives them.
- ``flags``: each note as True or False.
- ``warning_codes``: a fixed code for each warning and flag raised, for counting results by kind:
  ``second_redshift``, ``shape_light_curve_disagree``, ``below_training_range``, ``few_classes_trained``,
  ``fit_failed``, ``time_series_failed``, ``derived_failed``, ``peak_unreliable``, ``poor_match``, ``dusty``,
  ``errors_mismatch``, ``low_coverage`` and ``host_redshift_overruled``.
- ``fit_failure`` and ``time_series_failure``: why the joint spectral fit or the time-series network could not be
  used. ``derived_failures``: why each derived output that failed was not measured; parquet and CSV files keep only
  the ``derived_failed`` flag.
- ``spectra_used``: the spectra used, by position in the input counting from 0, in time order.
- ``spectrum_mjd``: the date of each spectrum used.
- ``days_observed``: the days from the first spectrum used to the last.
- ``snr_per_100A``: the combined S/N per 100 Å of the spectra used, over 1.0 to 1.6 µm. It is empty if the spectra
  cover less than 90% of that range.
- ``spectra_dropped``: the spectra left out, each with the reason.
- ``selection``: how the spectra were chosen, if they were: ``start``, ``end``, ``best``, ``drop``, ``spectra_given``
  (the number given) and ``positions`` (the position in the input of each spectrum kept).
- ``given``: what was given besides the spectra: ``classes``, ``redshift_range``, ``host_redshift`` and ``peak_mjd``
  with their errors, and ``max_spectra``.
- ``redshift_range``: the redshift range the result was restricted to, or none.
- ``derived_class`` and ``derived_redshift``: the class and redshift the derived outputs are read at.
- ``peak_mjd``, ``peak_mjd_err_high`` and ``peak_mjd_err_low``: the peak date and its errors.
  ``peak_unreliable_reason``: ``outside the dates tried`` or ``very bright``.
- ``phase``, ``phase_err_high`` and ``phase_err_low``: each spectrum's phase and its errors, in the order of
  ``spectra_used``.
- ``sn_ia_x1`` and ``sn_ia_c``, with ``sn_ia_x1_err_high`` and so on: the SN Ia stretch and colour and their errors.
  ``sn_ia_status``: ``measured``, or ``not measured:`` and why.
- ``ebv``, ``ebv_err_high`` and ``ebv_err_low``: the host's E(B−V) and its errors. ``ebv_upper_limit``: whether it is
  an upper limit. ``p_dusty``: the probability that E(B−V) is above 0.1. ``ebv_status``: ``measured``, or ``not
  measured:`` and why.
- ``closest_templates``: the three closest templates, each with its weight.
- ``match_quality``: ``good``, ``poor``, or ``not assessed:`` and why. ``match_quality_p``: p.
  ``match_quality_part``: the part that fits worse, ``spectra`` or ``light curve``.
- ``accumulation``: how the result built up, with ``--accumulate`` (below).
- ``noise_scale``: the factor the joint spectral fit scales the errors by, as the median over the spectra. It is
  about 1 when the errors describe the noise.
- ``model`` and ``fingerprint``: the model's name and version, such as ``strider-15class-3.0``, and a code that
  identifies it.

The results file
----------------

The file's ending sets its format:

- ``.parquet``: one row per transient, with ``redshift_posterior``. Use it for many transients and long runs.
- ``.csv``: the same rows, without ``redshift_posterior``. Use it for a quick look.
- ``.json``: each transient's full result, with the redshift grid and all the redshift probabilities.

``strider.read_results(path)`` reads any of them back as a pandas table, one row per transient. Besides the fields
above that are single values, its columns are:

- ``object_id``: the transient's name in the input;
- ``probability_<class>`` and ``equal_prior_<class>``: one column for each class;
- ``redshift_ia``, ``redshift_ia_err_high`` and ``redshift_ia_err_low``: the redshift if the transient is a SN Ia;
- ``second_peak_redshift`` and ``second_peak_probability``: the second redshift peak, or empty;
- ``best_match_class`` and ``best_match_redshift``: the best match;
- ``top_class_redshift`` and ``second_class_redshift``: the redshift of each of the two most likely classes;
- one column for each flag;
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
- ``strider_version``: the STRIDER version that wrote the row. ``package_sha256``, ``input_fingerprint``,
  ``settings_fingerprint`` and ``schema_version``: codes for the model file, the input, the settings and the list of
  columns.

The values for each spectrum are lists in the transient's row. For one row per spectrum, use
``table.explode(["spectrum_mjd", "phase", "phase_err_high", "phase_err_low"])``. A CSV file writes the lists as text,
and ``strider.read_results`` turns them back into lists. In a file, ``spectra_dropped`` numbers the spectra from 1, as
the report does. For a parquet file, ``table.attrs`` holds ``redshift_grid`` and ``redshift_cell_widths``.

With ``--accumulate``, each result also keeps how it built up as its spectra arrived: one row for each number of
first spectra used, with ``spectra``, ``last_mjd``, ``top_class``, ``top_probability``, ``p_ia``, ``redshift`` and
``peak_mjd``, and their errors. The last row is the result itself. The summary and report end with these rows as a
table. With ``-o`` they also go to a file of their own, one row per transient and number of spectra:
``accumulation.parquet`` in a folder, or ``results_accumulation.csv`` beside ``results.csv``. ``strider.read_results``
reads it.

Two more files are for analysis:

- **Probability maps** (``--probability-maps``, or ``probability_maps=`` in ``classify_many``; an HDF5 file): each
  transient's ``log_evidence`` and ``redshift_posterior``, with ``object_id``, ``classes``, the redshift grid and the
  model's survey prior, ``log_survey_prior``. They let you apply another class mix or other redshift information
  without running STRIDER again.
- **Redshift curves** (``--redshift-curves``, or ``redshift_curves=``): the redshift probabilities in the format of
  qp, which LSST and DESC redshift tools read.

Both need the optional extras (`Installation <installation.rst>`__). A parquet results file is written as the run
goes and can resume (`Running many transients <running_at_scale.rst>`__). A CSV file keeps the rows written before a
stop, but cannot resume. JSON results and redshift curves are written only at the end, so use parquet for long runs.
