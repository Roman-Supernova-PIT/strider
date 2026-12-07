Reading a result
================

This page says what STRIDER's outputs mean and how to read them together. `Result fields and files <results.rst>`__
lists every field and column.

The summary
-----------

``print(result)`` gives the summary (``result.summary()`` as text). For the bundled example:

.. code-block:: text

    STRIDER result
      Class          SN Ia           >99%
      Group          SN Ia           >99%
      Redshift       0.864 (+/- 0.004)
      Peak date      MJD 61941.8 (+1.1, -1.4 days)
      Confidence     High            SN Ia ahead of the runner-up, Ib (spectra only)
      Data           11 spectra      over 100 days observed, S/N 6.4 per 100 A

Each line gives a value, with its range or context beside it:

- **Class**: the most likely class and its probability, then up to two more classes with at least 1%.
- **Group**: the most likely group of classes and its probability.
- **Redshift**: the most likely redshift and its range, then any second peak that holds 10% of the probability or
  more, with that share.
- **Peak date**: the date of the class template's peak, in MJD, and how far its range reaches either side.
- **Confidence**: the class confidence, then the closest match and the runner-up it is ahead of, from the spectra
  only. When the most likely class is not the closest match, the next line names the most likely class overall. The
  probabilities also weigh every redshift, how common each class is and any host redshift, so they can favour another
  class than the spectra's closest match. It is not assessed with one class allowed, or at low redshift (`Models
  <models.rst>`__). Any warnings follow, one per line.
- **Data**: the spectra used (of how many observed, when some were left out), the days they span as observed, and
  their `S/N per 100 Å <usage.rst#inputs>`__, or "S/N not measured" when they cover less than 90% of 1.0 to 1.6 µm.
- **Given**, when something besides the spectra was given: the classes allowed, the redshift range, the host redshift,
  the peak date, and how the spectra were chosen.
- **Notes**, when something needs attention (below).

The errors in brackets give the central 68% range, from the 16th to the 84th percentile: (+a, −b) reaches a above the
value and b below it, and (± a) the same both ways. Where the output is not a terminal, such as a file, ± is written
+/- and Å as A. The results keep a and b as ``<name>_err_high`` and ``<name>_err_low``. In rare cases a value lies
outside its range, such as when the probability piles up at the edge of a redshift range. One of the two is then
negative, and the summary shows 0.

What each output means
----------------------

- **Class probability** (``class_probabilities``, ``top_class``): how likely each class is, given the data and the
  survey prior: how common each class is at each redshift in a simulated Roman survey. Use it to select samples, such
  as SN Ia with ``p_ia`` of 0.9 or more.
- **Equal-prior probability** (``equal_prior_probabilities``): the same data with every class equally common, each
  class keeping its redshift range. Use it for samples that do not follow the survey's class mix, such as nearby
  transients, follow-up targets or tests on real data.
- **Group probability** (``group_probabilities``, ``group``): the sum of the class probabilities over a group: SN Ia;
  Peculiar Ia (91bg, Iax); SN II (IIP, IIL, IIn); Stripped-envelope (IIb, Ib, Ic, Ic-BL); or Rare (SLSN, TDE, ILOT,
  KN, PISN). The group stays clear when close relatives compete, such as IIP and IIL, or SN Ia and 91bg.
- **Redshift** (``redshift``): the most likely redshift, with the central 68% of its probability from
  ``redshift_err_low`` below it to ``redshift_err_high`` above it.
- **Peak date** (``peak_mjd``): the MJD of the class template's peak, for SN Ia the B-band maximum, with its 68%
  range.
- **Closest match and runner-up** (``closest_match``, ``runner_up_class``): the two classes the spectra fit best,
  without the survey prior.
- **Class confidence** (``class_confidence``): how clearly the spectra, without the survey prior, separate the
  closest match from the runner-up. It is high when their score gap (``confidence_gap``) is 5 or more, medium from 2
  to 5 and low below 2. The gap is a difference of scores, not odds or a Bayes factor. High means the data separate
  the classes clearly, not that the class must be right; low means two classes fit about equally well, not that
  nothing fits. It leaves out a host redshift; to read it at one, also give a redshift range around it.
- **Group confidence** (``group_confidence``): the same gap, against the best class of another group. It is about the
  closest match's group (``closest_match_group``), which may not be the most likely group. The results give it; the
  summary does not.
- **Scores** (``network_class``, ``shape_class``, ``light_curve_class``): the class each of the three scores prefers,
  from the time-series network, the shape of the spectra and the light curve. The report gives them.
- **Working S/N** (``model.working_snr``): for each class, the lowest S/N per 100 Å from which the model classified
  that class reliably on simulated transients: an F1 score (which weighs purity and completeness together) of at least
  0.8, with at most 5% of redshifts off by more than 0.1. A class has none where no S/N met this, or where there were
  too few simulated transients of it.

Warnings and notes
------------------

The warnings under the Confidence line say why the class may be less clear than its confidence says:

- **second peak** on the Redshift line (``second_redshift``): another redshift peak holds 10% of the probability or
  more. A host redshift often settles it. The results give it as the warning "second redshift near z ...".
- **shape and light-curve scores disagree** (``shape_light_curve_disagree``): the shape and light-curve scores favour
  different classes or redshifts. Host light, a calibration problem between spectra or an unusual transient can do
  this.
- **z below the ... training range** (``below_training_range``): the redshift is below the lowest at which the model
  saw the top class in training. A host redshift helps.
- **... classified reliably only from S/N ... per 100 Å in simulations** (``below_working_snr``): the S/N is below the
  top class's working S/N. Treat the class with care, or wait for more spectra.
- **...: no S/N at which it was shown to be classified reliably in simulations** (``no_working_snr``): the top class
  has no working S/N. Use the group, or treat the class with care.

Neither working S/N warning is raised when only one class is allowed.

The Notes line gives what needs attention, the most serious first:

- **joint fit failed** or **time-series network failed** (``fit_failed``, ``time_series_failed``): the result uses
  only the other part, and ``fit_failure`` or ``time_series_failure`` says why. The network fails, for example, when
  no spectrum has data from 1.0 to 1.6 µm.
- **not measured after an error: ...** (``derived_failed``): the peak date, closest templates, match quality or
  error scale could not be measured. The class and redshift stand.
- **the stated errors do not match the scatter in the spectra** (``errors_mismatch``): the spectra scatter more or
  less than their errors say, so the result may be too confident or not confident enough. Check how the errors were
  made.
- **the spectra cover too little of the prism's range** (``low_coverage``): the result rests on the wavelengths that
  are there.
- **poor fit to the best template** (``poor_match``): the report's Fit is Poor; see Fit in `Result fields and
  files <results.rst>`__.
- **peak date unreliable** (``peak_unreliable``): see Peak date in `Result fields and files <results.rst>`__.
  ``peak_unreliable_reason`` says why.
- **only ... trained here; P(Ia) compares these only** (``few_classes_trained``): fewer than half the classes had
  training transients at this redshift. The others get no probability there, though the transient may be one of them.
  P(Ia) weighs SN Ia only against the classes trained there, and the class and group confidence are not assessed.
- **host redshift ... overruled by the spectra** (``host_redshift_overruled``): the host redshift lies outside the
  redshift's 95% range. Check that the host is the right galaxy.

Which numbers to use
--------------------

- Read the notes and warnings first. A note means the result needs care.
- To select SN Ia, cut on ``p_ia``. A higher cut gives a purer but smaller sample; the purity on real data is not yet
  known. At low redshift a core-collapse supernova can be called SN Ia (`Models <models.rst>`__).
- For the class, use ``top_class`` with ``top_probability``. A low ``top_probability`` means the class is uncertain.
- ``class_confidence`` and ``warnings`` say how clearly the data pick one class, whatever the survey prior.
- For the group, use ``group`` with ``group_probability``. ``group_confidence`` says whether the closest match's
  group, ``closest_match_group``, is clear when the class within it is not; that group may not be ``group``.
- For the redshift, use ``redshift`` with ``redshift_err_high`` and ``redshift_err_low``. It combines all classes, and
  ``redshift_peaks`` lists any other peaks. For a transient taken to be a SN Ia, use ``result.redshift_given("Ia")``
  (``redshift_ia`` in a results file): its redshift if it is a SN Ia. ``redshift_given`` takes any class.
- For the peak date, use ``peak_mjd`` and its errors, unless ``peak_unreliable`` is set.

Reading them together
---------------------

- **High probability and high confidence**: the data decide.
- **High probability, medium or low confidence, and the top class is the closest match**: the data lean that way and
  the survey prior completes the call. Check the equal-prior probability and the group.
- **The closest match is not the top class**: the spectra's best fit and the probabilities, which also weigh every
  redshift, how common each class is and any host redshift, point to different classes. In the tutorial,
  ``a_masked_block`` is called IIP, but its closest match is Iax: its spectra cover too little of the prism's range
  to settle it. Use the group, or treat the class with care.
- **Low probability**: the class is unsure. Use the group, or more spectra.

When the three scores prefer different classes, treat the class with care. Read together, they can mean:

- **All three prefer the class, and the confidence is high**: the spectra and how they change over time point the same
  way.
- **The network prefers another class than the shape and light-curve scores**: this happens most between close
  classes such as IIP and IIL, where the spectra's changes over time and their detail weigh differently. Use the
  group, or treat the class with care.
- **The shape and light-curve scores prefer different classes**: the spectra can look like one class while their
  brightness changes like another. This can mean an error in the flux scale from one spectrum to the next, too few
  dates to follow the light curve, or a transient unlike the templates. Check the fit and the figure's light curve.
- **A part shows "not used"**: the result rests on the other part only. Its status says which (``fit_only``,
  ``time_series_only``). A part that shows "no score" ran, but scored none of the classes and redshifts allowed.

Two examples:

1. A transient is called SN Ia at 98%, with medium confidence and 91bg as the runner-up. 91bg is the closest relative
   of SN Ia and much rarer, so the data favour SN Ia and the survey prior makes it clear.
2. A transient is called IIP at 52% and IIL at 47%, with low confidence and IIL as the closest match; its group, SN
   II, has 99%. Trust "SN II": the split between IIP and IIL is a coin flip.
