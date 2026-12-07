Changes
=======

0.5.0
-----

STRIDER classifies supernovae and other transients, and measures their redshifts, from Roman prism spectral time
series, with the model ``strider-15class``.

- It reads a transient's spectra with a time-series network and a joint spectral fit, which give three scores: the
  network score, the shape score and the light-curve score. It combines them with fixed weights and the survey prior,
  how common each class is at each redshift.
- It gives the probability of each of 15 classes and of five groups of classes, the redshift with its range (and a
  second redshift peak when there is one), the peak date and the class confidence, with any warnings and notes,
  including when the S/N is below what a class needs.
- The report adds the fit, each spectrum's phase, the class each score prefers, similar supernovae and the class
  probabilities. With ``--accumulate`` it also shows the result spectrum by spectrum.
- It reads CSV, ECSV and Parquet files, pandas and astropy tables, and arrays. A host redshift, a redshift range, a
  peak date with its error or a set of classes can be added.
- It can use only some of a transient's spectra: by date, by S/N or by number.
- It classifies one transient or many, on CPUs or a GPU. A long run saves as it goes, can resume, and can be split
  into jobs; ``strider info`` counts a run's results and gives its time and memory.
- It writes the results as Parquet, CSV or JSON, with a figure for each transient and, on request, probability maps
  and redshift curves.
- `Reading a result <docs/reading.rst>`__ says what each output means, and `Result fields and files
  <docs/results.rst>`__ lists the fields and files.
