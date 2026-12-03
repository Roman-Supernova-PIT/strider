Changes
=======

0.4.0
-----

STRIDER classifies transients from their Roman prism spectra, with the model ``strider-15class`` 3.0.

- It reads a transient's spectra with a time-series network and a joint spectral fit, which give three scores: the
  network score, the shape score and the light-curve score. It combines them with calibrated weights and a prior on
  class and redshift.
- It gives the probability of each of 15 classes, the redshift with its range, the peak date and the class
  confidence, with any warnings and notes. The full report adds each spectrum's phase, the SN Ia stretch and colour,
  the host's dust reddening (experimental), the closest known supernovae and the match quality.
- It reads CSV, ECSV and Parquet files, pandas and astropy tables, and arrays. A host redshift, a
  redshift range, a peak date or a set of classes can be added as priors.
- It can use only some of a transient's spectra: by date, by S/N or by number.
- It classifies one transient or many, on CPUs or a GPU. A long run saves as it goes, can resume, and can be split
  into jobs.
- It writes the results as Parquet, CSV or JSON, with a figure for each transient and, on request, probability maps
  and redshift curves.
