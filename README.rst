STRIDER
=======

**STRIDER** (**S**\ pectral **T**\ ime-se\ **R**\ ies **IDE**\ ntifier for **R**\ oman) is a Python package that
classifies supernovae and other transients, and measures their redshifts, from time series of Roman WFI prism spectra.
It is built for Type Ia supernova cosmology and for transient science more broadly. For each transient it gives the
probability of each of 15 classes, the redshift with its range, the peak date and the class confidence.

.. image:: docs/_static/how_it_works.png
   :alt: How STRIDER works: a time-series network and a joint spectral fit score the spectra, and the scores are
         combined with how common each class is at each redshift.

STRIDER reads a transient's spectra in two ways. A time-series network, trained on simulated Roman transients,
compares the spectra with each class's templates at every redshift and follows how they change over time. A joint
spectral fit compares all the spectra at once with each class's templates at one redshift and one peak date, scoring
both their shapes and how their brightness rises and fades. STRIDER combines the scores with the survey prior:
how common each class is at each redshift. A host redshift, a redshift range, a peak date or the classes allowed
can be added. The result is the probability of each class at each redshift.

In and out
----------

- **In:** each spectrum's date (MJD), wavelengths (Å), flux and errors, corrected for Milky Way dust and with the host
  galaxy's light subtracted. They can come as a CSV, ECSV or Parquet file, an astropy or pandas table, or arrays.
  Optionally, a host redshift, a redshift range, a peak date or the classes to allow.
- **Out:** the probability of each class, the redshift and its range, the peak date, the class confidence and any
  warnings. They come as a printed summary or full report, a Parquet, CSV or JSON file, and a figure.

STRIDER was trained on simulations; its `known limits <docs/models.rst>`_ say where results need care.

Install
-------

STRIDER needs Python 3.11 or newer.

.. code-block:: console

    git clone https://github.com/Roman-Supernova-PIT/strider.git && cd strider
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install .
    strider check

``strider check`` downloads the model the first time and checks the install. `Installation
<docs/installation.rst>`_ covers GPUs and the optional extras.

Example
-------

.. code-block:: python

    import strider

    model = strider.load_model()  # downloads the model the first time
    example = strider.load_example()
    result = model.classify(example)
    print(result)
    model.plot_accumulation(example, path="example.png", true_redshift=0.868, true_peak_mjd=61942.2)

.. code-block:: text

    STRIDER result
      Class          SN Ia           >99%
      Group          SN Ia           >99%
      Redshift       0.864 (+/- 0.004)
      Peak date      MJD 61941.8 (+1.1, -1.4 days)
      Confidence     High            SN Ia ahead of the runner-up, Ib (spectra only)
      Data           11 spectra      over 100 days observed, S/N 6.4 per 100 A

The example is a simulated SN Ia at redshift 0.868 that peaked on MJD 61942.2; the errors in brackets give the
central 68% range. Its figure, drawn with ``model.plot_accumulation``, also shows the result spectrum by spectrum.

.. image:: docs/_static/example.png
   :alt: The example's figure: the result, the spectra against the best fit, the closest match against the runner-up,
         the light curve, the probability of each class and redshift, and the result spectrum by spectrum.

For another transient, write a CSV file with one row per pixel and the columns ``mjd``, ``wavelength``, ``flux`` and
``error``, and run:

.. code-block:: console

    strider classify my_transient.csv

Many transients
---------------

For many transients, write a Parquet table with one row per spectrum and run:

.. code-block:: console

    strider classify spectra.parquet -o results.parquet --workers 8

Each worker needs about 7 GB of memory. `Running many transients <docs/running_at_scale.rst>`_ explains long runs,
jobs, workers and GPUs.

`Documentation <docs/README.rst>`_ | `How it works <docs/how_it_works.rst>`_ |
`Reading a result <docs/reading.rst>`_ | `Tutorial <docs/tutorial.ipynb>`_ |
`Issues <https://github.com/Roman-Supernova-PIT/strider/issues>`_ | Cite Dixon et al. (in prep.) | BSD 3-Clause
licence | By the Roman Supernova Project Infrastructure Team
