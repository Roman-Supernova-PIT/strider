STRIDER
=======

**STRIDER** classifies transients from their Roman prism spectra. For each transient it gives the probability of
each of 15 classes, the redshift with its range, the peak date and the class confidence.

STRIDER is in active development, and its models and outputs may change between versions. It was trained on
simulations and expects spectra with the host galaxy's light subtracted. Its `known limits <docs/models.rst>`_ say
where results need care.

.. image:: docs/_static/how_it_works.png
   :alt: How STRIDER works: a time-series network and a joint spectral fit score the spectra, and the scores are
         combined with how common each class is at each redshift.

STRIDER reads a transient's spectra in two ways. A time-series network, trained on simulated Roman transients,
compares the spectra with each class's templates at every redshift and follows how they change over time. A joint
spectral fit compares all the spectra at once with each class's templates at one redshift and one peak date, scoring
both their shapes and how their brightness rises and fades. STRIDER combines the scores with how common each class is
at each redshift, and with a host redshift or other prior information when known, to give the probability of each
class at each redshift.

In and out
----------

- **In:** each spectrum's date (MJD), wavelengths (Å), flux and errors. They can come as a CSV, ECSV or Parquet
  file, an astropy or pandas table, or arrays. Optionally, a host redshift, a redshift range, a peak date or the
  classes to allow.
- **Out:** the probability of each class, the redshift and its range, the peak date, the class confidence and any
  warnings. They come as a printed summary or full report, a Parquet, CSV or JSON file, and a figure.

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
    result.plot("example.png")

.. code-block:: text

    STRIDER result
      Class          SN Ia           >99%
      Redshift       0.864 (+/- 0.004)
      Peak date      MJD 61942.1 (+1.1, -1.4 days)
      Confidence     High            next best IIb
      Data           11 spectra      over 100 days, S/N 6.4 per 100 A

The example is a simulated SN Ia at redshift 0.868 that peaked on MJD 61942.2; the errors in brackets give the
central 68% range. Its figure, drawn with ``model.plot_accumulation``, also shows how the result built up as the
spectra arrived.

.. image:: docs/_static/example.png
   :alt: The example's figure: the result, the spectra against the best-fitting template, their brightness against
         the class's light curve, the probability of each class and redshift, and how the result built up.

For another transient, write a CSV file with one row per pixel and the columns ``mjd``, ``wavelength``, ``flux`` and
``error``, and run:

.. code-block:: console

    strider classify my_transient.csv

Many transients
---------------

For many transients, write a Parquet table with one row per spectrum and run:

.. code-block:: console

    strider classify spectra.parquet -o results.parquet --workers 8

`Running many transients <docs/running_at_scale.rst>`_ explains long runs, jobs, workers and GPUs.

`Documentation <docs/README.rst>`_ | `How it works <docs/how_it_works.rst>`_ |
`Reading the results <docs/results.rst>`_ | `Tutorial <docs/tutorial.ipynb>`_ |
`Issues <https://github.com/Roman-Supernova-PIT/strider/issues>`_ | Cite Dixon et al. (in prep.) | BSD 3-Clause
licence | By the Roman Supernova Project Infrastructure Team
