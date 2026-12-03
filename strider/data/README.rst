- ``example.parquet``: three simulated transients, one row per spectrum, used by ``strider.load_example`` and
  ``strider check``.
- ``example.csv``: the first of them, one row per pixel, for the command-line example.
- ``example_by_pixel.parquet``: the same three, one row per pixel, with each spectrum's ``spectrum_id``.
- ``example_own_names.parquet``: the same three under other column names, with wavelength in microns and flux per unit
  frequency. Read it with ``--columns object_id=SNID,wavelength=lam,error=flux_error --wavelength-unit micron
  --flux-density f_nu``.
- ``example_expected.json``: the results ``strider check`` expects, for each model.
