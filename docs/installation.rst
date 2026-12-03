Installation
============

STRIDER needs Python 3.11 or newer and PyTorch. Install it from a clone of the repository. The commands below install
the CPU build of PyTorch; for a GPU, install PyTorch as pytorch.org describes.

.. code-block:: console

    git clone https://github.com/Roman-Supernova-PIT/strider.git
    cd strider
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install .

For ECSV files, probability maps, redshift curves and reading results back as a table, install the extras
too: ``pip install ".[io]"``.

Then run ``strider check``. It downloads the model (about 120 MB) the first time and checks that STRIDER gives the
expected results:

.. code-block:: console

    strider check

Each process needs about 4 to 5 GB of memory, and up to about 9 GB for a transient with over 100 spectra. Without
internet access when STRIDER runs, as in some containers, run ``strider check`` once beforehand to download the model.
