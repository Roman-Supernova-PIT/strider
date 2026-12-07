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

For a pipeline, install a release tag. It fixes the version and the default model:

.. code-block:: console

    pip install git+https://github.com/Roman-Supernova-PIT/strider.git@0.5.0

Install from a clone or a release tag, not a downloaded archive, so that STRIDER knows its version.

Then run ``strider check``. It downloads the model (about 140 MB) the first time and checks that STRIDER gives the
expected results:

.. code-block:: console

    strider check

Each process needs about 7 GB of memory.

Models are kept in the folder ``STRIDER_MODEL_DIR`` names, or in ``~/.cache/strider``; ``strider models`` shows which
folder and which models are there. Without internet access when STRIDER runs, as in some containers, run ``strider
check`` once beforehand to download the model. Where it cannot download at all, as on some clusters' compute nodes,
download
``strider-15class-0.5.tar.gz`` from the release page and copy it, still packed, into that folder. STRIDER checks its
checksum before it uses it.
