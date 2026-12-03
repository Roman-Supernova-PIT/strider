Running many transients
=======================

For thousands of transients, on a cluster or one computer, write the results to a parquet file. Such a run can stop
and carry on, and can be split into jobs.

A run
-----

.. code-block:: console

    strider classify spectra.parquet -o results.parquet --workers 32

STRIDER reads the table one transient at a time, so memory does not grow with its size. The rows of each transient
must be together. As it goes, STRIDER saves the results in the folder ``results.parquet.parts``, every 100 transients
or 5 minutes. When every transient is done, the saves are joined into ``results.parquet`` and the folder is removed.

If the run stops, for any reason, run the same command with ``--resume``. It skips the transients already saved and
carries on. It needs the same input file, model, settings, STRIDER version, job and ``--only`` list, and stops if any
of them changed. For new or corrected spectra, write to a new file. With nothing saved yet, ``--resume`` starts the
run, so a cluster job that may be restarted can use it from the start. Once the file is complete, it says so and
stops.

STRIDER never overwrites a parquet results file: give a new name, or remove the old file first. Give every job its own
results file. ``strider info results.parquet.parts`` shows how far a run has got, and
``pyarrow.parquet.read_table("results.parquet.parts")`` reads what a stopped run saved.

Splitting a run into jobs
-------------------------

``--job K/N`` makes a run job K of N, with K from 0 to N - 1, so N jobs can share one input. Each transient goes to
one job by its ``object_id``, the same way on any machine. Give each job its own results file, then join them:

.. code-block:: console

    strider classify spectra.parquet -o job0.parquet --job 0/4 --resume
    ...
    strider classify spectra.parquet -o job3.parquet --job 3/4 --resume
    strider merge job0.parquet job1.parquet job2.parquet job3.parquet -o results.parquet

With ``-o run``, a folder, each job writes ``results_job_K_of_N.parquet`` in it, and ``strider merge run`` joins them
into ``run/results.parquet``. ``strider merge`` needs every job, once each, from the same input file, model and
settings; ``--partial`` joins only the jobs given. In Python, use ``model.classify_many(..., job=(k, n),
resume=True)`` and ``strider.runs.merge``.

On a Slurm cluster, an array of jobs does this. Add the site's account, partition and time lines:

.. code-block:: bash

    #!/bin/bash
    #SBATCH --nodes=1
    #SBATCH --array=0-3
    strider classify spectra.parquet -o job${SLURM_ARRAY_TASK_ID}.parquet \
        --job ${SLURM_ARRAY_TASK_ID}/4 --workers 32 --resume

When every job has finished, ``strider merge job*.parquet -o results.parquet`` joins them. A job that was stopped
carries on when it is run again. STRIDER keeps the model in ``~/.cache/strider``; set ``STRIDER_MODEL_DIR`` to keep it
elsewhere.

Workers and GPUs
----------------

``--workers 32`` classifies 32 transients at once, each in its own process on one CPU core. This is the fastest way
through a large batch on CPUs. Each worker holds its own copy of the model, so memory, more often than the number of
cores, sets how many a machine can run (below). Results are written as they finish, so a results file can hold them in
another order than the input. In Python, pass ``workers=32`` to ``model.classify_many``, and call it under ``if
__name__ == "__main__":``. ``strider.load_model(threads=4)`` sets how many cores one process uses.

``--device cuda`` (``strider.load_model(device="cuda")``) runs STRIDER on an NVIDIA GPU, and ``--device mps`` on a
Mac's GPU. Workers run on the CPU, so use one run per GPU. STRIDER uses the first GPU it sees; set
``CUDA_VISIBLE_DEVICES`` to choose another. To use several GPUs, run one job on each, then join them:

.. code-block:: console

    CUDA_VISIBLE_DEVICES=0 strider classify spectra.parquet -o job0.parquet --job 0/4 --device cuda --resume &
    CUDA_VISIBLE_DEVICES=1 strider classify spectra.parquet -o job1.parquet --job 1/4 --device cuda --resume &
    CUDA_VISIBLE_DEVICES=2 strider classify spectra.parquet -o job2.parquet --job 2/4 --device cuda --resume &
    CUDA_VISIBLE_DEVICES=3 strider classify spectra.parquet -o job3.parquet --job 3/4 --device cuda --resume &
    wait
    strider merge job0.parquet job1.parquet job2.parquet job3.parquet -o results.parquet

As it runs
----------

In a terminal, ``strider classify`` shows how far it has got on one line, and ends with a summary::

    ✓ 412 classified in 2 h 05 min → results.parquet · at most 4.6 GB of memory · CPU

In a job's log, it writes a line about once a minute instead, and one at the end. ``--verbose`` adds a line for each
transient, with its time and memory. In Python, these go to the ``strider`` logger.

Time and memory
---------------

Each process, and so each worker, needs about 4 to 5 GB of memory, and up to about 9 GB for a transient with over 100
spectra. It also takes 10 to 20 seconds to get ready on its first transient.

The time per transient grows with its number of spectra. On one CPU core, it is about a second per spectrum, so about
20 seconds for a transient with 20 spectra. On a data-centre GPU, it is a second or two per transient, and on a Mac's
GPU a few seconds. ``--max-spectra 16`` bounds the time a transient with many spectra takes, at some cost for
distant, faint transients.

``strider info results.parquet`` shows how a results file was made: the STRIDER version, the model, the settings, the
input file and the machine. It also sums up the time and memory the run took, to plan the next (add ``--json`` for
programs)::

    Time: 17 s per transient (median), 90% under 20 s, longest 25 s; 1.1 s per spectrum (median); 1.9 CPU hours in all
    Memory: at most 4.6 GB in one process

Each row of the results also gives its transient's ``status``, time and memory (`Reading the results
<results.rst>`__).
