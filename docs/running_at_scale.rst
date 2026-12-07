Running many transients
=======================

For thousands of transients, on a cluster or one computer, write the results to a parquet file. Such a run can stop
and carry on, and can be split into jobs.

A run
-----

.. code-block:: console

    strider classify spectra.parquet -o results.parquet --workers 32

STRIDER reads the table one transient at a time, so memory does not grow with its size. The rows of each transient
must be together. As it goes, STRIDER saves the results in the folder ``results.parquet.parts``. When every transient
is done, the saves are joined into ``results.parquet`` and the folder is removed.

If the run stops, for any reason, run the same command with ``--resume``. It skips the transients already saved and
carries on. It needs the same input file, model, settings, STRIDER version, job and ``--only`` list, and stops if any
of them changed. For new or corrected spectra, write to a new file. With nothing saved yet, ``--resume`` starts the
run, so a cluster job that may be restarted can use it from the start. Once the file is complete, it says so and
stops. ``--resume`` continues the results only, so it cannot be given with ``--probability-maps`` or
``--redshift-curves``.

The exit code does not report a transient that failed while others were classified. Check each row's ``status`` and
``failure``. In Python, pass ``keep=False`` to ``model.classify_many`` for a large run, so that it does not keep every
result in memory.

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
into ``run/results.parquet``. ``strider merge`` joins results files only. It needs every job, once each, from the same
input file, model and settings; ``--partial`` joins only the jobs given. In Python, use ``model.classify_many(...,
job=(k, n), resume=True)``, then ``strider.runs.merge(..., partial=True)``: checking that the jobs make a whole run
needs the input file, which only the command line records.

On a Slurm cluster, an array of jobs does this. First run ``strider check`` once on a login node, so that the model is
in ``~/.cache/strider`` (or ``STRIDER_MODEL_DIR``) before the jobs start. Then add the site's account, partition and
time lines. Ask for the whole node's memory, or about 10 GB per worker (`Time and memory`_), and give ``--workers``
the smaller of the node's cores and its memory in GB divided by 10. Here each job is one node with 32 cores and at
least 320 GB, and sets ``OMP_NUM_THREADS=1`` as `Workers and GPUs`_ explains:

.. code-block:: bash

    #!/bin/bash
    #SBATCH --nodes=1
    #SBATCH --cpus-per-task=32
    #SBATCH --array=0-3
    #SBATCH --mem=0  # the whole node's memory
    source ~/strider-env/bin/activate  # the environment STRIDER is installed in
    export OMP_NUM_THREADS=1
    strider classify spectra.parquet -o job${SLURM_ARRAY_TASK_ID}.parquet \
        --job ${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT} --workers 32 --resume

When every job has finished, ``strider merge job*.parquet -o results.parquet`` joins them. A job stopped by the
scheduler, at its time limit or otherwise, first saves the transients done; run it again and ``--resume`` carries on.
A job left with no transients of its own exits without an error.

Workers and GPUs
----------------

``--workers 32`` classifies 32 transients at once, each in its own process on one CPU core. This is the fastest way
through a large batch on CPUs. Each worker holds its own copy of the model, so memory (`Time and memory`_), more often
than the number of cores, sets how many a machine can run. Results are written as they finish, so a results file can
hold them in another order than the input. In Python, pass ``workers=32`` to ``model.classify_many``, and call it
under ``if __name__ == "__main__":``. On the command line, one process uses PyTorch's default number of threads; in
Python, ``strider.load_model(threads=4)`` sets how many cores one process uses.

With many workers, set ``OMP_NUM_THREADS=1`` (or ``OPENBLAS_NUM_THREADS=1``) for the run:

.. code-block:: console

    OMP_NUM_THREADS=1 strider classify spectra.parquet -o results.parquet --workers 32

Otherwise NumPy in each worker uses every core.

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

CPU or GPU
----------

Many workers on a cluster's CPU nodes suit a large batch; a GPU suits a batch on one machine that has one.

Seconds per transient with strider-15class on a Mac (Apple M5 Pro), for simulated transients with 5, 20 and 60
spectra:

==================================  ===  ===  ===
Spectra                               5   20   60
==================================  ===  ===  ===
One CPU core                          8   36  115
One process, default threads          4   12   41
Mac GPU (``--device mps``)            1    4   11
==================================  ===  ===  ===

On an NVIDIA A100 GPU (``--device cuda``), the bundled example, 11 spectra, takes about 0.5 seconds; on the same
machine's 64-core CPU it takes about 3 seconds. Both give the same answers.

As it runs
----------

In a terminal, ``strider classify`` shows how far it has got on one line, and ends with a summary::

    ✓ 412 classified in 2 h 05 min → results.parquet, at most 7.0 GB of memory

In a job's log, it writes a line about once a minute instead, and one at the end. ``--verbose`` adds a line for each
transient, with its time and memory. In Python, these go to the ``strider`` logger.

Time and memory
---------------

Each process, and so each worker, needs about 7 GB of memory, 8 GB with ``--accumulate``, and up to about 10 GB for a
transient with over 100 spectra. With workers, allow about 10 GB each, as the main process needs room too. Before its
first transient each process takes about 30 seconds to load the model and build its tables, or 50 seconds on one core.

The time per transient grows with its number of spectra: about 2 seconds per spectrum on one CPU core, and under 1
second with the default threads (`CPU or GPU`_). ``--max-spectra 16`` bounds the time a transient with many spectra
takes, at some cost for distant, faint transients.

``strider info results.parquet`` shows how a results file was made: the STRIDER version, the model, the settings, the
input file and the machine. It also counts the transients by status, by most likely class and by warning or note,
and those with a probability of SN Ia of 90% or more, then sums up the time and memory the run took, to plan the next
(add ``--json`` for programs). For the bundled batch, ``strider/data/example.parquet``::

    Transients: 3 (3 classified)
    SN Ia with a probability of 90% or more: 2 of 3 classified (67%)
    Most likely class: SN Ia 2, IIP 1
    Warnings and notes: few classes trained at the redshift 1, spectra cover too
      little of the prism's range 1, peak date unreliable 1
    Time: 2.4 s per transient (median), 90% under 5.8 s, longest 6.7 s; 1.1 s per
      spectrum (median); 0.011 CPU hours in all
    Memory: at most 6.2 GB in one process

Each row of the results also gives its transient's ``status``, time and memory; `Result fields and files
<results.rst>`__ lists the status values.

Checking a run
--------------

- Run ``strider check`` on each new machine or container.
- Every results file records the STRIDER version, the model, the input and the settings; ``strider info
  results.parquet`` shows them.
