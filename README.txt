Radar 2027 local reproduction package
====================================

Purpose
-------
This is a local, unpublished reproduction package for the precision_scan_v2
experiment. It preserves the numerical algorithms, configuration, random seeds,
and strict source/environment checks used by the completed experiment. It is
separate from the manuscript and future journal development.

The paper studies local covariance mismatch and a finite-particle construction
based on SVN updates. The code does not define a proper full-space position
posterior or guarantee calibration of the terminal empirical covariance.

Contents
--------
code/                         Exact frozen computation sources and configuration;
                              plus the existing paper plotting script.
data/freezes/precision_scan_v2/ Original freeze manifest and source snapshots.
reference/summary/            Three unmodified formal summary tables and compact
                              plotting metadata, not the full summary manifest.
reference/figures/            The two paper figures in PDF and PNG formats.
reference/input_manifest.json Original observation-generation provenance.
reference/verification_report.json
                              Existing formal source/integrity report, not a
                              validation report for a newly executed package run.
manifest.json                 Package file hashes and source provenance.
check_package.py              File identity checks using the standard library.
plot_reference.py             Figure-only reproduction from frozen summaries.

Generated full-run inputs, results, summaries and verification reports go under
this package's data/ directory. New reference-figure renders go under output/.
No original project data is overwritten. Existing output checks in the frozen
programs remain enabled; do not delete or overwrite outputs automatically.

Environment
-----------
The recorded scientific dependencies are pinned in code/requirements.txt:
numpy 2.3.5, scipy 1.17.1, matplotlib 3.11.2. The original interpreter was Python
3.11.9; exact build and operating-system strings are recorded in the freeze
manifest. The plotting configuration requests STIXGeneral.

IMPORTANT: full-run checks compare Python/build, operating system, dependency
versions and computation-source hashes exactly. Installing only requirements.txt
on a different system does not satisfy these checks. This package preserves the
original-environment replay protocol; it has not been adapted or certified for
cross-platform reruns. Do not remove strict checks or replace the original freeze
manifest to make a different environment look like the historical experiment.
Such an adaptation needs a separately recorded reproduction lineage.

For the current local project, commands below can use ../code/.venv/bin/python
in place of python, provided that environment still matches the original freeze.
The environment itself is not copied into this package.

Package integrity
-----------------
Run from this directory:

    python check_package.py

This checks packaged bytes only. It does not verify scientific conclusions or
replace a numerical regression.

Figure-only reproduction
------------------------
    python plot_reference.py

This reads the frozen summary tables and renders the paper figures. It does not
generate observations, run ML-FIM/CPA/SVN, or establish a fresh experiment result.
The output PDFs need not be byte-identical because renderer metadata and fonts
can differ. Numerical table identities are checked before plotting.

Full experiment replay
----------------------
Each line is a separate command, run from this directory in the matching frozen
environment. The package initially contains no generated inputs or result files.

    python code/generate_data.py

    python code/run_methods.py

    python code/summarize.py

    python code/verify.py --checks source integrity

    python code/plot_precision_scan.py

Optional numerical replay checks after completing the experiment:

    python code/verify.py --checks source integrity regression

The formal protocol has 12 precision settings and 5000 trials per setting:
60000 shared observations and 180000 method runs. SVN uses N=100, T=200,
L0=350 m, h=3 and the frozen adaptive step schedule. Stage progress is printed by
the existing programs. The historical algorithm stage took 8372.1 seconds;
this is not a runtime guarantee. A full replay creates many result files and
substantial statistics, so it is distinct from the quick figure-only route.
No exploratory reduction of trials or automatic parameter tuning is performed.

Reference values at epsilon=0.05 mrad
-----------------------------------
Method     RMSE/m     95% ellipsoid coverage     Mean volume/m^3
ML-FIM     7.690      56.18%                     0.0806
CPA        10.544     94.62%                     1.666e4
SVN        7.664      89.94%                     0.3078

See reference/summary/representative_results.csv for unrounded values and the
other representative settings. The historical report verified 180000 successful
records, with source and integrity checks; it did not run numerical regressions.

Sources and boundaries
----------------------
SVN update mechanisms derive from the author implementation:
https://github.com/gianlucadetommaso/Stein-variational-samplers
Commit: 38c0f8c5d3b71def7430d8480d3adf2c3e11a63c
The author's implementation is attributed in the supplied computation sources.
No upstream vendor checkout, virtual environment, .env file, manuscript history,
or historical experiment branch is included. The numerical implementation here
is the project's frozen multistation adaptation, not an upstream source mirror.

This package is local and has not been uploaded or published. No public code URL
is implied by its existence. Packaging hash/static checks do not establish that
the numerical pipeline has been rerun successfully from this directory.
