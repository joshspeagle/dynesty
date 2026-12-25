The testing suite is executed using pytest with all the tests inside the `tests/` folder

A few notes on running and writing tests

### Requirements
The test suite makes use of packages that are not required by dynesty itself. To install these additional packages, use

```
pip install .[dev]
```

### Slow vs fast tests
The majority of tests are designed to take together ~ 30 min of wall time, but a few tests take a long time. To exclude the slow tests you can run the pytest as

```
pytest -m 'not slow'
```
Long tests include notebook tests and some high-dimensional validation tests

### Testing in parallel
If you have many CPUs, you can run the tests in parallel using
```
pytest  -m 'not slow' --dist loadgroup  -n 10
```
(if you have 10 CPUs). This way the test suite should finish in a few minutes.

### Random seeds
By default the testing suite uses the same random seed for all the tests to ensure the consistency. It is occasionally useful to run with different seeds. For this you can set the environment variable `DYNESTY_TEST_RANDOMSEED` to any integer value.
If you are writing a new test you need to use the the `get_rstate()` function (from `tests/utils.py`)


### Test printing
By default most of the tests will not print any output. You can enable the printing of progress by setting the environment variable `DYNESTY_TEST_PRINTING=1` and use `-s` flag of pytest

### Jupyter notebooks tests
To test that the Jupyter notebooks run, you can run the `tests/test_notebooks.py` test. These tests rely on dynesty 
being installed in the Python environment referred to by the default `python3` Jupyter kernel.

### Performance
The benchmarks in `benchmarks/` are run with [asv](https://asv.readthedocs.io) (`pip install asv`). There are two of them, evaluated on a few static and dynamic problems

* `track_ncall`, the average number of likelihood calls per run. It is the same every time if the sampling did not change, so a change of more than 10% is almost certainly real
* `time_run`, the time of one run with a very cheap likelihood, i.e. the overhead of dynesty itself. It depends on the machine and is only accurate to about 10%

To compare the last commit with a release, i.e. v3.2.0 (this takes about 6 minutes)
```
asv machine --yes
asv continuous --no-only-changed v3.2.0 HEAD
```
In the table `+` marks the benchmarks that became slower or need more calls, and `-` the ones that improved.

To plot the performance over time (this takes about 3 minutes per commit)
```
asv run --steps 20 v3.0.0..master
asv publish
asv preview
```
On github the comparison is done for each pull request and each push to master, and is shown in the summary of the `Performance` workflow. It fails if the number of likelihood calls increased by more than 10% or if a benchmark crashed (see the log), but not because of the timings.
