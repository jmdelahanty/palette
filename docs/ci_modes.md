# CI modes: the fast per-pull-request run and the full run

`.github/workflows/ci.yml` runs in one of two modes. The first job, `ci mode`,
decides which, and prints the reason in its log.

| | Fast | Full |
|---|---|---|
| When | An ordinary pull request | A merge-queue batch branch, a pull request labelled `ci-full`, a pull request that changes CI or test infrastructure, a manual run |
| Static checks (generated artifacts, import boundaries, file-size ratchet, zarr open modes, observed metadata literals, contract freshness) | run | run |
| Package build and collection of the whole test suite | run | run |
| Tests | the guard tests plus the tests related to the changed files, in 1 to 16 `fast tests (part N)` jobs | all 16 `non-gpu tests (shard N)` jobs |
| `ci-fast` | green when everything above passed | skipped |
| `ci-required` | **fails on purpose** | green when every job passed |
| Merge evidence | **no** | yes, on the exact commit it ran on |

## What a fast run means

A green `ci-fast` says the change is ready for review. It does not say the
change can be merged: most of the suite did not run. `ci-required` fails in a
fast run with this line, so that nothing reads a fast run as a full one:

    ci-required: FAIL: fast run: this is not merge evidence; merge goes through a batch branch or the ci-full label

A fast pull request therefore shows, next to a green `ci-fast`:

- a red `ci-required`;
- no `non-gpu tests (shard 0)` to `(shard 15)` checks at all;
- one skipped check with the literal template name
  `non-gpu tests (shard ${{ matrix.shard }})`, which is how GitHub reports a
  matrix job that was skipped as a whole.

That is the expected picture. `ci-required` goes red as soon as the static
checks finish, about five minutes before `ci-fast` does, so wait for
`ci-fast` before reading the result. The `main` ruleset still requires
`ci-required` and all 16 shards, so GitHub will not merge it.

A green `ci-fast` is also what admits a pull request into a batch branch.

## How long it takes

Measured on GitHub, with a part cap of 8:

| Run | What changed | Mode | Test jobs | Compute, no runner wait | Actual wall |
|---|---|---|---|---|---|
| Probe #727, first | one docs line | fast | 3 parts of about 8 min; `ci mode` 22 s | 9.5 min | 9.5 min |
| Probe #727 at 3c569283e | a comment in `src/fisheye/shared/mask_geometry.py`, a widely imported module, plus a docs line | fast | 132 related files + 94 guards in 8 parts of 16 to 25 min each; 144 test-minutes (148 estimated) | about 26 min | 67 min: parts waited 119 to 878 s for runners while a full run was queued |
| #726's own run | CI itself | full | 16 shards | 35.6 min | 35.6 min |

So a fast run is between about 10 minutes (a change few tests depend on) and,
with 8 parts, about 26 minutes of compute (a change to a widely imported
module). Actual wall time depends on how long jobs wait for runners, which
neither mode controls.

After the second probe the part cap was raised from 8 to 16, the number of
runners a full run uses, so that a large selection still finishes near the
7-minute target per part. Measured with 16 parts on a third probe (the same
one-line change to a widely imported module): 132 related test files plus 94
guards in 16 parts; 6.5 to 15.1 minutes of pytest per part, 8.9 to 17.6
minutes per job; 23.2 minutes wall, about 19 minutes without runner waits.
The script's own estimate for that selection was a longest part of 11.6
minutes, so the estimates below ran about 30% low in this one case.

Estimated, not measured. Replaying the last 25 merged pull requests (22 fast,
3 full) against the duration baseline, with 142 s of setup per test job and no
waiting for runners:

| Part cap | Median | Worst | Job-minutes, median / worst |
|---|---|---|---|
| 8 | 11.6 min | 19.7 min | 72 / 157 |
| 16 | 10.1 min | 11.6 min | 74 / 176 |

These estimates ran low for the large case: the cap-8 estimate for a
125-test-minute selection was a longest part of 15.7 min, and the measured
144-test-minute probe had parts of 16 to 25 min. Read the worst-case
estimates as optimistic. The guard tests are the floor: every fast run pays
about 13 to 16 test-minutes for them.

A selection whose estimated test time is more than half of the whole suite
runs in full mode instead.

## How a change reaches main

The merge queue builds a batch branch (`agent/palette/batch-*`) that contains
the change, and the batch pull request gets the full run. Main takes only a
commit whose exact tree passed that full run; `main-integration` checks this
after the merge. When a batch fails, the failing member is removed and the
batch is rebuilt.

## Asking for a full run on one pull request

Add the label `ci-full`, then push a commit or choose "Re-run all jobs" on the
latest CI run. The mode job reads the labels when it runs, not when the pull
request was opened. Remove the label to go back to fast runs.

## When a pull request is full without being asked

A pull request runs the full suite automatically when it changes:

- anything under `.github/`;
- `ci-constraints.txt`, `pyproject.toml`, `setup.py`, `setup.cfg`,
  `pytest.ini`, `requirements-megabouts.txt`, `scripts/py`;
- any `conftest.py`, any module a conftest loads through `pytest_plugins`,
  any `tests/*.py` helper, any `tests/**/__init__.py`;
- `scripts/ci_*` (the shard table, the gate, the selection script, the
  duration baseline) or `tests/ci_guard_tests.txt`;
- a file the selection script cannot relate to tests: an unknown top-level
  path, a data or config file that no code or test names, a Python file it
  cannot parse;
- so much that the related tests are more than half of the suite.

It is also full whenever the mode job cannot read the pull request's labels or
changed files. Every doubt resolves to full.

## What a fast run selects

`scripts/ci_select_tests.py` owns the rule. For the files a pull request
changes, it selects:

- every changed test file;
- for a changed module under `src/` or `scripts/`: the test files that import
  it, that import a module which imports it (one level, which covers
  re-exports and thin wrappers), or that contain its name;
- for a changed test helper or fixture file: the tests that name it or its
  fixture directory, else the tests in the same directory;
- for a changed data or config file: the tests that name it, and the tests of
  the modules that name it;
- for a changed document: only the tests that name that document.

A bare file name, stem or folder name is used as a search word only while at
most 20 test files contain it. `README.md`, `environment` or `fisheye` say
nothing about which tests a file belongs to, so a fixture folder's README is
related to tests by its path and its folder's name, not by the word
`README.md`. A file's full path is always a search word.

It always adds the guard tests: the test files listed in
`tests/ci_guard_tests.txt`, which walk or parse the repository and can
therefore break on a change to any file. That file is the one owner of the
list. `tests/unit/fisheye/test_ci_select_tests.py` fails when a test file that
looks like a tree scan is not in it; add new ones by hand or with
`scripts/py scripts/ci_select_tests.py guards --write`.

Further rules, each for a case that was missed before it existed:

- a changed test file also selects the test files that import from it;
- a changed `__init__.py` selects the tests that import anything in its
  package or name the package by its dotted path (`fisheye.intake`); it is
  not matched by its directory name alone, which is too often an ordinary
  word;
- Python under `apps/`, `workflows/`, `tools/`, `playgrounds/` and the like is
  indexed like source: tests that import it, or that name a script which
  imports it, are selected;
- a data file is also found by its bare stem in tests, because loaders build
  `stem + ".json"`;
- a renamed file counts under both its old and its new name;
- nothing is assumed inert: a file under `playgrounds/`, `matlab/`,
  `agents_todo/` or `meeting_artifacts/` selects the tests that refer to it
  or to its folder, and only when nothing refers to it does it select none.

### The known limit

The selection follows imports one level. A test that reaches a changed module
through two or more intermediate modules, and does not name it, is not in the
fast run. The full run on the batch is what catches that.

Measured on main at 40fe8b75d for the shared helper
`src/fisheye/shared/subject_mask_seed_validity.py`: the fast run selects 65
test files; 916 test files reach it through some chain of imports. The other
851 run only in the full run. Following every level would select most of the
suite for most changes, which is the full run again.

The mode job builds its index once (about 17 s) and gives up after 240 s: a
plan that is still being worked out then becomes a full run.

To see what a change would select, without GitHub:

    git diff --name-only origin/main...HEAD > /tmp/changed.txt
    scripts/py scripts/ci_select_tests.py plan --event pull_request \
        --head-ref "$(git branch --show-current)" \
        --changed-files-from /tmp/changed.txt --json

## Consequences to know about

- A fast run ends with the workflow run marked failed, because `ci-required`
  fails. Read `ci-fast`, not the run's overall colour, for a pull request.
- `scripts/ci_pytest_timings.py --latest-successful-runs` only sees full runs,
  because only they succeed. The shard duration baseline is therefore
  refreshed from batch runs.
- `ci mode` is not one of the ruleset's required checks. `ci-required`
  requires its success itself, so the ruleset's 24 required checks are
  unchanged.
