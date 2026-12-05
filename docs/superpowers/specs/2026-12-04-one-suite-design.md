# PACo's one suite: the fast and slow tests joined, shorter

> **Stopped after Task 1 (2026-12-05, the user):** the old workflow and agent are replaced step by step and nothing is spent keeping them working. Their 230 heavy tests went back behind `--slow` (dormant, deleted with the code each step removes); the fast suite kept pytest-xdist, one thread per worker (5 min, 11 serial).


2026-12-04. Short design. The user approved the approach that day ("Yes do what you suggest and the same for the fast suite. Good if we could have only one suite that is fast"). That evening they made it precise: "join both to have an unique one and to make it shorter", run in parallel. They also chose to have it built that night without waiting for their review.

## Why

PACo has two suites today:

- **Fast:** 1,416 tests, 11 min, `uv run pytest`.
- **Slow:** 230 tests marked `slow`, 64 min and 37 GB, `--slow`. It processes `active_test_profile` again in about 19 files and runs real inversions.

The slow suite is too long to run as a check, so most changes never meet it. Plan 1 found a bug that only a slow test held (a curve copied with `dataclasses.replace`).

## Goals

- **One suite.** Every test of both suites runs on `uv run pytest`. There is no `slow` marker and no `--slow` option.
- **Shorter.** A few minutes on this machine (12 cores), the whole suite.
- **Each test checks what it checks today.** A test that shares a processing, or runs a smaller inversion, keeps its assertions.

## Non-goals

- The tests of what the adaptive workflow's steps remove are dropped as each step removes it, not here.
- sigpipe's and PAC's suites stay as they are.

## Anti-goals

- **Lost coverage:** a test dropped without a reason in the plan, or an assertion weakened to fit a shorter run.
- **Flaky runs:** a test that passes alone and fails beside others in parallel.
- The old 64-min suite rerun as a check.

## Approaches

The user chose the approach suggested on 2026-12-04, with parallel runs added on the night of 2026-12-04:

- **Parallel runs:** `pytest-xdist`, a plain pytest plugin, on every core (`-n auto`).
- **One processing per line, shared:** the test lines are processed, picked and inverted once per session, and each test that changes the result works on a copy.
- **Small inversions** where a test checks the plumbing, not the inversion's result.
- **Short synthetic lines** for behaviour tests that don't need the test profiles' real records.

The one alternative was parallel runs alone. It was set aside because the processings repeated in about 19 files, and the real inversions, would still bound the suite's time.

## Design

- **The split goes.** The `slow` marker, its registration, `--slow` and the deselection hook are removed, and so are the marks on the tests.
- **xdist:**
  - it is added to PACo's dev group and to `uv.lock`;
  - `addopts` runs `-n auto`;
  - tests that write files already write in `tmp_path`;
  - a test that holds global state (ports, environment, module caches) is made safe to run beside others.
- **Measured first:** the joined suite runs once in parallel with `--durations`. Its slowest files and fixtures, by that measure, are the ones changed. This run is the new suite's, not the old slow suite run as a check.
- **Shared work:** a session fixture processes a line once, for the tests that read it. Under xdist, each worker has its own session; if workers repeating the work bound the time, they share one result, made once behind a file lock. Tests that change a result copy it first.
- **Small inversions:** the samplers the tests run (iterations, chains) are the smallest that still give what each test asserts.
- **Synthetic lines:** used where a test checks PACo's behaviour (a gate's decision, a retry, a log) and the measured time says the test profile is what costs.
- **Docs and tooling:** the README's Develop section, the commit hook (`fast-tests`) and CI run the one suite.

## Checks

- **Green:** the whole suite passes in parallel, run twice: two runs catch a test that depends on its neighbours.
- **Coverage:** every test of today's two suites runs, save those the plan lists as dropped, each with its reason.
- **Time:** the wall time of the one suite, against today's 11 + 64 min.
- **pyright and ruff:** clean on src and tests.

## Left to the builder

- the order of the changes, by measured time;
- the fixtures' names and scopes;
- which tests move to synthetic lines, with the reason in the plan.
