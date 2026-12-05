# The fresh workflow's skeleton Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A new package, `paco.workflow`, that makes a line's run end to end up to M0 (records,
the line's window length, each window's shot range, the images, each window's M0), on sigpipe's
objects, with its choices and their reasons in the run; and its baseline M0 scores on the library.

**Architecture:** Functions composing sigpipe's runs (preprocess_records, build_windows,
process_windows), step 1's pieces where they are (`paco.qc.reading`, `images`, `windows`: moved at
the switch, phase 6) and sigpipe's tracker and line labeller. Its own data classes on sigpipe's
`Model`. The choices go to `workflow.json` in the run folder (PACo's: sigpipe holds no workflow).
The old engine is not touched.

**Tech Stack:** Python 3.13, pydantic (sigpipe's Model), numpy, sigpipe, synthlines; pytest, ruff,
pyright.

**Spec:** `PACo/docs/superpowers/specs/2026-12-05-fresh-workflow-design.md` (under
`2026-12-01-adaptive-workflow-design.md` and step 1's design).

## Global Constraints

- Every data class is sigpipe's `Model` (frozen, unknown keys refused; `.replace()` validates):
  no dataclass, no other BaseModel, no NamedTuple (a test keeps them out of `paco.workflow`).
- Defaults are PAC's hand pages' (sigpipe's presets), but where step 1 decided: the length per
  line, each window's own range.
- No rule tuned on active_p2 or passive_p2; scored on synthlines' library.
- `UV_NO_SYNC=1`; tests' `--basetemp` under `~/tmp`; numbers grouped by thousands with `_`.
- Commits local on `agent/workflow`, no co-author line; `SKIP=fast-tests` where the hook runs the
  old suite.

## Review Focus

1. A line whose ladder gives no window with a shot, or no clean image at any length: a reason in
   the run, never a crash.
2. A record or window that fails in sigpipe's run: the run goes on, the failure in workflow.json.
3. Passive, passive-active and active lines each run end to end (their slicing, ranges and
   geometry).
4. A window with no M0 (no ridge): no curve, its reason recorded; never a curve made up.
5. The run's folder is one PAC's pages open: run.json, records/, xmid_<x>/ and the picks where a
   hand run has them.

---

### Task 1: The package and its record

**Files:** Create `src/paco/workflow/__init__.py`, `src/paco/workflow/record.py`. Test
`tests/workflow/test_record.py`, `tests/workflow/test_homogeneity.py`.

**Interfaces:**
- Produces:
  - `Choice(Model)`: `setting: str`, `value: str`, `why: str`; `Failure(Model)`: `where: str`,
    `error: str`.
  - `WorkflowRun(Model)`: `profile: str`, `mode: Literal["active", "passive-active", "passive"]`,
    `run_id: str`, `line: tuple[Choice, ...]`, `windows: dict[str, tuple[Choice, ...]]` (by
    folder, xmid_<x>), `records: dict[str, tuple[Choice, ...]]` (by file name), `failures:
    tuple[Failure, ...]`.
  - `WORKFLOW_FILE = "workflow.json"`; `write_record(run: WorkflowRun, folder: Path)`,
    `read_record(folder: Path) -> WorkflowRun | None`.

- [ ] Tests: a record written and read back equal; `read_record` None without the file; the
  homogeneity test (no dataclass, BaseModel subclass but sigpipe's Model, NamedTuple, in
  `paco.workflow`). Run: they fail. Implement. Run: they pass. Commit.

### Task 2: The line's window length

**Files:** Create `src/paco/workflow/windows.py`. Test `tests/workflow/test_windows.py`.

**Interfaces:**
- Consumes: sigpipe's `build_windows`, `process_windows`; `paco.qc.windows.ladder`,
  `paco.qc.reading.read_ridge`, `choose_line_length`, `line_verdicts`; `paco.qc.images`.
- Produces: `line_length(profile, preset, records, run_folder, workers, lengths) ->
  tuple[int, Choice, dict[float, RidgeReading]]`: every ladder length's windows imaged into
  `<run_folder>/trials/<length>/` and read; the length read clean at the most xmids every length
  holds (its tie-breakers step 1's), its reason, and the chosen length's readings by xmid.
  RunError (sigpipe's) where no length gives a window with a shot.

- [ ] Tests on a small synthlines line of each mode: the length is one of the ladder's, the
  reason names the clean counts; a line too short for any window refused with RunError. Run:
  fail. Implement. Run: pass. Commit.

### Task 3: Each window's shot range

**Files:** Modify `src/paco/workflow/windows.py`. Test `tests/workflow/test_windows.py`.

**Interfaces:**
- Consumes: `paco.qc.windows.window_range`, `passive_active_range`; the records' SNR by offset
  (G1's measure, as the old engine's `record_snrs` gives it).
- Produces: `own_ranges(windows, profile, mode, readings, snrs, line_far) ->
  tuple[list[MASWWindow], dict[str, tuple[Choice, ...]]]`: active, the nearest shot from the
  reading and the farthest from the SNR; passive-active, one to two window lengths; passive, as
  built; each window's choices.

- [ ] Tests: active windows ranged and their reasons; passive-active one to two lengths; a range
  that would leave no shot keeps the window. Run: fail. Implement. Run: pass. Commit.

### Task 4: Each window's M0

**Files:** Create `src/paco/workflow/picking.py`. Test `tests/workflow/test_picking.py`.

**Interfaces:**
- Consumes: sigpipe's tracker and `label_line` with PAC's Auto-pick defaults; sigpipe's picks
  files.
- Produces: `pick_m0(run_folder, windows) -> dict[str, tuple[Choice, ...]]`: each window's M0
  written as the run's picks (the files PAC's picking page reads), a window without one recorded
  with its reason.

- [ ] Tests on a small synthetic line: M0 within 5 % of the truth on most windows of a clean
  line; a window with no ridge has no curve and a reason. Run: fail. Implement. Run: pass.
  Commit.

### Task 5: A line end to end

**Files:** Create `src/paco/workflow/run.py`. Test `tests/workflow/test_run.py`.

**Interfaces:**
- Produces: `run_line(profile: str, mode, overrides, workspace, workers, stop=None) ->
  WorkflowRun`: the preset (PAC's, the user's overrides), the records, the length, the ranges, the
  images, M0, workflow.json; run.json as sigpipe writes it. A stopped run leaves nothing.

- [ ] Tests: each mode end to end on a small synthetic line (records, xmid folders, picks,
  workflow.json); a failing record recorded and the run finished. Run: fail. Implement. Run:
  pass. Commit.

### Task 6: The baseline

**Files:** Create `scripts/workflow_scores.py`. Test `tests/workflow/test_scores.py` (its scoring
on one small line).

**Interfaces:**
- Produces: `score_line(file: LineFile, scratch: Path) -> LineScores` (each window's M0 score
  against `LineTruth`), a report over the library's sample and clean twins (median error, share
  of windows within 5 %, covered).

- [ ] Test: a clean line's scores are finite and in [0, 1]. Run: fail. Implement. Run: pass.
  Run the baseline on the library's sample, detached; its numbers in the ledger. Commit.
