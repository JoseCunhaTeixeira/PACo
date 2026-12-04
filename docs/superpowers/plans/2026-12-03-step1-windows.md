# Step 1: the Windows, Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. (The user chose executing-plans, inline, no subagents.)

**Goal:** One window length per line and the shot range per xmid, chosen by code from the images and scored against the best image the data allow, on a library made demanding enough along a line.

**Architecture:** sigpipe gets the widened variation and the clean twin (`sigpipe.synthetic`), the window images and the truth-free image reader (`sigpipe.masw`), and the yardstick with its truth-based reading (`sigpipe.synthetic`). PACo's workflow chooses the length from its trial images with the reader, sets each window's shot range, and loses the composite and the trial ladder's picks.

**Tech Stack:** Python 3.14, numpy, pydantic, pytest; sigpipe-core (Rust) built locally; PACo's workflow and gates.

**Spec:** `PACo/docs/superpowers/specs/2026-12-03-step1-windows-design.md` (step 1), within `PACo/docs/superpowers/specs/2026-12-01-adaptive-workflow-design.md`.

## Global Constraints

- One window length per line, the same at every xmid; the step 1 receiver; the shot range per xmid (spec, the user's decisions).
- The ladder: 5, 7, 9, 11, 13, 15, 17, 21, 25, 33, 41, 47 receivers, up to half the line's receivers.
- A clear image: the slowest ridge continuous at every frequency and rising into its lobe at the low ones; nothing rewarded for sharpness, depth or settings; no length ranked by a picked M0.
- The yardstick's reading shares no logic with the workflow's reader.
- Bars (starting values, only tightened): the chosen length's error at most 1.2 times the best single length's on 90 % of lines; the chosen shot range's error at most 1.2 times the best range's at that length at 90 % of xmids.
- The model only where code misses a bar, only if it scores clearly better, its token cost told to the user before it runs.
- Generic: no rule or threshold set by looking at P2 or at a line's truth; the truth scores, never tunes.
- The yardstick within about 12 hours on 12 cores, or its xmids sampled evenly (every second, then every fourth), the sampling said in its results.
- Nothing written into `PAC/data`; P2 runs go to a run folder outside it.
- PAC's hand pages unchanged; M0 only.
- Commits local on `agent/workflow`, no co-author line; `UV_NO_SYNC=1` and `--no-sync` always; PAC and PACo commits after their fast suites by hand, with `SKIP=fast-tests`; tests' `--basetemp` under `~/tmp`, cleaned after.
- Inline, no subagents; reviews by me, said weaker than a fresh reviewer's, one offered with its cost.

## Review Focus

1. A line too short for most of the ladder (half its receivers under 9, say): the choice takes the lengths there are, and the yardstick the same ones.
2. A window with no shot left in its range, or a passive line with no shot at all: no image, scored as an error of 1, never a crash; passive lines take only the length; passive-active ones their shot distances too (the user, 2026-12-04).
3. An image with no energy above the noise anywhere (a dead or drowned window): the reader returns no ridge and calls it unclean; the yardstick scores it 1.
4. A fault or channel line whose two sides want different lengths: one length is still chosen, the bar reported per line, the compromise visible in the results.
5. A true M0 missing at some frequencies under a window (NaN): the yardstick's share counts only the frequencies where the truth exists.

---

### Task 1: The widened variation

**Files:**
- Modify: `sigpipe/src/sigpipe/synthetic/grounds.py` (`draw_variation`, `Variation`, the bounds at 32-40)
- Test: `sigpipe/tests/synthetic_lines/test_synthetic_grounds.py`

**Interfaces:**
- Produces: `draw_variation(n_layers, span_m, rng) -> Variation` drawing first a strength `s` uniform in [0, 1]; the deeper layers (the last `max(1, ceil((n_layers - 1) / 2))` above the half-space) get the thickness bound `exp(log 1.5 + s·log 2)` (1.5 to 3) and the velocity bound `exp(log 1.25 + s·log 1.28)` (1.25 to 1.6); the shallow layers and the half-space keep 1.5 and 1.25. `Variation.strength: float` records `s`.

- [ ] **Step 1: Write the failing tests**
  - `test_the_deeper_layers_vary_within_their_drawn_bound`: over 400 draws of 2 to 8 layers, each deeper layer's thickness factor within `exp(±log(bound_t(s)))` and velocity factor within `exp(±log(bound_v(s)))` along the span; each shallow layer's within today's 1.5 and 1.25.
  - `test_the_strength_spans_gentle_to_strong`: over the 400 draws, `strength` reaches below 0.1 and above 0.9, and some deeper layer's thickness factor exceeds 2.5 or falls under 1/2.5.
- [ ] **Step 2: Run them** (`uv run --no-sync pytest tests/synthetic_lines/test_synthetic_grounds.py -k "deeper or strength"`) → FAIL (no `strength`).
- [ ] **Step 3: Implement it**, the strength drawn before the curves so the rest of the draws follow it.
- [ ] **Step 4: Run them** → PASS; the library's pinned tests fail as expected (Task 2 re-pins them).
- [ ] **Step 5: Commit** with Task 2 (the library cannot be left unpinned).

### Task 2: The library redrawn, its change along a line measured

**Files:**
- Modify: `sigpipe/src/sigpipe/synthetic/scoring.py` (add `m0_change`), `sigpipe/src/sigpipe/synthetic/library.py` (docs, figures), the pinned values in `sigpipe/tests/synthetic_lines/test_synthetic_library.py` and any test that pins a library draw
- Create: `sigpipe/scripts/library_change.py` (the report)

**Interfaces:**
- Produces: `m0_change(truth: Truth, receiver_x: np.ndarray, window: int, frequency_hz: float = 15.0) -> float`: the largest over the smallest true M0 at `frequency_hz` under windows of `window` receivers stepping one receiver along the line (NaN where M0 is missing everywhere).

- [ ] **Step 1: Write the failing test** `test_m0_change_is_the_spread_of_the_true_m0_under_the_windows`: on a line made unvaried (`variation=None`, fault-free) it is 1 to 1e-9; on a fault line, the ratio of the two sides' M0 at 15 Hz under windows clear of the fault.
- [ ] **Step 2: Run it** → FAIL (no `m0_change`).
- [ ] **Step 3: Implement `m0_change`** from `Truth.m0_under`.
- [ ] **Step 4: Re-pin the library:** the fingerprint, the smoke set, the line-cost guard and every pinned draw, each new value checked to follow from Task 1 and not from a bug (the unvaried lines unchanged where their draws are; the smoke set's coverage kept). Run sigpipe's full suite → PASS.
- [ ] **Step 5: The report:** `scripts/library_change.py OUT` writes the 260 lines' `m0_change` at 15 Hz (the sheets' window length) and its quartiles, P2's change beside them (from its picked M0 in `PAC/data/output/active_p2/20261201-123632-f14a`, read only). Expected: the range from about 1.1× to 3× or more, P2's 2× inside it. The range is not changed to move the result; a miss is reported to the user.
- [ ] **Step 6: The sheets:** `scripts/synthetic_sheet.py` on the validation set again, and the validation page (https://claude.ai/artifact/DEuBRDLuKZyjTsksH9hSMh) updated with the new sheets and the report's figures, read before it is republished.
- [ ] **Step 7: Commit** Tasks 1 and 2 together.

### Task 3: The clean twin

**Files:**
- Modify: `sigpipe/src/sigpipe/synthetic/lines.py` (`LineSpec.clean`, `make_line`)
- Test: `sigpipe/tests/synthetic_lines/test_synthetic_lines.py`

**Interfaces:**
- Produces: `LineSpec.clean: bool = False`; `clean_twin(spec: LineSpec) -> LineSpec` (`replace(spec, clean=True)`). A clean line draws every value its line draws, in the same order, and leaves out the white noise, the bursts, the spikes, the traffic, the bad traces and the trigger errors; a passive line keeps its noise field, which is its signal.

- [ ] **Step 1: Write the failing tests**
  - `test_a_clean_twin_has_its_lines_ground_and_shots`: on two smoke lines (one active, one passive), the twin's truth ground, shots' x and receivers equal the line's.
  - `test_a_clean_twin_holds_only_its_waves`: an active twin's records equal the sum of its truth's parts (surface and body) to 1e-9 of the peak; a passive twin's records hold no spike or burst (their samples equal the field's).
- [ ] **Step 2: Run them** → FAIL (no `clean`).
- [ ] **Step 3: Implement it** with the draws made and then dropped, so the twin's later draws are its line's.
- [ ] **Step 4: Run** the lines' tests and the library's → PASS (no pinned value moves).
- [ ] **Step 5: Commit.**

### Task 4: A window's image at given settings

**Files:**
- Create: `sigpipe/src/sigpipe/masw/images.py`
- Modify: `sigpipe/src/sigpipe/masw/windows/models.py` (`MASWWindow.distance_min`, `.distance_max`), `sigpipe/src/sigpipe/masw/windows/building.py` (`with_shot_range`)
- Test: `sigpipe/tests/masw/test_window_images.py`

**Interfaces:**
- Produces:
  - `with_shot_range(window: MASWWindow, profile: Profile, distance_min: float | None, distance_max: float | None) -> MASWWindow`: the window with the shots `build_windows` would keep at those bounds, the bounds recorded on it.
  - `WindowImage` (frozen): `fs`, `vs`, `values` (frequencies × velocities), `traces: int`, `noise_floor: float` (2/√traces, the sheets' level).
  - `window_image(records: Mapping[str, np.ndarray], receiver_x: np.ndarray, window: MASWWindow, sampling_hz: float, band: tuple[float, float], velocities: tuple[float, float, int], stacking: Literal["linear", "phase_weighted"] = "linear") -> WindowImage | None`: each shot's `phase_shift` over the window's traces off the source, stacked linearly (the mean) or phase-weighted, as PAC stacks; None where the window keeps no shot. A passive window's image is made from its virtual shot, the correlations of its receivers with the first as `scripts/synthetic_sheet.py`'s `virtual_shot` makes them, moved into this module and imported by the sheet script.

- [ ] **Step 1: Write the failing tests**
  - `test_a_window_keeps_the_shots_in_its_own_range`: `with_shot_range` keeps exactly the shots whose distance from xmid is inside its bounds, records them, and equals `build_windows`' window at the same line-wide bounds.
  - `test_the_image_of_one_mode_peaks_on_its_velocity`: a synthetic gather of one plane mode at 200 m/s gives a ridge at 200 m/s within one velocity step at every frequency of the band, by either stacking.
  - `test_a_window_with_no_shot_has_no_image`: None.
- [ ] **Step 2: Run them** → FAIL.
- [ ] **Step 3: Implement them**, reusing PAC's own stacking where sigpipe has it.
- [ ] **Step 4: Run** `tests/masw` → PASS.
- [ ] **Step 5: Commit.**

### Task 5: The yardstick's reading

**Files:**
- Modify: `sigpipe/src/sigpipe/synthetic/scoring.py` (add `ridge_error`)
- Test: `sigpipe/tests/synthetic_lines/test_synthetic_scoring.py`

**Interfaces:**
- Consumes: `WindowImage` (Task 4).
- Produces: `ridge_error(image: WindowImage | None, true_vs: np.ndarray, fs: np.ndarray) -> float`: at each frequency of `fs` where `true_vs` is finite, the slowest local maximum along velocity above `image.noise_floor` (the image read at that frequency, nothing tracked across frequencies); the share of those frequencies where it lies within 5 % of the truth, and 1 minus it returned: 1 for no image, NaN where the truth has no finite frequency.

- [ ] **Step 1: Write the failing tests**
  - `test_a_ridge_on_the_truth_scores_0`, `test_a_slower_ridge_above_the_noise_scores_against_it` (a slower ridge above the floor at half the band: 0.5), `test_a_slower_ridge_under_the_noise_is_not_read` (0), `test_no_image_scores_1`, `test_frequencies_without_a_true_m0_are_left_out` (NaN truth at a third of the band: the share over the rest).
- [ ] **Step 2: Run them** → FAIL.
- [ ] **Step 3: Implement it.**
- [ ] **Step 4: Run them** → PASS.
- [ ] **Step 5: Commit.**

### Task 6: The image reader and the line's length

**Files:**
- Create: `sigpipe/src/sigpipe/masw/reading.py`
- Test: `sigpipe/tests/masw/test_reading.py`

**Interfaces:**
- Consumes: `WindowImage` (Task 4).
- Produces:
  - `RidgeReading` (frozen): `fs`, `vs` (the ridge, NaN where none), `covered: float` (the band's share it holds), `jumps: int` (big jumps), `rises: bool` (into a low-frequency lobe), `clean: bool`.
  - `read_ridge(image: WindowImage | None) -> RidgeReading`: the slowest ridge above the noise floor, followed from the lowest frequency with energy upward, each step the nearest maximum to the last; a big jump a change the neighbouring frequencies do not share (the user's "big bump"), a small smooth bump kept. `clean` when it covers most of the band, has no big jump and rises into its lobe; the shares are module constants, set once and generic.
  - `choose_line_length(readings: Mapping[int, Sequence[RidgeReading]]) -> int`: the length clean at the most xmids; on a tie, the one whose ridges change least between neighbouring xmids (median relative change); then the shorter.

- [ ] **Step 1: Write the failing tests** on built images (Gaussian ridges on known curves, noise of a known floor): `test_a_continuous_ridge_rising_into_its_lobe_is_clean`, `test_a_ridge_that_leaps_onto_a_brighter_blob_and_back_is_not_clean`, `test_a_small_smooth_bump_stays_clean`, `test_the_slowest_ridge_is_read_not_the_brightest`, `test_an_image_without_energy_reads_no_ridge` (unclean), `test_the_length_clean_at_most_xmids_is_chosen`, `test_a_tie_goes_to_the_most_consistent_length`.
- [ ] **Step 2: Run them** → FAIL.
- [ ] **Step 3: Implement them.**
- [ ] **Step 4: Run them** → PASS; ruff and pyright clean.
- [ ] **Step 5: Commit.**

### Task 7: The shot range per xmid

**Files:**
- Modify: `sigpipe/src/sigpipe/masw/reading.py`
- Test: `sigpipe/tests/masw/test_reading.py`

**Interfaces:**
- Consumes: `RidgeReading` (Task 6); G1's signal-to-noise by offset as sigpipe measures it (`sigpipe.masw.quality`).
- Produces: `nearest_shot(reading: RidgeReading) -> float | None` (half the longest wavelength the ridge resolves, today's rule kept; None without a ridge); `farthest_shot(snr_db_by_offset: Mapping[float, float], threshold_db: float) -> float | None` (the farthest offset whose traces' median SNR stays above the threshold, G1's reach rule).

- [ ] **Step 1: Write the failing tests** `test_the_nearest_shot_is_half_the_longest_wavelength_read`, `test_the_farthest_shot_is_where_the_signal_falls_under_the_threshold`, `test_without_a_ridge_no_nearest_shot_is_asked`.
- [ ] **Step 2: Run them** → FAIL. **Step 3: Implement them.** **Step 4: Run them** → PASS.
- [ ] **Step 5: Commit.**

### Task 8: The yardstick and the code's scores on the library

**Files:**
- Create: `sigpipe/src/sigpipe/synthetic/yardstick.py`, `sigpipe/scripts/yardstick.py`
- Test: `sigpipe/tests/synthetic_lines/test_yardstick.py`

**Interfaces:**
- Consumes: Tasks 3 to 7.
- Produces:
  - `LineYardstick` (frozen): `spec`, `lengths`, `errors: dict[int, list[float]]` (each length's `ridge_error` at each xmid, every shot off the window out to the line's reach), `best_length`, `ranges: list[ShotChoice]` (each xmid's best nearest and farthest shot and stacking at the best length, and its error), `sampled: int` (1, 2 or 4).
  - `yardstick(spec: LineSpec, sample: int = 1) -> LineYardstick`.
  - `CodeScore` (frozen): `length`, `length_ratio` (scoring.length_ratio over the mean errors), `range_ratios: list[float]` (each xmid's chosen range's error over its best's).
  - `code_score(spec: LineSpec, yardstick: LineYardstick) -> CodeScore`: the length `choose_line_length` takes from the readings at every xmid (the yardstick's images at each length), then each xmid's `nearest_shot` and `farthest_shot`, scored on the yardstick's images.
- [ ] **Step 1: Write the failing tests** on one light smoke line: `test_the_best_length_is_the_least_mean_error`, `test_a_short_line_takes_only_the_lengths_it_has`, `test_a_passive_line_has_no_shot_range`, `test_the_best_score_is_1`, `test_the_clean_twin_is_scored_too` (its own yardstick).
- [ ] **Step 2: Run them** → FAIL. **Step 3: Implement them.** **Step 4: Run them** → PASS.
- [ ] **Step 5: Measure the cost** on four lines of different weights, and choose `sample` so the library and its twins fit about 12 hours on 12 cores.
- [ ] **Step 6: Run the library:** `scripts/yardstick.py OUT --sample N` (four lines at a time, the results a JSON a line under OUT, in the plan's workspace), then the summary: the share of lines meeting the length bar, the share of xmids meeting the range bar, on the library and the twins, and the lines that miss.
- [ ] **Step 7: Commit;** the bars' result to the ledger and to the user (a push).

### Task 9 (only if code misses a bar): the model's choice

Moved to step 8 (the user, 2026-12-04): code misses the bar (82 % of lines within it, against 90 %); the model's eye is measured there, on the final images and inside the agent. Nothing was spent.

- [ ] **Step 1:** Tell the user the miss, the sample (lines and xmids) and the estimated tokens; wait for their go.
- [ ] **Step 2:** On the sample, the model shown code's three best lengths' images at six xmids together (the autonomous mode's eye, `paco.llm`), chooses one; scored like code.
- [ ] **Step 3:** Kept only if clearly better than code (the bar met where code missed it); else code stays and the shortfall is reported. Ledger and TASKS.md either way.

### Task 10: PACo's windows: the length from the images, the shot range per window

**Files:**
- Modify: `PACo/src/paco/qc/line.py` (`_process`: the composite branch at 204-217 and `choose_length` at 224 replaced), `PACo/src/paco/qc/coherence.py` (`choose_length` judged by `read_ridge` and `choose_line_length` on its trial images, no trial pick), `PACo/src/paco/qc/used.py` (the length's note)
- Test: `PACo/tests/qc/` (the coherence and line tests)

**Interfaces:**
- Consumes: `read_ridge`, `choose_line_length`, `nearest_shot`, `farthest_shot`, `with_shot_range` (Tasks 4, 6, 7).
- Produces: `choose_length(...) -> LengthChoice` with the same arguments, every window of the line imaged at each ladder length, not a sample of trial windows, and judged by the reader (the note: each length's clean xmids); every line, active or passive, given one length, the step 1 receiver; each window's shot range set from its own reading and G1's reach, written in the run's windows (run.json) by `with_shot_range`.

- [ ] **Step 1: Write the failing tests:** `test_the_length_is_the_one_clean_at_most_xmids` (fake images at every xmid), `test_no_pick_is_made_to_choose_a_length` (G3 and picking never called), `test_an_active_line_gets_one_length_too` (no composite), `test_each_window_keeps_its_own_shot_range` (run.json's windows hold their bounds and only their shots).
- [ ] **Step 2: Run them** → FAIL. **Step 3: Implement them.** **Step 4: Run** PACo's fast suite → PASS.
- [ ] **Step 5: Commit** (PACo).

### Task 11: G2 reviewed

**Files:**
- Modify: `PACo/src/paco/qc/g2_image.py`, `PACo/src/paco/qc/line_loop.py`
- Test: `PACo/tests/qc/`

- [ ] **Step 1: Write the failing tests:** `test_competing_ridges_are_a_note_only`, `test_an_ask_for_another_length_is_a_note`, `test_g2_asks_a_windows_own_shot_range_or_the_lines_grid`, `test_the_line_loop_tries_no_length`.
- [ ] **Step 2: Run them** → FAIL. **Step 3: Implement them**, each kept check's threshold checked on the yardstick's library images. **Step 4: Run** PACo's fast suite → PASS.
- [ ] **Step 5: Commit** (PACo).

### Task 12: The composite and the trial ladder's picks removed

**Files:**
- Delete: `PACo/src/paco/qc/composite.py`, `sigpipe/src/sigpipe/masw/composite/`
- Modify: their importers (`PACo/src/paco/qc/config.py`, `sigpipe/src/sigpipe/masw/modes.py`, `PAC/src/masw/io/quality/files.py`, `PAC/src/masw/io/quality/done.py`), the trial pick's parts of `coherence.py`, their tests
- Test: the three repos' suites

- [ ] **Step 1: Write the failing test** `test_an_old_composite_run_shows_as_a_plain_run` (PAC: a run folder with a composite file reads as its windows alone).
- [ ] **Step 2: Run it** → FAIL (the composite's reader).
- [ ] **Step 3: Remove them;** no name of the composite or of the trial pick left in code, tests or user-facing docs of the three repos (`grep -rn`).
- [ ] **Step 4:** sigpipe's full suite, PAC's suite, PACo's fast suite → PASS; ruff and pyright clean.
- [ ] **Step 5: Commit** (each repo).

### Task 13: The final check on P2

- [ ] **Step 1:** active_p2 and passive_p2 run once through PACo's workflow into run folders outside `PAC/data`.
- [ ] **Step 2:** The report: each line's chosen length and why (the clean trial windows by length), the shot ranges along it, the images at a few xmids beside the original run's; nothing tuned to them.
- [ ] **Step 3:** Ledger, TASKS.md, the user told (a push).

### Task 14: The installs and dependencies (the user's request): not in step 1, after the work is finished and merged into main

The user (2026-12-03): "to verify after we finish and replace the master". Kept here as the record of what it holds; it runs once the branch has replaced main.


- [ ] **Step 1:** The user's call: where the core's wheels live (PyPI, or the index declared by each project).
- [ ] **Step 2:** sigpipe, PAC, PACo, santiludo and silex (cloned) declare the core as it then comes, their extras made the same across them, optional only where there is a reason (a heavy or rare dependency), each reason in a comment.
- [ ] **Step 3:** Each of the repos the user named (sigpipe, PAC, PACo, santiludo, silex, synthetics and seismic-hydro-ml, under `/home/josty/Documents/Work/code/`) installed fresh in its own venv under `~/tmp`, its tests run with the new core; the venvs removed.
- [ ] **Step 4:** Commit each repo; the user told what to push.

## Order

Tasks 1 and 2 (one commit), 3, 4, 5, 6, 7, 8, then 9 only if needed, 10, 11, 12 and 13. Task 14 after the merge into main.
