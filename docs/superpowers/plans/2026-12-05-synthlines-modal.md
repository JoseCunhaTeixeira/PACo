# synthlines, phase 1: the modal generator — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A new repository, synthlines, that models a seismic line from a YAML file (`synthlines make line.yaml out/`) or from Python, on sigpipe's objects, with PACo's modal generator rewritten on them; PACo's library, scoring and yardstick ported onto it, and PACo's generator deleted.

**Architecture:** synthlines' layers, after sigpipe's, each importing only those below it: `grounds` (a ground's column under any x as sigpipe's `VelocityModel`, four kinds) < `algorithms` (the physics ported from `paco.synthetic`: modes along a path, drawing grounds, the modal shot, the passive field and the vehicle, noise and bad traces) < `transformers` (modellers: Acquisitions to Streams; perturbations: Streams to Streams) < `config` (the file's models on sigpipe's `Model`) < `lines` (a line made from its file: the composition and its seeds) < `dataio` (a run on disk: PAC's profile and its truth) < `cli`. sigpipe gains the modes of a `VelocityModel` with its own Vp and density, several at once, and group velocities.

**Tech Stack:** Python 3.14, uv, numpy, scipy, obspy, h5py, pyyaml, pydantic through sigpipe's `Model`, sigpipe (editable path) and the local sigpipe-core 0.2.0; pytest, ruff, pyright.

**Spec:** `PACo/docs/superpowers/specs/2026-12-04-synthlines-design.md`, phase 1 ("The modal generator"). Phases 2 (SPECFEM2D) and 3 (the app) get their own plans.

## Global Constraints

- synthlines at `/home/josty/Documents/Work/code/synthlines`; Python `>=3.14,<3.15`, MIT; uv always with `--no-sync` (or `UV_NO_SYNC=1`); commits local, no remote; `main` holds the first commit, the work goes on `agent/workflow` as in the other repos.
- synthlines depends on sigpipe by an editable path, with the local sigpipe-core 0.2.0; PACo depends on synthlines the same way. sigpipe imports neither; synthlines imports neither PACo nor PAC and names no workflow (assistant, agent, QC, gate, workflow, PAC, PACo).
- One kind of data class: sigpipe's `Model`, and sigpipe's objects wherever they exist (`VelocityModel`, `VelocityGrid`, `VelocityModelsSection`, `Stream`, `LinearAcquisition`, `Coordinate`, `TraceArrivals`, `DispersionCurvesSection`). No dataclass, NamedTuple or other pydantic base.
- A file and its seed give the same records bit for bit. A drawn ground takes today's draws from its seed (the line's unless given) in today's order; every other random part draws from its own stream, `np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(Draw.<part>, ...)))`.
- The physics is ported, not changed: the truth (columns, M0 along a path, onsets) equal to the old code's to the solver's precision; clean records within the tolerance each test states, given the reference's drawn values; drawn values the same statistics.
- The library's 260 lines keep their values; `paco.synthetic` keeps the library, the scoring and the yardstick; its generator modules and their tests leave PACo once ported.
- pyright 0 errors and ruff clean in synthlines, sigpipe and PACo; numbers grouped by thousands; tests' `--basetemp` under `~/tmp`, removed after; long runs detached.
- Commits without a Co-Authored-By line; PACo's with `UV_NO_SYNC=1 SKIP=fast-tests` after its suite ran by hand.

## Review Focus

1. **A value without its place:** one of `LineSpec`'s 23 options, or a library value, not reaching the physics as before (a default standing in for a given value, a unit changed).
2. **A draw moved:** a drawn ground drawn after another draw, or two random parts sharing a stream, so that the library's grounds change or one option's draws move another's.
3. **The modes' cache:** keyed by a column's position or std (every point of a line a miss) or by less than its four layer columns (wrong curves).
4. **Float32 records:** a level, a sum or a perturbation computed in float32 where the old code used float64, beyond the stated tolerance.
5. **A profile PAC cannot read:** file names, positions or the truth folder that sigpipe's `load_profile` refuses or reads otherwise.

---

### Task 1: The repository

**Files:**
- Create: `synthlines/{pyproject.toml,README.md,LICENSE,.gitignore,.pre-commit-config.yaml}`, `synthlines/src/synthlines/{__init__.py,grounds/__init__.py,algorithms/__init__.py,transformers/__init__.py,config.py,lines.py,dataio/__init__.py,cli.py}`
- Test: `synthlines/tests/test_homogeneity.py`

**Interfaces:**
- Produces: the package and its layers, `LAYERS = ("grounds", "algorithms", "transformers", "config", "lines", "dataio", "cli")`.

- [ ] **Step 1:** `git init -b main`; LICENSE (MIT, as sigpipe's); pyproject (name `synthlines`, version `0.1.0`, deps numpy, scipy, obspy, h5py, pydantic>=2.13.5, pyyaml, matplotlib, sigpipe; `[tool.uv.sources] sigpipe = { path = "../sigpipe", editable = true }`; script `synthlines = "synthlines.cli:main"`; dev group pytest, pytest-xdist, ruff, pyright, pre-commit; ruff and pyright settings as sigpipe's); README (what it models, install, a first line); `.gitignore`; `/.superpowers/` in `.git/info/exclude`. First commit on `main`, then `git switch -c agent/workflow`.
- [ ] **Step 2:** the venv: `uv venv --python 3.14`, then `uv pip install -e ../sigpipe ../sigpipe/core -e .` and the dev tools (`PATH="$HOME/.cargo/bin:$PATH"` for the core).
- [ ] **Step 3: failing tests** `test_layers_import_only_below` (each module imports synthlines' layers below its own only), `test_no_word_of_a_workflow` (sigpipe's two regexes over `src`), `test_the_core_is_the_local_build` (`threads` in `sigpipe_core.mode_curves.__text_signature__`).
- [ ] **Step 4:** the empty layers. Run `uv run --no-sync pytest tests -q -p no:cacheprovider --basetemp ~/tmp/sl-bt`. Expected: 3 passed; ruff and pyright 0.
- [ ] **Step 5:** commit "synthlines: the repository and its layers".

### Task 2: The old generator's references

**Files:**
- Create: `~/tmp/synthlines/references.py` (run in PACo's venv, not committed); `synthlines/tests/data/references/{specs.json,<name>.npz,README.md}`; `~/tmp/synthlines/{library.json,library_truth.json}`; `~/tmp/synthlines/yardstick-old/` (step 1's yardstick on a sample, detached)

**Interfaces:**
- Produces: for six specs, `specs.json` (each spec's values and what the old code drew: end shots' x, shot times, bad traces' parameters, the records that hear traffic) and `<name>.npz`: each receiver's column (thickness, vs, vp, rho), M0 under three spans at 10 frequencies, the clean twin's records and each shot's surface windows and onsets; the noisy records' statistics (noise RMS over the level, count of bursts and spikes). `library.json`: the 260 specs' values; `library_truth.json`: each line's columns under its receivers and M0 at 15 Hz under its sheets' windows (scripts/library_change.py's measure).

- [ ] **Step 1:** the six specs, short (24 receivers, under 2 s, 500 Hz; the passive one 20 s at 250 Hz): `varying` (active at receivers, shots every 4, water table 3 m, M0 and M1, every body wave and the air wave, the four bad traces, trigger 2–10 ms, bursts, spikes, traffic), `fault` (between receivers, shots every 3, banded noise), `channel` (end shots only, white noise), `unchanged` (passive-active), `passive` (a field of 50 sources over 60° about the axis), `clean` (the `varying` spec's twin).
- [ ] **Step 2:** run the script; check every file loads and the folder stays under 5 MB.
- [ ] **Step 3:** launch step 1's yardstick on a sample of the library with the old code, detached (`scripts/yardstick.py ~/tmp/synthlines/yardstick-old --sample 24 --workers 4`): the baseline Task 13 compares with.
- [ ] **Step 4:** commit "The old generator's references" with the README naming PACo's commit.

### Task 3: sigpipe, a VelocityModel's own modes

**Files:**
- Modify: `sigpipe/src/sigpipe/algorithms/inversion/rayleigh/seismic/forward.py`, `sigpipe/src/sigpipe/algorithms/inversion/registry.py`
- Test: `sigpipe/tests/algorithms/test_model_modes.py`

**Interfaces:**
- Produces: `model_modes(model: VelocityModel, fs: np.ndarray, modes: int, *, threads: int = 1) -> np.ndarray` (modes × frequencies, m/s; the model's own Vp and density; NaN where a mode is missing and at or above the half-space's Vs) and `group_velocities(c: np.ndarray, fs: np.ndarray) -> np.ndarray` (U = c / (1 − (f/c) dc/df), dc/df by `np.gradient` along the last axis). The Rayleigh forward of a VelocityModel takes `Vp_Vs_ratio=None` for the model's own Vp and density; its default stays 1.77 and its results unchanged.

- [ ] **Step 1: failing tests** `test_a_models_own_modes_are_the_cores_count` (equal to `1_000 * sigpipe_core.mode_curves(1/fs, ...)` on a three-layer model whose Vp and density follow no ratio), `test_a_root_at_the_half_spaces_vs_is_no_mode`, `test_group_velocities_of_a_flat_curve_are_its_phase_velocities`, `test_group_velocities_follow_their_definition`, `test_the_rayleigh_forward_takes_a_models_own_vp_and_density`.
- [ ] **Step 2:** run them. Expected: ImportError / failures.
- [ ] **Step 3:** implement. **Step 4:** the new tests and `tests/algorithms tests/transformers` pass; pyright 0; the homogeneity test passes.
- [ ] **Step 5:** commit in sigpipe "A VelocityModel's own modes, several at once, and group velocities".

### Task 4: Grounds

**Files:**
- Create: `synthlines/src/synthlines/grounds/{columns.py,kinds.py,grid.py}`
- Test: `synthlines/tests/grounds/{test_columns.py,test_kinds.py,test_grid.py}`

**Interfaces:**
- Produces: `column(thickness, vs, vp, rho, x=0.0) -> VelocityModel` (at least two layers, the same lengths, positive values, Vp above Vs·√2; vs_s_std zeros, position (x, 0, 0)); `layers(model) -> tuple[tuple[float, ...], ...]` (thickness, vs, vp, rho: the key of a column's physics); `water_table(model, depth_m) -> VelocityModel`; `HALF_SPACE_M`, `WATER_VP`, `MIN_LINE_M`. `Ground` (a Protocol: `column(x: float) -> VelocityModel`); `Layers(Model)` (one column everywhere), `GridGround(Model)` (`grid: VelocityGrid` with vp and rho; a column: the nearest grid column's cells from its ground to its floor, equal neighbours merged, the last cell the half-space), `SectionGround(Model)` (`section: VelocityModelsSection`; the nearest model's layers), `LineGround(Model)` (the drawn kind, ported: `kind`, `left`, `right`, `x0`, `x1`, `water_table_m`, `variation`), `Variation(Model)`, `Lateral(StrEnum)`; `to_grid(ground, positions, dz, depth_m) -> VelocityGrid`, `save_grid(grid, path)`, `load_grid(path) -> VelocityGrid` (HDF5: positions, elevations, vs, vp, rho, ground, floor).

- [ ] **Step 1: failing tests:** `paco/tests/synthetic/test_synthetic_grounds.py`'s tests of Ground, water tables, Variation and LineGround, ported (a Ground is a column); and `test_layers_are_one_column_everywhere`, `test_a_grid_grounds_column_is_its_nearest_columns_cells`, `test_a_section_grounds_column_is_its_nearest_models`, `test_a_ground_on_a_grid_samples_its_columns`, `test_a_grid_reads_back_as_written`.
- [ ] **Step 2:** run, failing. **Step 3:** implement (LineGround's arithmetic as the old `at`). **Step 4:** pass; ruff, pyright 0. **Step 5:** commit "Grounds: columns and the four kinds".

### Task 5: Modes

**Files:**
- Create: `synthlines/src/synthlines/algorithms/modes.py`
- Test: `synthlines/tests/algorithms/test_modes.py`

**Interfaces:**
- Consumes: `model_modes`, `group_velocities` (Task 3); `layers`, `Ground` (Task 4).
- Produces: `GRID`, `THREADS`, `phase_velocities(column, mode, fs)`, `group_velocities(column, mode, fs)`, `cache_info()`, `cache_clear()`, `SlownessAlong`, `lattice`, `change_span`, `slowness_along`, `group_slowness_along`, `path_slowness(ground, first_x, last_x, mode, fs, step_m)`: the old module's, on columns; the cache keyed by `layers(column)` and the frequencies' digest.

- [ ] **Step 1: failing tests:** `test_synthetic_modes.py` ported, and `test_a_columns_position_does_not_miss_the_cache`.
- [ ] **Step 2–4:** fail, implement, pass. **Step 5:** commit "Modes along a line".

### Task 6: Drawing grounds

**Files:**
- Create: `synthlines/src/synthlines/algorithms/drawing.py`
- Test: `synthlines/tests/algorithms/test_drawing.py`

**Interfaces:**
- Produces: `Family(StrEnum)`, `draw_ground(family, rng, n_layers=None) -> VelocityModel`, `draw_variation(...) -> Variation`, `draw_line_ground(family, lateral, span_m, rng, *, water_table_m=None, step_m=1.0) -> LineGround`: the old draws, in the old order.

- [ ] **Step 1: failing tests:** the drawing tests of `test_synthetic_grounds.py` ported (and its `crowded_grounds.json`), and `test_the_references_grounds_are_drawn_again` (each reference spec's columns at its receivers equal to the reference's, float for float).
- [ ] **Step 2–4.** **Step 5:** commit "Drawn grounds, as the old generator drew them".

### Task 7: The modal shot

**Files:**
- Create: `synthlines/src/synthlines/algorithms/shots.py`
- Test: `synthlines/tests/algorithms/test_shots.py`

**Interfaces:**
- Produces: `Wavelet(Model)`, `ShotContent(Model)`, `ShotTruth(Model)` (surface_window, arrivals by name, surface, body: float64 arrays), `synthesize_shot(ground, source_x, receiver_x, sampling_hz, duration_s, wavelet, content, shot_time_s=0.0, *, reach_m=None, step_m=1.0) -> tuple[np.ndarray, ShotTruth]`, `AIR_VELOCITY`, `Q_REFERENCE_HZ`, `shifted_frequencies`, `attenuated_velocities`, `attenuated_phase_velocities`, `wavenumbers`, `green`, `mode_weights`: the old module's.

- [ ] **Step 1: failing tests:** `test_synthetic_shots.py` ported, and `test_the_references_clean_shots_are_made_again` (the reference's shot positions and times: each trace within 1e-6 of the gather's peak of the reference's, its windows and onsets equal).
- [ ] **Step 2–4.** **Step 5:** commit "The modal shot".

### Task 8: Noise and the passive field

**Files:**
- Create: `synthlines/src/synthlines/algorithms/{noise.py,passive.py}`
- Test: `synthlines/tests/algorithms/{test_noise.py,test_passive.py}`

**Interfaces:**
- Produces: `add_white`, `add_bursts`, `dead`, `clipped`, `reversed_polarity`, `ringing`; `NoiseField(Model)`, `M1_STRENGTH`, `synthesize_passive(ground, receiver_x, sampling_hz, duration_s, field, rng, *, q, step_m=1.0)`, `synthesize_vehicle(...)`: the old modules'.

- [ ] **Step 1: failing tests:** `test_synthetic_noise.py` and `test_synthetic_passive.py` ported.
- [ ] **Step 2–4.** **Step 5:** commit "Noise, bad traces and the passive field".

### Task 9: Modellers and perturbations

**Files:**
- Create: `synthlines/src/synthlines/transformers/{modelling.py,perturbing.py}`
- Test: `synthlines/tests/transformers/test_transformers.py`

**Interfaces:**
- Consumes: Tasks 4–8; sigpipe's `Transformer`, `Stream`, `LinearAcquisition`, `TraceArrivals`, `Arrival`.
- Produces: `Draw(IntEnum)` (`SHOTS`, `BAD_TRACES`, `TRAFFIC`, `FIELD`, `NOISE`, `BURSTS`, `SPIKES`) and `generator(seed, *key) -> np.random.Generator`; modellers `ModalShots` (ground, sampling_hz, duration_s, wavelet, content, shot_times_s, reach_m, step_m; Acquisitions → Streams whose arrivals are the onsets; `shots(acquisitions) -> list[tuple[Stream, ShotTruth]]` keeps the truth) and `PassiveRecords` (ground, sampling_hz, duration_s, field, q, step_m, seed); perturbations `WhiteNoise` (snr_db, band_hz, levels, seed, key), `Bursts`, `Spikes`, `Traffic` (ground, strength, levels, records heard, q, step_m, seed), `BadTraces` (kinds by receiver, seed: their parameters drawn once, the same in every record). Each perturbation draws stream i from `generator(seed, *key, i)`, works in float64 and returns float32 Streams.

- [ ] **Step 1: failing tests:** `test_modal_shots_are_the_shots_algorithm_as_streams`, `test_a_streams_arrivals_are_its_shots_onsets`, `test_a_perturbation_draws_each_record_from_its_own_stream`, `test_bad_traces_are_the_same_in_every_record`, `test_two_perturbations_draw_independently` (more bursts leave the white noise as it was), `test_passive_records_are_the_field_as_a_stream`.
- [ ] **Step 2–4.** **Step 5:** commit "Modellers and perturbations".

### Task 10: The file and a line

**Files:**
- Modify: `synthlines/src/synthlines/{config.py,lines.py}`
- Test: `synthlines/tests/test_config.py`, `synthlines/tests/test_lines.py`

**Interfaces:**
- Produces: the file's models, every key with a default but the ground and unknown keys refused: `LineFile` with `ground` (a union tagged by `kind`: `layers`, `grid` (a file), `section` (a file), `drawn` (family, lateral, water_table_m, seed)), `mode`, `receivers` (count, spacing_m), `shots` (every, between, positions_m), `record` (duration_s, sampling_hz), `source` (wavelet, content), `field`, `noise` (snr_db, band_hz, bursts, spikes, traffic, bad_traces, trigger_error_s, clean, draw), `generator` (`modal`; `specfem2d` refused until phase 2), `seed`; `read_line_file(path) -> LineFile` (YAML, its errors explained with sigpipe's `explain_errors`); `clean_twin(file) -> LineFile`. `make_line(file) -> Line`; `Line(Model)`: file, receivers (x), records (name → Stream), truth; `LineTruth(Model)`: ground, q, step_m, shots (name → ShotTruth), shot_times, sources (name → x), traffic, with `m0_under(first_x, last_x, fs)`, `column_at(x)`, `curves() -> DispersionCurvesSection` (each receiver's attenuated modes 0–2), and the old Truth's `shot`, `surface_window`, `arrivals`, `parts`, `shot_time`; `path_step`, `BAD_KINDS`.

- [ ] **Step 1: failing tests:** `test_synthetic_lines.py`'s tests of LineSpec's checks and of a line, ported onto the file; `test_every_option_has_its_place` (each of the 23 LineSpec options set through the file reaches the line); `test_a_file_and_its_seed_give_the_same_records_bit_for_bit`; `test_a_drawn_ground_is_its_seeds_first_draws`; `test_an_unknown_key_is_refused_and_explained`; `test_the_references_clean_lines_are_made_again` (the reference's shot positions given in `shots.positions_m` and its shot times: records within the shots' tolerance); `test_the_references_noise_has_the_same_statistics`.
- [ ] **Step 2–4.** **Step 5:** commit "A line from its file".

### Task 11: A run on disk and the command

**Files:**
- Create: `synthlines/src/synthlines/dataio/run.py`; modify `synthlines/src/synthlines/cli.py`
- Test: `synthlines/tests/test_run.py`

**Interfaces:**
- Produces: `write_run(line, folder)`: the profile (`<n>.mseed`, float32 traces from 0, sigpipe's `RECEIVER_POSITIONS_FILE` and `SOURCE_POSITIONS_FILE`) and `folder/truth/`: `ground.hdf5` (the ground on a grid under the receivers), `columns.txt` (each receiver's column, sigpipe's `save_velocity_models`), `curves.json` (the curves' section), `shots.json` (each shot's x, time, surface windows and onsets; the records that hear traffic; q, step). `synthlines make line.yaml out/` (exit 0; a file's error explained on stderr, exit 2).

- [ ] **Step 1: failing tests:** `test_a_written_run_is_a_profile_sigpipe_reads` (`load_profile`: records, receivers, sources), `test_the_records_read_back_as_made`, `test_the_truth_reads_back`, `test_make_writes_the_run_of_a_file`, `test_make_explains_a_bad_file`.
- [ ] **Step 2–4.** **Step 5:** commit "A run on disk, and synthlines make".

### Task 12: PACo on synthlines

**Files:**
- Modify: `PACo/pyproject.toml` (synthlines by editable path), `PACo/src/paco/synthetic/{__init__,library,scoring,yardstick}.py`, `PACo/scripts/{library_change,synthetic_sheet,yardstick}.py`, `PACo/src/paco/qc/reading.py` (its docstring), `PACo/tests/synthetic/{test_synthetic_library,test_synthetic_scoring,test_yardstick}.py`, `PACo/tests/test_qc_images.py`
- Delete: `PACo/src/paco/synthetic/{grounds,modes,shots,noise,passive,lines}.py` and their six test files.

**Interfaces:**
- Consumes: `LineFile`, `make_line`, `Line`, `LineTruth`, `clean_twin`, `write_run` (Tasks 10–11).
- Produces: `library() -> tuple[LineFile, ...]` and `smoke()`, their values those of `~/tmp/synthlines/library.json`.

- [ ] **Step 1: failing test** `test_the_librarys_values_are_the_old_ones` (field by field against library.json, then its digest pinned), and the ported tests.
- [ ] **Step 2:** `UV_NO_SYNC=1 uv pip install --no-deps -e ../synthlines` in PACo's venv; port; delete the generator.
- [ ] **Step 3:** PACo's suite (`-n0` off: its fast suite in parallel), pyright, ruff. Expected: green but the known pin test.
- [ ] **Step 4:** commit in PACo "The synthetic lines from synthlines; the generator gone".

### Task 13: The checks

**Files:**
- Modify: `synthlines/README.md` (the file's keys), `PAC/REPOS.md`, `PAC/TASKS.md`

- [ ] **Step 1:** the library: each line's columns under its receivers and M0 under its windows equal to the old code's, all 260 (`~/tmp/synthlines/library_truth.json`).
- [ ] **Step 2:** step 1's yardstick on Task 2's sample from synthlines' lines, detached, against `~/tmp/synthlines/yardstick-old`: each line's result reported, the differences set against the luck step 1 measured between two noise draws.
- [ ] **Step 3:** determinism (the same file twice, bit for bit) and the suites of the three repos; REPOS.md and TASKS.md updated; scratch removed.
