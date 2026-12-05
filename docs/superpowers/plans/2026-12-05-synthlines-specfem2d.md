# synthlines phase 2: SPECFEM2D on the grid — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A line file with `generator: specfem2d` makes its shots with SPECFEM2D, axisymmetric (the agent's generator, ported onto synthlines' objects) or plane strain (new, corrected to a point source), its settings in a `specfem2d` section, validated as the agent validated it.

**Architecture:** The agent's three modules (PACo branch `agent/fullwave-synthetics`, 4587b88: `mesh`, `specfem`, `fullwave`) become `synthlines.algorithms.{mesh,specfem,fullwave}`, rewritten on sigpipe's `Model` and on synthlines' grounds (any ground's `column(x)`, a VelocityModel); a modeller `SpecfemShots` beside `ModalShots`; `make_line` picks the modeller by `file.generator`. The physics, its constants and its tests move as built; what is new is the settings section, grounds whose layering changes along the mesh, and plane strain.

**Tech Stack:** Python 3.14, numpy, scipy, pydantic (sigpipe's `Model`), SPECFEM2D v8.1.0 (external, `~/opt/specfem2d/bin`), pytest.

**Spec:** `PACo/docs/superpowers/specs/2026-12-04-synthlines-design.md` (phase 2: "SPECFEM2D on the grid: both modes, their settings and their validation"); the agent's own design and validation: `git show agent/fullwave-synthetics:docs/superpowers/specs/2026-12-04-fullwave-synthetics-design.md` and `:docs/fullwave.md`.

## Global Constraints

- Python `>=3.14,<3.15`; uv always without syncing (`uv run --no-sync`); commits local on `agent/workflow`, no Co-Authored-By line; the agent's branch and worktree read, never changed.
- synthlines imports sigpipe alone and names no workflow or application (its homogeneity test); one kind of data class, sigpipe's `Model`.
- A file and its seed give the same records bit for bit (a run kept in the cache is the run made).
- SPECFEM2D found through `SYNTHLINES_SPECFEM2D` (the folder of `xmeshfem2D` and `xspecfem2D`) or the PATH; runs kept under `SYNTHLINES_FULLWAVE_CACHE` (default `~/.cache/synthlines/fullwave`), `SYNTHLINES_FULLWAVE_WORKERS` at once (default half the cores). Tests that need SPECFEM2D are skipped without it; the physics' tests are marked `slow` and run with `--slow`.
- The modal generator's records, the library's 260 lines and PACo's pins unchanged.
- pyright 0, ruff clean, numbers grouped by thousands, `--basetemp` under `~/tmp`, long runs detached.

## Review Focus

1. A shot whose receivers stand on both sides: each side its own ground, the two sides joined at the shot (a receiver at the shot reads half a spacing on its right).
2. A record from the cache equal to the record run: the key holds every file a run reads and the files' version.
3. A ground whose layering changes along the mesh (a lens, a grid from the app): meshed, not refused, its interfaces where it keeps them.
4. Plane strain's correction near the source: within the validation's numbers only from where it holds; nearer, said, not hidden.
5. The `specfem2d` section's pass-through entries never silently overriding what the generator must set (the axisymmetric flag, the source, the stations).

---

### Task 1: The axisymmetric mesh

**Files:** Create `synthlines/src/synthlines/algorithms/mesh.py`; test `synthlines/tests/algorithms/test_mesh.py`.

**Interfaces:**
- Produces: `Mesh(Model)` (`nodes`, `elements`, `layers`, `materials`, `properties`, `axis`, `pml`, `edges`: Arrays as the agent's; `dt_max_s: float`); `side_mesh(column_at: Callable[[float], VelocityModel], stations_m: np.ndarray, top_hz: float, low_hz: float, *, water_table_m: float | None = None, points_per_wavelength: float = PPW, pml_elements: int = PML_ELEMENTS) -> Mesh`; the constants NGLL 5, PPW 5.0, GROWTH 1.5, PML_ELEMENTS 4, COURANT 0.45, DEPTH_WAVELENGTHS 1.0 as the agent's.

- [ ] **Step 1:** port the agent's `tests/synthetic/test_synthetic_mesh.py` (its nine tests: conforming and counterclockwise; one layer each, resolving its S wave; no axis corner; the source element; a softer layer below; the fault's 45° ramp; the PML right and bottom; a water table crossing a boundary refused; a stable time step) onto VelocityModel columns (`grounds.columns.column`). Run: fail (no module).
- [ ] **Step 2:** port `mesh.py` (its algorithm as built: bands per layer, 3:1 transitions, ramps, the axis's five elements, graded source sizes, the PML), its `Ground` read as a VelocityModel (`thicknesses`, `vs_s`, `vp`, `rho`), its private dataclasses as Models. Run: pass. Commit "The axisymmetric mesh of a shot's side, on VelocityModel columns".

### Task 2: SPECFEM2D's runs

**Files:** Create `synthlines/src/synthlines/algorithms/specfem.py`; test `synthlines/tests/algorithms/test_specfem.py`; `synthlines/tests/conftest.py` (the `--slow` option and `slow` marker).

**Interfaces:**
- Consumes: Task 1's `Mesh`.
- Produces: `Run(Model)` (`files: dict[str, bytes]`, `stations: int`, `samples: int`, property `key`), `binaries() -> Path | None`, `available() -> bool`, `cache_dir() -> Path`, `default_workers() -> int`, `prepare(mesh, stations_m, wavelet, q, sampling_hz, duration_s, settings: Specfem2D, *, axisymmetric: bool = True, source_m: float = 0.0) -> Run`, `half_integral(wavelet, dt, n) -> np.ndarray`, `simulate(runs, workers=None) -> list[np.ndarray]`; `SPECFEM2D_VARIABLE = "SYNTHLINES_SPECFEM2D"`, `CACHE_VARIABLE = "SYNTHLINES_FULLWAVE_CACHE"`, `WORKERS_VARIABLE = "SYNTHLINES_FULLWAVE_WORKERS"`, `RELEASE = "v8.1.0"`.
- `Specfem2D(Model)` (in `algorithms/specfem.py`, the settings its runs take; `config.py` imports it as it imports `Wavelet`): `mode: Literal["axisymmetric", "plane_strain"] = "axisymmetric"`, `points_per_wavelength: Positive = 5.0` (the element size, from the slowest wavelength at the top frequency), `time_step_s: Positive | None = None` (None: the mesh's stable one; given: cut to a whole fraction of the sample interval, refused above the mesh's stable one), `pml_elements: int = 4`, `k_max_pml: Positive = 5.0`, `pml_damping: Positive | None = None` (None: vpmax/vs_min, 2 at least), `par_file: dict[str, str | int | float | bool] = {}`.

- [ ] **Step 1:** port the agent's run tests (found through its variable or the PATH; the key is every file read; the PML damped for the slowest S wave; the time function the wavelet's causal half-integral; a kept run not run again; a failed run says why; a run growing at its end refused), with stub programs as the agent's; add `test_par_file_entries_pass_through_and_never_set_what_the_generator_sets` (an entry given is written; `AXISYM`, `NSTEP`, `DT`, `NSOURCES`, the mesh's files refused with a message naming them). Run: fail.
- [ ] **Step 2:** port `specfem.py` (Par_file, SOURCE, STATIONS, the half-integral, the mesh's files, the cache under its key, `_execute`, `_growth`), the settings from `Specfem2D`, the variables renamed; plane strain writes `AXISYM = .false.`, the source at `source_m` and the PML on the left too. Run: pass. Commit "SPECFEM2D's runs: their files from the mesh and the settings, kept by their key".

### Task 3: The axisymmetric shots

**Files:** Create `synthlines/src/synthlines/algorithms/fullwave.py`; test `synthlines/tests/algorithms/test_fullwave.py`.

**Interfaces:**
- Consumes: Tasks 1–2; `algorithms.shots` (`synthesize_shot`, `ShotTruth`, `body_arrivals`, `wavelet_samples`), `lines.surface_level`'s rule.
- Produces: `synthesize_shots(ground: AnyGround, sources: Sequence[float], receiver_x: np.ndarray, sampling_hz: float, duration_s: float, wavelet: Wavelet, content: ShotContent, shot_times: Sequence[float], settings: Specfem2D, *, reach_m: float | None = None, step_m: float = 1.0) -> list[tuple[np.ndarray, ShotTruth]]`: the agent's (sides, one run for a ground the same everywhere, CUT 1.5, TAPER 0.1, the delay, the modal level, the truth with NaN parts); `water_table_m` from a drawn ground's, None otherwise.

- [ ] **Step 1:** port the agent's shot tests (the truth from the ground; scaled to the modal level and delayed by the shot time; an unchanged ground run once for all its shots; each side on its own ground) with its `simulate` stub. Run: fail.
- [ ] **Step 2:** port `fullwave.py` onto `AnyGround` (`column`; "the same everywhere": `Layers`, a `LineGround` of `Lateral.NONE` without variation). Run: pass. Commit "The full-wave shots, axisymmetric: each side of a shot run on its own ground, scaled to the modal shot".

### Task 4: The file and the modeller

**Files:** Modify `synthlines/src/synthlines/{config,lines}.py`, `synthlines/src/synthlines/transformers/modelling.py`, `synthlines/README.md`; tests `synthlines/tests/{test_config,test_lines,test_run}.py`.

**Interfaces:**
- Produces: `LineFile.generator: Literal["modal", "specfem2d"] = "modal"`, `LineFile.specfem2d: Specfem2D = Specfem2D()`; a passive line refuses `specfem2d` ("passive"); `SpecfemShots(Transformer[LinearAcquisition, Stream])` with `shots(data) -> list[tuple[Stream, ShotTruth]]` as `ModalShots`; a shot's level from its record within its windows where its truth's parts are NaN.

- [ ] **Step 1:** tests: `test_a_passive_line_refuses_the_full_wave_generator`; `test_a_full_wave_line_has_the_modal_lines_noise` and `test_a_line_its_clean_twin_and_its_other_noise_read_the_same_runs` (the agent's, through `make_line`, the stub standing for SPECFEM2D); `test_the_readme_shows_the_defaults` extended to the `specfem2d` section. Run: fail.
- [ ] **Step 2:** the section, the modeller, `make_line`'s choice and levels, the README (the section, SPECFEM2D's build and variables). Run: pass, the whole suite. Commit "generator: specfem2d, its section in the line's file".

### Task 5: Grounds whose layering changes along the mesh

**Files:** Modify `synthlines/src/synthlines/algorithms/mesh.py`; test `synthlines/tests/algorithms/test_mesh.py`.

**Interfaces:** `side_mesh` (and Task 6's `section_mesh`) mesh a ground whose columns change their layers in number along the mesh (a lens; a grid or section layered otherwise at other x): the layer boundaries every column shares stay mesh lines; between them, bands sized for the slowest S wave at their depths anywhere along the mesh, each element the ground's at its centre.

- [ ] **Step 1:** tests: `test_a_lens_is_meshed_its_elements_the_grounds_at_their_centres` (a GridGround with a softer lens: every element's material the column's at its centre, every element resolving the slowest S wave of its band), `test_a_layered_ground_keeps_its_boundaries_as_mesh_lines` (Task 1's grounds unchanged). Run: fail (refused: "layers change in number").
- [ ] **Step 2:** the mesher's rule. Run: pass. Commit "A ground whose layering changes along the mesh is meshed, its shared boundaries kept".

### Task 6: Plane strain

**Files:** Modify `synthlines/src/synthlines/algorithms/{mesh,fullwave}.py`; tests `synthlines/tests/algorithms/{test_mesh,test_fullwave}.py`.

**Interfaces:**
- Produces: `section_mesh(column_at, first_m, last_m, top_hz, low_hz, *, source_m, water_table_m=None, points_per_wavelength=PPW, pml_elements=PML_ELEMENTS) -> Mesh` (the whole section between `first_m` and `last_m`, C-PML left, right and bottom, no axis, the source element sized as Task 1's); in `fullwave.synthesize_shots`, `settings.mode == "plane_strain"`: one run a shot over the whole section, its line source's records corrected to a point source's by `point_source(traces, offsets_m, sampling_hz, velocity)`: each trace's spectrum times √(ω / (2π r c(ω))) e^(−iπ/4) — the far-field ratio of a point source's surface waves to a line source's — c(ω) the true M0 along the path from the shot to the receiver (the truth's own), so the correction is exact for M0 in the far field and says nothing it cannot do: a receiver nearer than one wavelength of M0 at the band's low edge is marked in the truth (`ShotTruth.near`).

- [ ] **Step 1:** tests: `test_the_section_mesh_absorbs_on_three_sides`, `test_the_correction_turns_a_line_sources_surface_waves_into_a_point_sources` (on the stub: a line source's analytic surface wave of a half-space, corrected, against the point source's to 1 %, past a wavelength), `test_a_plane_strain_shot_is_one_run_over_the_section`. Run: fail.
- [ ] **Step 2:** the mesh, the runs, the correction. Run: pass. Commit "Plane strain: the section meshed whole, its line source corrected to a point source".

### Task 7: The validation

**Files:** Create `synthlines/tests/algorithms/test_fullwave_physics.py` (slow, SPECFEM2D needed).

- [ ] **Step 1:** port the agent's three physics tests (a half-space gives the modal surface waves a quarter period on; a layer over a half-space images its true M0; a layered run dies away however long), their bars the numbers `docs/fullwave.md` reports; add each for plane strain on the same 1D grounds after the correction, from a wavelength out.
- [ ] **Step 2:** run them detached (`--slow`), and compare every number with the agent's: inside its spread, or a finding. Ledger each number. Commit "SPECFEM2D's validation on synthlines, both modes".

### Task 8: The checks and the docs

**Files:** Create `synthlines/docs/specfem2d.md` (the agent's `docs/fullwave.md` for synthlines: build, variables, what differs from the modal generator, the validation's numbers, both modes); modify `synthlines/README.md`, `PAC/REPOS.md`, `PAC/TASKS.md`.

- [ ] **Step 1:** determinism: a specfem2d line made twice, from the cache and with it cleared, every file of its run the same byte for byte.
- [ ] **Step 2:** the suites (synthlines, PACo), the docs, REPOS.md and TASKS.md; the agent's branch left to the user. Commit "SPECFEM2D's docs".
