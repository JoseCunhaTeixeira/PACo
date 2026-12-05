# synthlines' web app Implementation Plan (phase 4, plan A)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `synthlines app FOLDER` opens a browser app to draw a section (layers smooth or straight;
circles, ellipses, rectangles and outlines for bodies), place every receiver and shot, set the
line, check the meshes, make the line (modal or SPECFEM2D) on the chosen cores with progress and a
stop, and see its gathers; the Tk window goes.

**Architecture:** The line's file takes receivers at any position. `synthlines.compute` holds the
CPU choice (workers) and what the machine has; `make_line` takes it and a `Job` (progress, stop).
`synthlines.app.server` (FastAPI) is stateless over the drawing: the browser holds the drawing and
its undo; the server validates, samples the regions' curves, paints the grid, checks, saves, runs
and serves the gathers. The front end (`web/`, React + TypeScript + Vite) is built into the
package (`src/synthlines/app/static/`, not in git).

**Tech Stack:** Python 3.14, pydantic (sigpipe's Model), numpy, scipy, FastAPI and uvicorn (the
`app` extra), React 19, TypeScript, Vite, plotly.js; pytest, vitest, ruff, pyright.

**Spec:** `PACo/docs/superpowers/specs/2026-12-05-synthlines-app-compute-docker-design.md` (paths below are synthlines', but for this plan and its spec).

## Global Constraints

- Every data class is sigpipe's `Model`; one class per concept; numbers grouped by thousands with
  `_`; ruff and pyright clean (a rule-named ignore where pyright misses what the code does).
- `uv run --no-sync`; tests' `--basetemp` under `~/tmp`; commits local on `agent/workflow`, no
  co-author line.
- A file's records do not depend on the compute choice (the same bits on 1 or 12 workers).
- The browser draws the server's sampled curves: the drawing is the ground.
- x along the line from the first receiver (0), depth down (m).

## Review Focus

1. A drawing the server refuses (a layer's points out of order, Vp under Vs·√2, a body of two
   points, an empty cell): the reason shown at the field, nothing saved, the app usable.
2. A run stopped or failing mid-way (SPECFEM2D not found, a refused physics): the job says why,
   the folder keeps nothing half-written, the next run starts clean.
3. Receivers placed unevenly, or a shot placed on a receiver or off the line's ends: both
   generators make the line; the truth's columns stand at each receiver.
4. A folder opened again: the drawing, the line and the last run come back as saved.
5. The modal shots on several workers give the same records as on one.

---

### Task 1: Receivers anywhere

**Files:** Modify `src/synthlines/config.py`, `src/synthlines/lines.py`,
`src/synthlines/dataio/run.py` where it writes receiver positions, `src/synthlines/app/shapes.py`
and `meshes.py` where they read `count`/`spacing_m`. Test `tests/test_config.py`,
`tests/test_lines.py`, `tests/test_lines_fullwave.py`.

**Interfaces:**
- Produces: `Receivers.positions_m: tuple[Finite, ...] | None = None` (given: the first at 0,
  increasing, two at least, over MIN_LINE_M; `count` and `spacing_m` then not given);
  `Receivers.x -> np.ndarray` (the positions, given or `count` every `spacing_m`, read-only);
  `Receivers.spacing -> float` (`spacing_m`, or the median gap). Shots `every`/`between` stand
  at receivers' x and half-way between them; the end shots `spacing` past the ends.

- [ ] Tests first: `test_receivers_placed_one_by_one` (positions (0, 1.5, 4, 7, 12) give x and a
  median spacing of 3.5), `test_positions_and_a_count_are_refused_together`,
  `test_positions_must_start_at_zero_and_increase`, `test_a_line_on_uneven_receivers_is_made`
  (modal: the records' receivers at the positions, a truth column at each),
  `test_a_fullwave_line_on_uneven_receivers_is_made` (its stations at the positions; skipped
  without SPECFEM2D).
- [ ] Implement; every `np.arange(count) * spacing` reads `receivers.x`.
- [ ] `uv run --no-sync pytest -q -p no:cacheprovider -n 6 --basetemp ~/tmp/sl-bt` green; ruff,
  pyright clean. Commit.

### Task 2: The compute choice and a job's progress and stop

**Files:** Create `src/synthlines/compute.py`. Modify `src/synthlines/lines.py` (`make_line`),
`src/synthlines/transformers/modelling.py` (the modal shots on workers),
`src/synthlines/algorithms/specfem.py` (`simulate`: workers from the choice, progress, stop),
`src/synthlines/cli.py` (`make --workers`). Test `tests/test_compute.py`.

**Interfaces:**
- Produces: `Compute(Model)`: `workers: int` (≥ 1; default: the cores less one, at least one;
  `SYNTHLINES_WORKERS`). `Machine(Model)`: `cores: int`, `gpus: tuple[str, ...]` (names found:
  nvidia-smi, or AMD's /dev/kfd with rocminfo or /sys/class/drm), `specfem2d: str | None` (its
  folder), `specfem2d_build: Literal["cpu", "cuda", "hip"] | None` (from the libraries
  xspecfem2D links: cudart, amdhip64); `machine() -> Machine`. `Job`: `stop: threading.Event`,
  `progress(done: int, total: int) -> None` (a callable given, or none), `check()` raising
  `Stopped`. `make_line(file, compute: Compute | None = None, job: Job | None = None) -> Line`.
  `SYNTHLINES_FULLWAVE_WORKERS` replaced by `SYNTHLINES_WORKERS`.

- [ ] Tests first: `test_the_same_records_on_one_worker_and_four` (a modal line of 4 shots,
  bit for bit), `test_progress_counts_every_shot`, `test_a_stopped_job_stops_before_the_next_shot`
  (raises Stopped, no line), `test_the_machine_is_found` (cores ≥ 1; the build `cpu` for the
  CPU build here), `test_workers_from_the_environment`.
- [ ] Implement: the modal shots in a process pool when `workers` > 1 (each shot alone, ordered);
  SPECFEM2D's runs as now, progress as each run is kept, a stop cancelling the runs not started
  and terminating those running.
- [ ] Suite green; commit.

### Task 3: The regions: smooth or straight, circles, ellipses, rectangles

**Files:** Modify `src/synthlines/app/shapes.py` (the regions, their geometry, painting); remove
its edit functions and History (the browser edits). Test `tests/app/test_shapes.py`.

**Interfaces:**
- Produces: `Layer(points, smooth: bool = False)`, `Body(points, smooth: bool = False)` (an
  outline), `Circle(center, radius)`, `Ellipse(center, radii, angle_deg)`,
  `Rectangle(center, size, angle_deg)`, each with `name`, `vs`, `vp`, `rho`, tagged by `kind`;
  `type Region = Layer | Body | Circle | Ellipse | Rectangle`. `curve(region, shapes) ->
  np.ndarray` (points, 2: x, depth; a layer's base across the section, a body's closed outline):
  smooth layers by PCHIP through their points, smooth bodies by the closed centripetal
  Catmull-Rom curve, sampled every tenth of a cell; `holds(region, x, depth)` from it (or
  exactly for circles, ellipses and rectangles). `Shapes`, `painted`, `cells_grid`,
  `shapes_grid`, `blank`, `from_layers` keep their roles.

- [ ] Tests first: `test_a_smooth_layer_passes_through_its_points_without_overshoot`,
  `test_a_straight_layer_is_its_polyline`, `test_a_circle_holds_its_inside`,
  `test_a_turned_rectangle_holds_its_inside`, `test_a_smooth_body_closes_through_its_points`,
  `test_regions_paint_in_their_order`, `test_a_drawing_saved_before_reads_as_straight`
  (phase 3's shapes.yaml: bodies and layers without `smooth`).
- [ ] Implement; remove the edit functions and History, and their tests.
- [ ] Suite green; commit.

### Task 4: The server

**Files:** Create `src/synthlines/app/server.py`; modify `src/synthlines/app/folder.py` (the last
run: `run/`), `pyproject.toml` (`app` extra: fastapi, uvicorn), `src/synthlines/cli.py`
(`synthlines app FOLDER [--start FILE] [--host] [--port] [--workers]`). Test
`tests/app/test_server.py` (FastAPI's TestClient).

**Interfaces:**
- Produces: `create_app(folder: Path, start: Path | None = None) -> FastAPI`, routes under `/api`:
  `GET /drawing` → `{shapes, line}`; `POST /preview {shapes, line}` → `{grid: {png, x0, x1,
  depth, vs_min, vs_max}, curves: [[x, depth], ...] a region, problems: [{where, message}]}`;
  `POST /checks {shapes, line, shot}` → the grid's and the meshes' checks; `POST /save {shapes,
  line, shot}`; `GET /machine`; `POST /runs {shapes, line, compute}` → `{id}` (saved, then made
  into `FOLDER/run/` in a thread); `GET /runs/{id}` → `{state: running|done|failed|stopped,
  done, total, message}`; `POST /runs/{id}/stop`; `GET /runs/{id}/gathers/{shot}` → `{x, t,
  traces}` (decimated to 1_500 samples at most). The built front end at `/`. A refused body is
  422 with pydantic's messages, each at its field.

- [ ] Tests first: `test_a_blank_folder_gives_a_blank_drawing`, `test_preview_samples_the_curves_
  and_paints_the_grid`, `test_a_refused_drawing_says_where`, `test_save_then_open_again`,
  `test_a_run_makes_the_line_and_serves_its_gathers` (a small modal line),
  `test_a_stopped_run_leaves_no_run`, `test_the_front_end_is_served_where_built`.
- [ ] Implement; suite green; commit.

### Task 5: The front end

**Files:** Create `web/` (package.json, vite.config.ts, tsconfig, `src/`: `main.tsx`,
`App.tsx`, `api.ts`, `model.ts`, `edit.ts`, `Section.tsx`, `panels/*.tsx`, `styles.css`; tests
`src/edit.test.ts`). Build into `src/synthlines/app/static/` (git-ignored).

**Interfaces:**
- Consumes: Task 4's routes. `edit.ts`: pure edits of the drawing (add, move, remove a point;
  add a region of each kind; reorder; place receivers in a row or one by one; place shots),
  an undo stack.

- [ ] vitest first for `edit.ts` (a point added to a layer lands in x order; receivers placed
  in a row from 0 at a spacing; a receiver moved keeps the order; undo and redo).
- [ ] The page: a toolbar (select, point, layer, body, circle, ellipse, rectangle, receivers,
  shots; snap; undo, redo; save), the section (the painted grid, the curves, the points as
  handles, receivers and shots on the surface; wheel zoom, drag pan), the side panel (regions
  and their values; the line: receivers and shots as tables and rows, the record, the source,
  the noise, the generator; the compute; the line's file as YAML for the rest), the checks, the
  runs with their progress and stop, the gathers (plotly).
- [ ] `npm run build`; the page checked in a headless browser (Playwright screenshot): a layer
  drawn, receivers placed, a run made. Commit.

### Task 6: The Tk window removed, the docs

**Files:** Delete `src/synthlines/app/window.py`, `figure.py`, their tests, `synthlines draw`.
Rewrite `docs/app.md`; README's setup (the `app` extra, Node to build the front end).

- [ ] Suite green with the removals; ruff, pyright clean; commit.

---

## Addendum: the user's feedback (2026-12-05)

The spec's "The user's feedback on the app" says what and why. Tasks 7–14 run before Task 6
(the docs, last), in the order 7, 8, 9, 13, 10, 11, 12, 14, 15. Global constraints as above; the front end's checks: `cd web && npx vitest run
&& npx playwright test`, `npm run build` (tsc clean), screenshots read in light and dark.

**Review Focus (the addendum's):**
6. A SPECFEM2D option that SPECFEM2D refuses with the mode (a horizontal force on the axis): the
   reason at its field, before any run.
7. A surface drawn steeper than 45°, or crossing a region: the mesh still convex, the stations
   on the surface; a flat surface: the mesh and the records exactly as before.
8. A freehand stroke that turns back in x, or one of two samples: no region, the reason said.
9. A water table above the surface or below the section: the cells under it only.
10. Dark theme: every plot (the section, its colour bar, the wiggles) readable.

### Task 7: PAC's look

**Files:** Create `web/src/theme.css` (PAC's `index.css` tokens and base elements, light and
dark), `web/src/kit.tsx` (PAC's Card, BoxTools, Segmented, Callout, Badge, Field; fields.tsx's
NumberField folded in, committing on blur or Enter), `web/src/viz/colormaps.ts` (cividis, PAC's
table and `sample`), `web/src/viz/theme.ts` (PAC's canvasPalette, FONT_FAMILY, CANVAS_FONT and the
theme's hook). Modify `main.tsx` (Inter: `@fontsource-variable/inter`; Archivo and
d3-scale-chromatic go), `colors.ts` (cividis), `App.tsx`, `Section.tsx`, `panels/*.tsx`,
`styles.css`, `icons.tsx`. Each copied file's first line: `// Adapted from PAC's frontend/src/…`.

**Interfaces:** Produces `useTheme(): ["light" | "dark", (theme) => void]` (html's data-theme,
kept in localStorage `synthlines.theme`), `canvasPalette(theme)`, `cividis(t): [r, g, b]`.

- [ ] vitest: `cividis(0)` and `cividis(1)` are PAC's table's ends; `vsColor` reads cividis.
- [ ] The shell: a top bar (synthlines' mark, "synthlines", "Synthetic seismic lines"; the
  drawing's breadcrumb and its saved state as a Badge; the theme switch; Save, and "Make the
  line" in the accent), the tool rail (PAC's active look), the section in a Card (its hint, the
  fit and true-scale buttons as BoxTools), the panel's tabs a Segmented, its parts Cards and
  PAC's fields, problems as Callouts; the start page under PAC's hero (navy, the receivers ▽,
  the shot ★ and the layers as its art), its drawings and the new drawing as Cards.
- [ ] The section as PAC draws a Vs section: cividis, the colour bar on the right (14 px, 4 ticks,
  "Vs (m/s)" turned), "Position (m)" under and "Elevation (m)" beside (−depth), axes and ticks in
  canvasPalette's colours at CANVAS_FONT, receivers ▽ muted (the selected bigger, in ink), shots
  ★ in `--blue`.
- [ ] e2e: the flow passes on the new markup; the theme switch sets data-theme and survives a
  reload; screenshots light and dark read. Build, commit.

### Task 8: The gathers as wiggles

**Files:** Create `web/src/viz/Wiggles.tsx` (PAC's LineGather: canvas, variable area, ink lobes,
0.9 of the trace gap at most times the gain, Ctrl+wheel gain 0.05–50, receivers ▽ above and the
shot ★, "Position (m)" and "Time (s)", the hover tip "Receiver N", "x m; t ms", "d m from the
shot"), `web/src/viz/useZoom.ts` and `web/src/viz/lineDraw.ts` (PAC's), `web/src/viz/scale.ts`
(+ `scale.test.ts`). Modify `panels/Gathers.tsx` (a Card: ← → between the records, "By trace |
Global", BoxTools). Remove plotly (`plotly.d.ts`, its packages).

**Interfaces:** `peaks(traces: number[][], by: "trace" | "global"): number[]` (each trace's
divisor, 1 for a silent trace).

- [ ] vitest RED then GREEN: `peaks` by trace is each trace's max |a|; global the gather's for
  every trace; a silent trace's 1.
- [ ] Wiggles drawn; e2e: the gathers' canvas holds ink, Ctrl+wheel changes it, Global changes
  it, ← → change the record. Bundle without plotly. Commit.

### Task 9: SPECFEM2D's options

**Files:** Modify `src/synthlines/algorithms/specfem.py`, `algorithms/fullwave.py`,
`algorithms/shots.py`, `config.py`; tests in `tests/algorithms/test_specfem.py`,
`test_shots.py`, `tests/test_config.py`; a measurement script in the job's tmp (not kept).

**Interfaces:** `Specfem2D` gains `absorbing: Literal["c-pml", "stacey"]`, `attenuation: bool =
True`, `q_kappa: Positive | None = None` (None: the line's Q, as Qμ), `n_sls: int` (1 to 5,
N_SLS), `source: Literal["vertical", "horizontal", "explosion"] = "vertical"`; `Record.quantity:
Literal["displacement", "velocity", "acceleration"] = "displacement"`. A run's Par_file: one
template, the run's entries (the generator's, then the settings' `par_file`) written over it.

- [ ] Tests RED: Stacey's Par_file (STACEY_ABSORBING_CONDITIONS true, PML_BOUNDARY_CONDITIONS
  false) and its edges; attenuation off (ATTENUATION_VISCOELASTIC false, every Q 9999); Qκ apart
  from Qμ in the materials; N_SLS written; an explosion's moment tensor (source_type 2, Mxx = Mzz =
  1, Mxz = 0); a horizontal force refused in axisymmetric mode, anglesource 90 in plane strain;
  velocity and acceleration read from seismotype 2 and 3's files; the modal velocity line the
  displacement line's derivative (spectral, on the padded record); the passthrough's refusals
  kept.
- [ ] GREEN; the slow suite's SPECFEM2D runs green with each absorbing condition.
- [ ] Measure (detached): Stacey and C-PML against the modal generator on phase 2's validation
  grounds; the evaluation set's lines 26, 163 and 13 with Stacey. The default: the one that holds
  (a Ruling with the figures). Commit.

### Task 13: Source functions (the user, 2026-12-05: "We should be able to change the source function (maybe carry some of them)")

Runs after Task 9 and before Task 10, whose Source panel offers the choice.

**Files:** Modify `src/synthlines/algorithms/shots.py` (the wavelets), `config.py`, `README.md`;
tests in `tests/algorithms/test_shots.py`, `test_specfem.py`, `tests/test_config.py`.

**Interfaces:** `Wavelet` becomes a union on `kind` (pydantic's discriminator), each kind a
causal wavelet (onset at 0, peak 1) with `fmin`, `fmax` (its band: the band's own edges, else its
spectrum's half-amplitude points), `bottom_hz` and `top_hz` (where its spectrum falls to e^-8 of
its peak), and its samples' table: `BandWavelet(kind="band", fmin, fmax)` (today's, the
default), `Ricker(kind="ricker", f0)`, `Ormsby(kind="ormsby", f1, f2, f3, f4)`,
`Klauder(kind="klauder", f_start, f_end, sweep_s)`; a zero-phase one delayed until what comes
before its start is under 1e-5 of its peak. Its band lies within GRID. Both generators take any
kind: the modal shot its spectrum, SPECFEM2D's force its causal half-integral, the meshes and
the modes' frequencies its band.

- [ ] Tests RED: each kind's spectrum peaks where it should (a Ricker's at f0, an Ormsby's flat
  between f2 and f3, a Klauder's over its sweep), its band's edges and its e^-8 points as
  defined, causal (nothing before 0) and its peak 1; a band outside GRID refused; the line file
  reads each kind; a modal line and a SPECFEM2D run (stub) made with a Ricker; the band kind's
  samples and every line made with it byte for byte as before.
- [ ] GREEN, README's YAML. Commit.

### Task 10: The app's SPECFEM2D and record options

**Files:** Modify `web/src/panels/Run.tsx`, `panels/Line.tsx`, `model.ts`; e2e in
`e2e/app.spec.ts`.

- [ ] Under SPECFEM2D: Mesh (mode, points per wavelength, time step: the mesh's or a value),
  Absorbing boundaries (C-PML | Stacey; C-PML's thickness, stretch and damping), Attenuation
  (viscoelastic on or off, Qκ: the line's Q or a value, N_SLS), Source (vertical, horizontal,
  explosion; horizontal disabled in axisymmetric mode, said why), Other Par_file entries (rows of
  name and value, added and removed, each refusal at its row). The record's quantity in the Line
  panel's record.
- [ ] The source function (Task 13) in the Source part: its kind and its parameters, a small plot
  of its wavelet and its amplitude spectrum (PAC's canvas look).
- [ ] e2e: SPECFEM2D chosen shows them; Stacey hides C-PML's fields; an entry the generator writes
  is refused at its row; a Ricker chosen draws its wavelet. Commit.

### Task 11: The water table and the surface

**Files:** Modify `src/synthlines/app/shapes.py`, `app/server.py`, `grounds/kinds.py`
(GridGround), `algorithms/mesh.py`, `algorithms/specfem.py`, `lines.py` (the receivers'
elevations); tests in `tests/app/test_shapes.py`, `tests/grounds/test_kinds.py`,
`tests/algorithms/test_mesh.py`, `test_specfem.py`, `tests/test_lines.py`.

**Interfaces:** `Curve(points: tuple[Point, ...], smooth: bool = False)` (x in order, depth below
the frame's top); `Shapes.surface: Curve | None = None`; `Shapes.water_table: WaterTable | None =
None`, `WaterTable(Curve)` with `vp: Positive = WATER_VP`; `Preview.surface` and
`Preview.water_table`: their sampled curves or None. A column's `position.z` is its surface's
elevation; `Mesh.surface: Array` (top nodes, 2: r, z).

- [ ] Tests RED: cells above the surface empty and not counted by empty_cells; each column's
  ground the surface's elevation there; cells under the water table at least its Vp, Vs and
  density unchanged; GridGround's column from its ground (its position's z, the first layer
  reaching up to it), a flat grid's columns as before; the mesh's top on the surface (gentled to
  45°), flat under and beside the absorbing layers, convex; a flat ground's mesh node for node as
  before; the stations' and the source's z the surface's; the line's receivers' elevations.
- [ ] GREEN; slow: SPECFEM2D on a gentle hill runs and holds (no growth). Commit.

### Task 12: Freehand, the surface and the water table drawn

**Files:** Create `web/src/stroke.ts` (+ `stroke.test.ts`). Modify `Section.tsx`, `App.tsx`,
`edit.ts`, `icons.tsx`, `panels/Ground.tsx`, `model.ts`; e2e.

**Interfaces:** `thinned(points: Point[], tolerance: number): Point[]` (Ramer–Douglas–Peucker);
`strokeRegion(points: Point[], shapes: Shapes): Region | string` (a smooth Body when the stroke
ends within two cells of its start, a smooth Layer when it runs left to right, else the reason).

- [ ] vitest RED then GREEN: thinned keeps the ends and drops points within the tolerance; a
  closed stroke a smooth body; a left-to-right one a smooth layer; one turning back, or of two
  samples, the reason.
- [ ] The pen tool (D); the surface and water-table tools (clicks, or a stroke left to right; Enter
  ends), their Ground panel parts (points, smooth, remove; the water table's Vp); the section
  draws the surface in ink, empty above it, the water table dashed blue with its ▽; receivers
  and shots stand on the surface.
- [ ] e2e: a freehand outline becomes a smooth body; a surface drawn empties the cells above it
  and lifts the receivers onto it. Commit.

### Task 14: Sources and receivers underground (the user, 2026-12-05: "place the sources or the sensors underground, I believe it is possible on specfem2d")

Runs after Task 12 (a depth is below Task 11's surface).

**Files:** Modify `src/synthlines/config.py`, `lines.py`, `algorithms/shots.py` (body_arrivals),
`algorithms/fullwave.py`, `algorithms/specfem.py`, `algorithms/mesh.py`, `app/server.py`,
`web/src/Section.tsx`, `panels/Line.tsx`, `model.ts`; tests beside each, e2e.

**Interfaces:** `Receivers.depths_m: tuple[float, ...] | None = None` and `Shots.depths_m:
tuple[float, ...] | None = None` (each one's depth below the surface, m; None: on it);
`body_arrivals(column, offset, source_depth_m=0.0, receiver_depth_m=0.0)`. SPECFEM2D's SOURCE
`source_surf = .false.` and `zs` the shot's depth below the surface, its STATIONS at theirs; the
modal generator and a passive line refuse a depth ("a buried shot or receiver is SPECFEM2D's").
The truth: the modal shot's surface-wave windows (at the surface), the body waves' onsets from
the shot's depth to each receiver's (rays through the column's layers: the direct wave, each
interface's head wave below both, each reflection).

- [ ] Tests RED: onsets through a half-space (distance over Vp), a layer's head wave by its
  formula, a swap of the shot's and the receiver's depths the same times, depth 0 as today's;
  the Par_file and SOURCE of a buried shot, the STATIONS at depth; the refusals; a line file
  with depths read.
- [ ] GREEN; slow: SPECFEM2D with a buried shot and a receiver in a borehole runs and holds.
- [ ] The app: a shot or receiver dragged below the surface (SPECFEM2D's generator only, the
  reason said otherwise), its depth in the Line panel's tables; e2e. Commit.

### Task 15: The waves watched (the user, 2026-12-05: "Do you think we could also be able to watch the waves propagating the in an interactive timelapse ?")

Runs after Task 14. SPECFEM2D's lines only: the modal generator sums its modes at the surface
and has no field inside the ground (the panel says so).

**Files:** Create `src/synthlines/algorithms/movie.py` (+ tests), `web/src/viz/Waves.tsx`
(+ `waves.test.ts` for its pure parts), `web/src/panels/Waves.tsx`. Modify
`algorithms/specfem.py` (a run's wavefield dumps), `app/server.py` (a movie job, its frames),
`App.tsx`, `model.ts`; e2e.

**Interfaces:** `specfem.prepare(..., frames: int = 0)`: 0, none; else SPECFEM2D's
`output_wavefield_dumps` (binary, the record's quantity's field) every NSTEP // frames steps.
`movie.frames(shot) -> Movie(x: Array, z: Array, t: Array, vertical: Array, horizontal:
Array)` (frames, rows, columns; the dumps' GLL points interpolated onto a regular grid over the
section, a shot's sides side by side in axisymmetric mode, its left one mirrored). Its runs are
the shot's own with dumps on, kept beside the drawing (not in the runs' cache).

- [ ] Tests RED: a dumps run's Par_file (output_wavefield_dumps, use_binary_for_wavefield_dumps,
  imagetype_wavefield_dumps from the quantity, NTSTEP_BETWEEN_OUTPUT_IMAGES); the dumps read
  back (a stub's grid and frames) onto the regular grid exactly where its points are; an
  axisymmetric shot's two sides joined; a run without frames byte for byte as before.
- [ ] The app: "Watch the waves" for the chosen shot (its progress and stop); the section with
  the field over it (a diverging map, its gain under Ctrl and the wheel), the interfaces, the
  receivers ▽ and the shot ★; play, pause, a time slider and the speed; the vertical or the
  horizontal component; the gather beside with its time line moving in step.
- [ ] e2e: a stubbed movie plays, its slider moves the frame and the gather's line. Commit.


### Task 16: A sinusoid and the user's file (the user, 2026-12-05: "sinusoids with number of cycles and frwq / Also being able to use a source file that users have")

**Files:** Modify `src/synthlines/algorithms/wavelets.py`, `config.py` (a file wavelet's path read
beside the line file), `app/server.py` (a file uploaded into a drawing's folder; its plot),
`web/src/panels/Source.tsx`, `edit.ts`, `model.ts`, `api.ts`; tests beside each, vitest, e2e.

**Interfaces:** `Sinusoid(_ZeroPhase)`: `kind: "sinusoid"`, `frequency_hz: Positive = 30.0`,
`cycles: Positive = 3.0` (a cosine of `cycles` periods under a Hann window, its middle its time
zero). `FileWavelet(Model)`: `kind: "file"`, `path: Path` (two columns, time (s) increasing and
amplitude; its time zero t = 0), its samples read once into the model (its runs' keys and the
caches follow its content), its band from its spectrum as a zero-phase one's, within the modes'
grid. `AnyWavelet` holds both.

- [ ] Tests RED: a sinusoid's band about its frequency, narrower with more cycles, its lead half
  its length; a file's samples at its times, its lead its first time before 0 (none when it
  starts later, zeros up to it), its band; refusals (a file missing, times not increasing, one
  column, a band outside the grid); a line file's relative path read beside it; the upload into
  a drawing's folder and its plot.
- [ ] GREEN; slow: SPECFEM2D with a sinusoid runs and holds. The Source group: Sinusoid
  (frequency, cycles) and From a file (upload, its name, the plot). e2e. Commit.

### Task 17: Soils by santiludo under the water table (the user, 2026-12-05: "I believe we should use santiludo"; "do not let users draw things that are not physical possible like a vertical water table")

**Files:** Modify `src/synthlines/app/shapes.py`, `app/server.py`, `pyproject.toml` (sigpipe's
santiludo extra), `web/src/panels/Ground.tsx`, `edit.ts`, `model.ts`; tests beside each, vitest,
e2e.

**Interfaces:** A region's `material: Elastic | Soil` (by `kind`): `Elastic(vs, vp, rho)`,
`Soil(soil: SoilType, n: int = 9)` (sigpipe's). painted(): a soil's cells from sigpipe's
`rock_physics(PetroModel(...))` column by column: the column's runs from its surface down as its
soils (an elastic run or the background among them counted, for the soils' stress and
saturation, as the soil above it, else below), the water table's depth under the surface there
(the soils carried down to it where it lies deeper), each soil cell the profile at its centre.
Shapes refuses a water table at or above the surface, one steeper than 1 in 4, and soils without
a water table.

- [ ] Tests RED: a level soil drawing's cells rock_physics' profile on its column; Vp about the
  water's under the table, Vs and density santiludo's; a sloping table each column's own; an
  elastic body inside a soil keeps its values, the soil under it as without it; the refusals; a
  100-column soil drawing previewed under 2 s.
- [ ] GREEN; slow: SPECFEM2D on a soil drawing under a water table runs and holds, its mesh's
  size noted. The Ground panel: each region's material (Elastic: Vs, Vp, ρ; Soil: type, N). e2e.
  Commit.

### Task 18: The section draws the truth (the user, 2026-12-05: "Put the source stars at they try x z position as well as the inverted triangles"; "represent the absorbing layers and the half medium")

**Files:** Modify `src/synthlines/algorithms/mesh.py` (a shot's domain), `app/server.py`,
`web/src/Section.tsx`, `model.ts`; tests beside each, e2e.

**Interfaces:** `Domain(x0, x1, depth, absorbing: "c-pml" | "stacey", inner: (left, right,
bottom), half_space: Array)` of a shot's run (m, x along the line): its outline, its absorbing
layers' inner edges, the half-space's top (x, depth). The section: ▽ and ★ at their x and z; for
the chosen shot under SPECFEM2D, the domain's outline, its absorbing bands hatched and the
half-space shaded; under the modal generator, the half-space.

- [ ] Tests RED: a level layer's domain its mesh's (outline, inner edges, depth); the half-space's
  top the deepest boundary; a hill's ★ and ▽ on the surface.
- [ ] GREEN; e2e: a chosen shot's absorbing bands drawn past the receivers; a surface lifts the
  markers. Commit.

### Task 19: Several sources a record (the user, 2026-12-05: "we could place several sources that will light up at different times")

**Files:** Modify `src/synthlines/config.py`, `lines.py`, `algorithms/shots.py`, `fullwave.py`,
`dataio/run.py`, `app/server.py`, `web/src/Section.tsx`, `panels/Line.tsx`, `model.ts`; PACo's
fingerprint re-pinned; tests beside each, e2e.

**Interfaces:** `Firing(x_m: Finite, time_s: NonNegative = 0.0, amplitude: Finite = 1.0)` (its
depth after Task 14); `Shots.records: tuple[tuple[Firing, ...], ...] | None` (each record's
firings; not with positions_m, every, between or times_s). A record is the sum of each firing's
record alone, scaled and delayed by its time, in both generators (SPECFEM2D's runs per firing
cached and shared). The truth keeps each record's firings and each one's ShotTruth; a record of
one firing reads as a shot does today.

- [ ] Tests RED: a record of two firings the sum of their records alone, shifted; its truth each
  firing's; the refusals; a line file with records read; both generators (SPECFEM2D's stubbed).
- [ ] GREEN; the app: a record's sources placed, each its time and amplitude. e2e. PACo's
  fingerprint re-pinned, the 260 equal but the new field at its default. Commit.

### Task 20: Graded grounds by the point (found at Task 17: a soil's every cell was a layer of the mesh, its run 178_000 steps of 1.1e-5 s on 2_656 elements)

**Files:** Modify `src/synthlines/algorithms/mesh.py`, `algorithms/specfem.py`; tests in
`tests/algorithms/test_mesh.py`, `test_specfem.py`, the slow soil and validation runs.

**Interfaces:** The mesh follows a column's boundaries where Vs or density jumps by more than
`JUMP` (a share; a graded column's small steps, and a boundary where only Vp changes, as a water
table, inside its bands); `Mesh.values: Array` (elements, NGLL, NGLL, 3: density, Vp, Vs), each
element's GLL points' values: the column's at the point (r, depth), among the layers its band
spans (the material rule, per point); `dt_max_s` from each element's fastest Vp. SPECFEM2D runs
`MODEL = gll`: `DATA/proc000000_rho.bin`, `_vp.bin`, `_vs.bin` (and `_Qkappa.bin`, `_Qmu.bin`
with attenuation), Fortran unformatted records of float32 (NGLL, NGLL, elements), column-major.

- [ ] Tests RED: a graded column meshed by its jumps only (the soil drawing's bands few, its
  elements sized by its wavelengths); each element's points' values the column's there; a layered
  ground's mesh node for node as before, its points' values its layer's; the .bin files' bytes
  (record markers, float32, order); SPECFEM2D's own GLL points (SAVE_MODEL = gll, slow) ours.
- [ ] GREEN; slow: the soil drawing runs and dies away, its elements, steps and time noted against
  Task 17's; the validation runs within their bars. Commit.

### Task 21: santiludo dissolved into sigpipe, a soil's parameters shown, and a handmade soil (the user, 2026-12-05: "what if I want a handmade ground / Show the santiludo params of that predefined ground and let user complete the params for their own"; "it would maybe make sense to dissolve santiludo into sigpipe no ? since it kinda works like a pipeline already")

**Files:** sigpipe: `base/petro_model.py` (a soil's parameters, the grains' and the fluids', the
ten types' presets SOILS), `algorithms/inversion/rayleigh/petro/rock_physics.py` (new: van
Genuchten's saturation, Hill's average, the effective fluid, Hertz-Mindlin's frame,
Biot-Gassmann's velocities, in numpy), `forward.py` on it, the soil figures, `pyproject.toml` (the
santiludo extra gone); PAC and PACo: their pyproject, Dockerfiles, docs and tests (santiludo
gone); synthlines: `app/shapes.py`, `app/server.py`, `pyproject.toml`, `web/src/panels/Ground.tsx`,
`model.ts`; tests beside each, e2e. santiludo's repo untouched (its future the user's).

**Interfaces:** sigpipe: a soil's parameters (Carsel & Parrish's: the sand and clay shares, the
silt the rest; porosity; van Genuchten's α (1/m) and n; the residual water content), each of
santiludo's ten types a preset of them; a PetroModel's soils those parameters, its column's
profile rock_physics' as santiludo 0.2.0 gives it. The app's soil: a type or its own
parameters, with N and the non-slipping fraction; the panel shows the type's parameters, and
editing one makes the soil the user's own.

- [ ] Tests RED: sigpipe: rock_physics on each of the ten types, wet and dry, kk 1 to 3, equal to
  santiludo 0.2.0's (pinned before it goes); a handmade soil's profile moves with its
  parameters; the refusals (shares over 1, porosity outside 0 to 1). synthlines: a drawing's
  handmade soil painted as rock_physics gives it; the panel shows a type's parameters, and an
  edited one makes the soil its own (e2e).
- [ ] GREEN; PAC's petro inversion through sigpipe unchanged (its tests). Commit in each repo.
