# synthlines phase 3: the drawing app — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `synthlines draw FOLDER [--start FILE]` opens a small window where a person draws a ground section, places the line on it and writes the grid, the line's file and the mesh, so that `synthlines make FOLDER/line.yaml out/` makes the line on that ground.

**Architecture:** A new layer `synthlines.app`, between `dataio` and `cli`. Its logic is plain functions on frozen Models, tested without a window: `shapes` (the regions, their editing, the grid they paint), `meshes` (a shot's meshes, which are fullwave's own, and their checks), `folder` (a drawing's folder: start, open, save) and `figure` (the section drawn on a matplotlib Figure, tested on Agg). `window` is thin Tk wiring over them. fullwave and specfem expose what the app needs (a shot's parts and meshes, the run's time step, its damping, its mesh files) without changing a run's bytes.

**Tech Stack:** Python 3.14, numpy, pydantic (sigpipe's `Model`), Tkinter (stdlib), matplotlib (TkAgg in the window, Agg in tests), pytest.

**Spec:** `PACo/docs/superpowers/specs/2026-12-04-synthlines-design.md`, "The app" (phase 3).

## Global Constraints

- Python `>=3.14,<3.15`. uv always without syncing (`uv run --no-sync`). Commits local on `agent/workflow`, with no Co-Authored-By line.
- The app adds only Tkinter and matplotlib. Declare matplotlib in the dependencies. `synthlines make` never imports tkinter.
- synthlines imports sigpipe alone and names no workflow or application. It has one kind of data class (sigpipe's `Model`), and its layers import only below: `app` sits after `dataio`, `cli` last.
- Every drawing gives a valid grid. Regions fill in drawing order, and layers reach down to their base, so no cell is left empty. This is checked before saving. A failing check is shown, never hidden.
- A run's files stay byte for byte what they were (the cache, the validation's numbers).
- pyright 0, ruff clean, numbers grouped by thousands, `--basetemp` under `~/tmp`.

## Review Focus

1. A drawing that leaves cells empty (its deepest layer removed, its section deepened under it) must be refused at save before any file is written, and shown in the grid's check.
2. A layer's point dragged past its neighbours or above the surface keeps the base a line in x order, at depth 0 or below.
3. A saved folder must reopen as the same drawing and line, and its `line.yaml` makes the line on the saved grid (a path relative to it).
4. A mesh that fails a check, or that the mesher refuses, must be shown: never raised out of the window, never hidden.
5. The mesh shown and saved for a shot is the one the generator runs for that shot.

---

### Task 1: What the app needs from fullwave and specfem

**Files:** Modify `src/synthlines/algorithms/fullwave.py`, `src/synthlines/algorithms/specfem.py`. Test `tests/algorithms/test_fullwave.py`, `tests/algorithms/test_specfem.py`.

**Interfaces (produces):**
- `fullwave.Part(Model)`: `shot: int`, `receivers: Array` (indices), `stations: Array` (m from the shot along its mesh), `side: Literal[-1, 0, 1]` (a side to the left or right, or a section).
- `fullwave.shot_parts(sources, receiver_x, axisymmetric: bool) -> list[Part]`.
- `fullwave.along(ground, x, side) -> ColumnAt`.
- `fullwave.part_mesh(column_at, stations, wavelet, settings) -> Mesh`.
- `specfem.steps_a_sample(mesh, sampling_hz, settings) -> int`: ValueError above the stable step, as `prepare`'s.
- `specfem.pml_damping(mesh, settings) -> float`.
- `specfem.mesh_files(mesh) -> dict[str, str]`.

`synthesize_shots` and `prepare` are built on these.

- [ ] **Step 1:** Record the keys of every run that `synthesize_shots` asks for, with the stub, before the change. Cover both modes and a ground that is one column as well as one that changes. Keep them in the workspace.
- [ ] **Step 2:** Write the tests.
  - `test_a_shots_parts_are_its_sides_or_its_section`: an interior shot has two sides, an end shot one; plane strain gives one section, its stations signed; a receiver at the shot reads +half a spacing.
  - `test_steps_a_sample_hold_the_stable_step`: dt = 1/(fs·steps) ≤ dt_max; with the settings' step it is ≤ that step; above dt_max it is refused.
  - Run them: they fail.
- [ ] **Step 3:** Make the change. Run the tests: they pass. Recompute Step 1's keys: they are equal. Commit "fullwave's parts and meshes, specfem's time step, damping and mesh files, public for the app".

### Task 2: The shapes

**Files:** Create `src/synthlines/app/__init__.py` and `src/synthlines/app/shapes.py`. Modify `tests/test_homogeneity.py` (`LAYERS` gains `"app"` before `"cli"`). Test `tests/app/test_shapes.py`.

**Interfaces (produces):**
- `Region(Model)`:
  - `name: str`, `kind: Literal["layer", "body"]`, `points: tuple[tuple[float, float], ...]` (x along the line, depth; m), `vs`, `vp`, `rho`.
  - A layer holds the samples above the line through its points (flat past its ends): a sample on it is below. It has 1 point at least, x increasing. A body holds the samples inside its outline (3 points at least).
  - Its values pass `columns.column`'s checks.
- `Shapes(Model)`: `span_m: tuple[float, float]`, `depth_m`, `cell_m: tuple[float, float]` (across, down), `background: GridFile | SectionFile | None`, `regions: tuple[Region, ...]`. The first region is on top: a cell takes the first region that holds its sample, else the background.
- `axes(shapes) -> tuple[np.ndarray, np.ndarray]`: positions, and elevations as `to_grid`'s.
- `background_cells(shapes, folder) -> np.ndarray | None`: (3, x, z) of Vs, Vp and density.
- `painted(shapes, under) -> np.ndarray`: NaN where no region and no background holds a cell.
- `shapes_grid(shapes, folder) -> VelocityGrid`: ValueError naming the empty cells' count and extent.
- Editing: `add_region(shapes, region, at)`, `remove_region`, `move_region(shapes, i, by)`, `edit_region(shapes, i, **changes)`, `add_point(shapes, i, point)` (a layer's in x order, a body's where it lengthens the outline least), `move_point(shapes, i, k, point)` (a layer's x kept between its neighbours', depth ≥ 0), `remove_point`, `nearest_point(shapes, point, scale, within) -> tuple[int, int] | None` (scale: m per pixel across and down).
- `History(Model)`: `now`, `past`, `did(shapes) -> History`, `undone() -> History`.
- `blank(line) -> Shapes`: one layer reaching the bottom.
- `from_layers(layers, line) -> Shapes`: each layer a region, the top one first, its base flat across the span.

- [ ] **Step 1:** Write the tests.
  - `test_a_layer_holds_the_samples_above_its_base`
  - `test_a_body_holds_its_inside`
  - `test_the_first_region_is_on_top`
  - `test_regions_cover_the_background`
  - `test_an_empty_cell_is_refused_by_the_grid`
  - `test_a_layers_point_keeps_its_order_and_the_surface`
  - `test_a_bodys_point_goes_where_it_lengthens_it_least`
  - `test_a_region_keeps_its_least_points`
  - `test_values_a_column_refuses_are_refused`
  - `test_undo_gives_the_drawing_before`
  - `test_a_blank_drawing_fills_every_cell`
  - `test_layers_drawn_give_their_columns`: `GridGround(shapes_grid(...))`'s column at each position equals the layers' at the grid's step.
  - Run them: they fail.
- [ ] **Step 2:** Implement. Run the tests: they pass. Commit "The app's shapes: regions painted on a grid, edited, undone".

### Task 3: A shot's meshes and their checks

**Files:** Create `src/synthlines/app/meshes.py`. Test `tests/app/test_meshes.py`.

**Interfaces:**
- Consumes: Task 1's `shot_parts`, `along`, `part_mesh`, `steps_a_sample` and `pml_damping`.
- Produces:
  - `shot_meshes(ground, line, shot) -> list[tuple[Part, Mesh]]`: the meshes of the line's shot `shot` (from 0), each part as fullwave meshes it.
  - `Check(Model)`: `name`, `found`, `holds`.
  - `grid_check(cells) -> Check`.
  - `mesh_checks(meshes, line) -> tuple[Check, ...]`:
    - points per S wavelength at the top frequency: the least over the elements, (NGLL - 1)·Vs/(top_hz·size), size being an edge's largest extent across or down. It holds at `mesh.PPW` or more, the validated value.
    - the time step: the run's, against the mesh's stable one, with the steps of the record and the cost at 3 µs an element and step. It fails where the settings' step is refused.
    - the absorbing layers: their thickness in elements (it holds at `PML_ELEMENTS` or more) and in metres beside and below, the damping, and `k_max_pml`.

- [ ] **Step 1:** Write the tests.
  - `test_a_shots_meshes_are_the_generators`: they are equal to `part_mesh` of `shot_parts`, in both modes.
  - `test_a_layered_drawings_mesh_holds_its_checks`
  - `test_each_check_fails_where_its_setting_is_below_the_validated`: `points_per_wavelength` 4, a `time_step_s` above the stable one, `pml_elements` 2.
  - `test_the_grid_check_counts_empty_cells`
  - Run them: they fail.
- [ ] **Step 2:** Implement. Run the tests: they pass. Commit "A shot's meshes, the generator's, and their checks".

### Task 4: A drawing's folder

**Files:** Create `src/synthlines/app/folder.py`. Modify `src/synthlines/dataio/run.py`, so that `write_line_file(file, path)` is public and used by the truth. Test `tests/app/test_folder.py`.

**Interfaces (produces):**
- `SHAPES_FILE = "shapes.yaml"`, `GRID_FILE = "grid.hdf5"`, `LINE_FILE = "line.yaml"`, `MESH_FOLDER = "mesh"`.
- `begin(folder, start: Path | None) -> tuple[Shapes, LineFile]`:
  - a folder holding a drawing is opened (a start is refused there), and a folder holding other files is refused;
  - otherwise the drawing starts blank or from `start`:
    - a line file (`.yaml`): its line, and its ground, either layers drawn as regions, or a grid or a section as the background; a drawn ground is refused, naming its run's truth grid;
    - a grid (`.hdf5`), or a sigpipe section (`.csv`), as the background.
  - The line's ground is `GridFile(GRID_FILE)`.
- `save(folder, shapes, line, shot) -> None`:
  - First it makes the grid and the shot's meshes; a refusal writes nothing.
  - Then it writes `SHAPES_FILE`, `GRID_FILE`, `LINE_FILE` (its ground the grid beside it) and `MESH_FOLDER/<shot>-<side>/` (each mesh's files), replacing its own files.

- [ ] **Step 1:** Write the tests.
  - `test_a_saved_folder_opens_as_it_was`
  - `test_a_saved_line_makes_its_line_on_the_drawn_ground`: `make_line(read_line_file(...))`, modal; the truth's column under a receiver is the drawing's.
  - `test_nothing_is_written_where_a_cell_is_empty`
  - `test_a_start_is_read_from_a_line_a_grid_or_a_section`
  - `test_a_drawn_ground_and_an_occupied_folder_are_refused`
  - Run them: they fail.
- [ ] **Step 2:** Implement. Run the tests: they pass. Commit "A drawing's folder: started, opened, saved".

### Task 5: The figure, the window and the command

**Files:** Create `src/synthlines/app/figure.py` and `src/synthlines/app/window.py`, and `docs/app.md`. Modify `src/synthlines/cli.py`, `pyproject.toml` (matplotlib) and `README.md`. Test `tests/app/test_figure.py`, `tests/app/test_window.py` (skipped without a display) and `tests/test_run.py`.

**Interfaces:**
- Consumes: Tasks 2 to 4.
- Produces:
  - `figure.mesh_segments(x, part, mesh) -> np.ndarray` (k, 2, 2): edges in the section's (x, depth), a left side mirrored.
  - `figure.draw(figure, shapes, cells, line, *, selected, meshes) -> Axes`: Vs, the regions' lines and points (the selected one marked), the receivers and shots, the mesh's edges.
  - `window.run(folder, shapes, line) -> None`:
    - the regions' table (name, kind, Vs, Vp, density), its values typed;
    - click to add a point to the selected region, drag one to move it, right-click to remove it, Ctrl+Z to undo;
    - the line's receivers, spacing, shots, band, mode and shot;
    - the buttons Grid, Mesh and Save, with the checks under the section, failing ones in red;
    - every refusal shown in its status line.
  - `synthlines draw FOLDER [--start FILE]`: `begin`'s refusals exit 2 on stderr; the window is imported only there.

- [ ] **Step 1:** Write the tests.
  - `test_a_left_sides_edges_lie_left_of_the_shot`
  - `test_the_figure_draws_a_drawing_and_its_mesh`: Agg; a PNG written and looked at.
  - `test_draw_refuses_as_begin_does`, in test_run.py, with `window.run` replaced.
  - `test_the_window_edits_undoes_and_saves`: skipped without `DISPLAY`.
  - Run them: they fail.
- [ ] **Step 2:** Implement. Write docs/app.md (the folder's files, the regions' rules, the checks) and README's "Draw a ground". Run the tests: they pass. Commit "synthlines draw: the window over the app's logic".
