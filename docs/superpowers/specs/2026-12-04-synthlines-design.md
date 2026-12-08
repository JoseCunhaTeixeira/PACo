# synthlines: modelling seismic lines on sigpipe

2026-12-04. Design, approved by the user the same day, and revised after sigpipe's homogeneity design (`sigpipe/docs/superpowers/specs/2026-12-04-homogeneous-sigpipe-design.md`, approved): its `Model` and its `VelocityGrid`. One plan per phase follows it.

## Why

PACo's synthetic generator (`paco.synthetic`) serves only PACo's workflow. The user wants to model waves for other applications too, in "a real modelling repo using SPECFEM2D" of its own: synthlines. sigpipe is the SDK every one of the user's repos builds on ("it gives the guidelines in terms of code architecture and objects to use"). So synthlines models grounds, shots and dispersion curves as sigpipe's objects, and PACo uses them to evaluate its workflow.

## Goals

- One repo, `synthlines` (`/home/josty/Documents/Work/code/synthlines`), beside sigpipe, PAC and PACo, holding both generators:
  - the modal generator: today's `grounds`, `modes`, `lines`, `shots`, `passive` and `noise` modules (about 3,100 lines);
  - the SPECFEM2D generator: the agent's `mesh`, `specfem` and `fullwave` modules (PACo branch `agent/fullwave-synthetics`, about 1,100 lines).
- Both rewritten on sigpipe's objects and layout, not moved (the user's choice).
- A line set up by a YAML file and a command, `synthlines make line.yaml out/`. Python reads the same file into the same objects.
- 2D grounds as a grid: vs, vp and rho on an x–depth grid.
- SPECFEM2D's own settings in the file.
- A small, robust and frugal app that draws the ground, places the line, and writes the grid and the mesh.
- PACo's library, yardstick and scoring stay in PACo, ported onto synthlines.

## Non-goals

- 3D.
- Topography: a section's profiles hang from a flat surface.
- A page in PAC. PAC is unchanged.
- Passive records from SPECFEM2D: passive stays modal.
- Other sources, such as the trains of the `synthetics` repo. That repo is aligned on sigpipe in its own turn.
- sigpipe's other SDK work (a guide to building on it, plug-in slots for santiludo and silex): the next project.
- A public release. Only the user builds on these repos.

## Anti-goals

- Records that change between runs: a file and its seed give the same records, bit for bit.
- Workflow code in synthlines or sigpipe. Scoring PACo's choices stays in PACo.
- sigpipe importing synthlines, or any other repo built on it.
- Losing what the old code was validated for. The rewrite is proven against the old code before the old code goes.

## Constraints

- Python `>=3.14,<3.15` and the MIT licence, as sigpipe. uv throughout, always with `UV_NO_SYNC=1`.
- Dependencies:
  - synthlines depends on sigpipe the way PACo does (an editable path dependency, with sigpipe-core as PACo gets it);
  - PACo depends on synthlines the same way;
  - the app adds only Tkinter (stdlib) and matplotlib;
  - SPECFEM2D's `xmeshfem2D` and `xspecfem2D` come from a folder named by an environment variable, as `PACO_SPECFEM2D` does today.
- Commits stay local, and no remote is created.
- sigpipe is not changed while the SPECFEM2D agent runs, since its runs use sigpipe's working tree.
- sigpipe's `algorithms/inversion/rayleigh/seismic/forward.py` holds an unstaged change made by someone else. The forward model's changes wait for the user's call on it.

## Approaches

1. **Move, then grow.** Move the modules unchanged, so records stay the same bit for bit, then shift them onto sigpipe's objects piece by piece. The safest; for a while the inside keeps today's types.
2. **Rewrite on sigpipe's objects (chosen by the user).** New code on sigpipe's objects throughout, with the physics ported from today's modules and PACo's library ported in one step. The cleanest result, but in one big step: records are harder to prove unchanged, and the agent's validated code is rewritten.
3. **A thin synthlines wrapper over code left in PACo.** Ruled out: the generator would stay in the workflow's repo.

The rewrite's risk is met by recording the old code's outputs as references and matching them (see Checks).

## Design

### What sigpipe gains

Only what more than one repo uses, sigpipe included, goes into sigpipe; each addition is generic and holds no workflow. The profile writer is used by synthlines alone, so it stays there, and moves to sigpipe once a second repo needs it (the user, 2026-12-04). The grid is sigpipe's own `VelocityGrid`: sigpipe already has one for its sections, and keeps one class per concept.

- **`Model`**, the one base of every data class, comes with sigpipe's homogeneity plans, built before synthlines: synthlines' classes and its config derive from it.
- **The forward model of a VelocityModel** can use the model's own Vp and density, as an option: today's callers keep the fixed Vp/Vs ratio, and their results don't change. It gives several modes in one call, with their group velocities: what the modal generator takes from sigpipe-core directly today. The forward model is already sigpipe's physics.

### synthlines' layout, after sigpipe's

- **`grounds`**: a ground gives its exact column under any x (a VelocityModel) and renders onto a grid. There are four kinds:
  - 1D layers;
  - a grid, on sigpipe's `VelocityGrid` (positions and elevations, vs, and the optional vp and rho the homogeneity design adds):
    - made from a VelocityModel (the same at every x) or a VelocityModelsSection;
    - gives its column at any x as a VelocityModel;
    - saved in HDF5, as sigpipe saves sections;
  - a section, for instance one PAC inverted;
  - a drawn line ground: today's families and lateral changes (varying, fault, channel), dry (the user, 2026-12-08: elastic grounds are dry).

  Columns stay exact wherever the ground knows them, so the truth isn't cut to a grid's cells.
- **`algorithms`**: the physics, on arrays and sigpipe objects:
  - modes along a path;
  - the modal shot (the Hankel sum with its near field, body waves and air wave);
  - passive noise fields and vehicles;
  - noise and bad traces;
  - SPECFEM2D's mesher, run files and runner, and the plane-strain correction.
- **`transformers`**: sigpipe Transformers, composed with `>>`. There are two kinds:
  - modellers take Acquisitions (a shot's source and receivers) and give Streams: modal shots, SPECFEM2D shots and passive records. The ground and the physics are their parameters;
  - perturbations take Streams and give Streams: white or band-limited noise, bursts, spikes, bad traces, trigger errors.
- **`config`**: the file's models (on sigpipe's `Model`), their defaults, and loading the YAML with sigpipe's config machinery, its errors explained the same way.
- **`dataio`**: writes a run, that is, the PAC profile and its truth. The profile writer uses sigpipe's profile file names, and a test reads what it writes back with sigpipe's loader.
- **`cli`**: `synthlines make line.yaml out/` and `synthlines draw [shapes]`.
- **`app`**: the drawing app.

**Randomness.** A drawn ground takes today's draws from the line's seed, in today's order, so the library's grounds don't change and neither does its truth. Every other random part (bad traces, shot times, traffic, noise) draws from its own stream, spawned from that seed with numpy's `SeedSequence`.

### The file

One YAML file sets up a line. Every key has a default except the ground, and unknown keys are errors. The builder names the keys, and each of today's 23 `LineSpec` options has a place:

- `ground`: 1D layers written in the file, a grid file, a section file, or a drawn ground (family, lateral change, seed).
- `mode`: active, passive or passive-active, with the passive noise field and traffic.
- `receivers`: count and spacing.
- `shots`: every n receivers or at given positions, at the receivers or between them.
- `record`: duration and sampling.
- `source`: the wavelet and the content (modes, body waves, air wave, Q).
- `noise`: SNR and band, bursts, spikes, bad traces, trigger errors, the clean twin, the noise draw.
- `generator`: modal or specfem2d.
- `specfem2d`: the modal generator ignores this section. Each setting has a default taken from the model:
  - the run mode, axisymmetric or plane strain;
  - the element size, from the slowest wavelength at the top frequency;
  - the time step, from the mesh;
  - absorbing layers on the open sides, damped as the agent found stable (vpmax/vs_min times less, `K_MAX_PML` 5);
  - any other Par_file entry, passed through as given.

### Outputs

`synthlines make` writes `out/`: a PAC profile (MiniSEED records, receiver and source positions) with its truth beside it.

- The ground: its grid, and its column under each receiver.
- The true dispersion curves under each receiver, modes 0 to 2, as a DispersionCurvesSection. The truth averaged along a path (a window, or a shot to a receiver) comes from synthlines' functions in Python, as PACo's scoring takes it today.
- Each trace's body-wave and air-wave onsets, as TraceArrivals carried on the Streams.
- Each mode's surface-wave windows, the shot times and the traffic. sigpipe has no objects for these, so they go in one small file of synthlines' own, along with anything sigpipe cannot save yet.

From Python, the same run returns all of this as sigpipe objects in memory.

### The two generators

- **Modal:** today's physics (the `shots` module's choices), on the ground's columns along each path.
- **SPECFEM2D:** meshes the ground's grid in one of two modes:
  - axisymmetric, as built: a vertical point force on the axis, each side of the shot meshed on its own from the ground along that side. A change along the line therefore becomes a ring around the shot;
  - plane strain, new: the section is meshed whole with a line source, and its records are corrected to a point source's.

  In both modes, the elements take their properties from the grid. Their edges follow the ground's horizontal interfaces where it has them, so 1D grounds keep the accuracy the agent validated (how is the builder's call). As the agent does, records are scaled to the modal shot's level, and the truth is the modal one's. The agent's run cache and parallel runs carry over, with their environment variables renamed.

### The app

`synthlines draw` opens a Tkinter window around a matplotlib section, with no other dependency.

- Regions sit in a table (name, vs, vp, rho). Each region is a layer's base (a line of points) or a body (an outline). You click to add points, drag to move them, type values in the table, and can undo.
- You start blank, or from a PAC section, a grid or 1D layers.
- The line sits on the section, with its receivers and shots.
- Three buttons:
  - grid;
  - mesh: the whole section in plane strain, or a chosen shot's in axisymmetric;
  - save: writes the shapes (a small readable file the app reopens), the grid, the line's file and the mesh.
- The mesh's checks show under it: points per wavelength at the top frequency, the time step, the absorbing layers. A failing check is shown, never hidden.

**Robustness.** Every drawing gives a valid grid. Regions fill in drawing order, and layers reach down to their base, so no cell is left empty; this is checked before saving. The app's logic is plain functions, tested without a window.

### PACo

- `paco.synthetic` keeps the library (260 lines, seeded 2026), the yardstick and the scoring, ported onto synthlines. Its other modules are deleted once the checks pass.
- The library's lines become synthlines line models, built in Python with drawn grounds.
- The tests and scripts that use the generator (9 test files under `tests/synthetic`, `tests/test_qc_images.py`, 3 scripts) are ported. The generator's own tests move to synthlines.
- The agent's PACo branch isn't merged. Its code stays the SPECFEM2D reference until synthlines matches it; after that, the user decides what happens to the branch.

## Checks

- **Before the port**, record the old code's outputs on a set of specs as references:
  - the modal ones from PACo's modules, including the smoke lines;
  - the SPECFEM2D ones from the agent's worktree;
  - step 1's yardstick on today's library, as the baseline.
- **The new code is compared with those references:**
  - the truth (true curves and onsets): equal, to the solver's precision;
  - clean records (no noise), given the reference's drawn values (shot times, traffic, bad traces): equal within a tight tolerance, stated in the tests;
  - the draws themselves: the same statistics (noise level and band, counts, spreads), not the same values.
- **The library:** step 1's yardstick runs on the 260 lines from synthlines' records and is compared with the baseline line by line. Every line whose result changes is reported. If the changes move step 1's rules (its spec, and `docs/gates/S2_rules.md`), those rules are re-checked.
- **SPECFEM2D, axisymmetric:** the agent's validation (its `docs/fullwave.md`) re-runs on synthlines, with every number inside the spread that validation reported.
- **SPECFEM2D, plane strain:** checked the same way on 1D grounds, after its correction.
- **Determinism:** the same file and seed, run twice, give the same records bit for bit.

## Phases, one plan each

1. **The modal generator.** sigpipe's addition (the forward model's option), the modal generator, the file, `synthlines make`, and PACo ported. This phase starts once sigpipe's two homogeneity plans are done, and the user has ruled on sigpipe's unstaged forward change.
2. **SPECFEM2D on the grid:** both modes, their settings and their validation.
3. **The app.**

## Left to the builder

- names: modules, classes, the file's keys;
- the tolerances;
- the mesher's internals;
- the form of the plane-strain correction, validated as in Checks;
- the app's widgets.
