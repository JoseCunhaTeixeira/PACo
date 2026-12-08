# synthlines' web app, compute and Docker — design

Status: the user's request of 2026-12-05, under the synthlines design
(`PACo/docs/superpowers/specs/2026-12-04-synthlines-design.md`) and phases 1 to 3. The calls
marked "(mine)" are the builder's, under the user's "decide yourself, ask only when blocked".

## Intent

The user: "Make a modern interface interactive and simple to use. Also make a docker image so
people can use it without installing everything. And deal with the cpu/cores and gpu (Nvidia amd
Apple) options usages. I need to be able to place every receiver and shot and draw the interfaces
like you did (smooth not smooth) and any object like a round etc for an anomaly."

synthlines is for modelling lines for MASW and other applications, by the user and by others who
should not have to build SPECFEM2D, the Rust core and a Python environment to try it.

## Goals

1. **A browser app**, `synthlines app [folder]`, in place of the Tk window: draw a section (layers
   whose interfaces are smooth or straight; bodies as circles, ellipses, rectangles and outlines,
   smooth or straight; each region its Vs, Vp and density), place every receiver and shot (click,
   drag, type, or fill a row at a spacing), set the record, the source and the noise, check the
   meshes, make the line (modal or SPECFEM2D) with its progress and a stop, see its gathers, and
   keep it all in its folder (shapes.yaml, line.yaml, grid.hdf5, the run).
2. **Receivers and shots anywhere**: the line's file takes the receivers' positions
   (`receivers.positions_m`; the shots' exist already), and both generators honour them.
3. **Compute**: the CPU's cores (runs at once, the modal shots too) and, for SPECFEM2D, the GPU:
   NVIDIA through SPECFEM2D's own CUDA code, AMD through that code translated to HIP (AMD's
   hipify), within SPECFEM2D's GPU limits (below). Found by itself and chosen in the app, the
   command and an environment variable; never in the line's file, whose records do not depend on
   it.
4. **Docker**: images `synthlines:cpu` (linux/amd64 and linux/arm64), `synthlines:cuda` and
   `synthlines:rocm`, SPECFEM2D built in, the app on port 8000, the user's folder mounted. One
   `docker run` each.

## What the hardware allows (found 2026-12-05)

- SPECFEM2D 8.1.0, and its devel branch on 2026-12-01: GPU through CUDA alone; its GPU mode
  refuses the axisymmetric mode and C-PML in elastic media. A GPU run is therefore plane strain
  with Stacey's absorbing boundaries; an axisymmetric run (a point source, the validated mode)
  stays on the CPU.
- SPECFEM++ (Kokkos) runs CUDA and HIP but has no attenuation and calls itself not ready: not
  used.
- Apple Silicon: a Linux container on a Mac reaches no GPU, and SPECFEM2D has no Metal backend:
  the CPU's cores, natively or in the arm64 image.
- Here: AMD Ryzen 5 7500F (12 threads) and a Radeon RX 9070 (gfx1201, `/dev/kfd` present): the
  CPU and AMD images are tested here; the CUDA image is built, not run.

## Approaches

1. Keep the Tk window and polish it: not modern, and a container has no display.
2. **A browser app served by synthlines (chosen, mine)**: FastAPI and React with TypeScript and
   Vite, PAC's stack; the same locally and in Docker (a port).
3. A desktop app (Electron, Qt): heavier, nothing gained over 2.

## The app

- `synthlines.app.server` (FastAPI): the folder, the drawing checked, the regions' sampled curves
  and the painted grid to draw, the meshes' checks, the runs as jobs (progress, stop), the
  gathers; the built front end served from the package. The browser holds the drawing, its edits
  and their undo (mine: a drag redraws at once, no round trip per edit kept on the server).
- `synthlines/web/` (React, TypeScript, Vite): one page; the section in SVG (the painted grid,
  the regions, their points, receivers, shots; zoom, pan, snap), a toolbar, a side panel (the
  regions and their values; the line: receivers, shots, record, source, noise; the generator and
  the compute), and the checks, runs and gathers below.
- The regions (mine): layer (smooth: the monotone cubic through its points, PCHIP, no overshoot);
  outline (closed; smooth: the centripetal Catmull-Rom curve through its points); circle; ellipse
  (its angle); rectangle. The server samples every curve, the grid's geometry, and the browser
  draws what it gets, so the drawing is the ground.
- Removed: the Tk window and its figure, and `synthlines draw`.

## Compute

- `synthlines.compute`: `Compute` (device `cpu`, `cuda` or `hip`; `workers`, runs at once), what
  is found (cores, GPUs, SPECFEM2D's build), and the choice from the app, the command
  (`--device`, `--workers`) or `SYNTHLINES_DEVICE` and `SYNTHLINES_WORKERS`.
- The modal shots go `workers` at once (processes), as SPECFEM2D's runs already do.
- `specfem2d.absorbing`: `c-pml` or `stacey` (plan A, Task 9: the default the one that holds);
  a GPU run needs plane strain and Stacey (refused otherwise, with the reason).

## Docker

- Multi-stage: Node (the front end), Rust (sigpipe-core 0.2.0 from `sigpipe/core`), the
  compilers (SPECFEM2D: CPU; CUDA; HIP), Python (uv, sigpipe, synthlines).
- Built from the folder holding `sigpipe/` and `synthlines/` (`synthlines/docker/build.sh`).
- `docker run --rm -p 8000:8000 -v "$PWD:/work" synthlines:cpu`, then http://localhost:8000;
  NVIDIA adds `--gpus all`, AMD `--device /dev/kfd --device /dev/dri --group-add video`.
- Publishing the images to a registry is the user's call.

## Not now

The modal generator on a GPU (its shots go on the cores instead); SPECFEM++; 3D.

## Order

1. Plan A: receivers anywhere, the compute choice on the CPU, the app (server, front end), the
   Tk window removed.
2. Plan B: Stacey validated, SPECFEM2D's GPU builds (CUDA, HIP), the Docker images.
3. PACo (task #29): SPECFEM2D lines in the workflow's evaluation beside the modal library.

## The user's feedback on the app (2026-12-05)

The user, verbatim: "Better to have two tabs one for the fast the other for specfem modeling
because I want to have any option possible in specfem, like water table, sicielesticity, pml and
all that kind of stuff / Also it would be nice to draw whatever I want / I prefer the gather as a
wiggle do not hesitate to use what is already in pac / If it is not too complicated you could
also add topography / And really look how the representations are done in pac and follow the
same guidelines / but you selection fast and specfem run is also cool, maybe no ned for two tabs"

And: "also keep in mind that we might use the specfem 2d modeling in syhtlies for full waveforem
imversion in the futur, it shoud be easily adatable"

What it becomes (my calls, under "decide myself"):
- One Run panel, as now: the generator chosen (modes or SPECFEM2D), SPECFEM2D's options grouped
  under it: the mesh (mode, points per wavelength, time step), the absorbing boundaries (C-PML:
  thickness, stretch, damping; or Stacey), the attenuation (viscoelastic or elastic, Qκ apart
  from Qμ, the standard linear solids), the source (a vertical or horizontal force, or an
  explosion) and any other Par_file entry. What the receivers record (displacement, velocity,
  acceleration) is the line's, for both generators.
- PAC's look: its tokens (light and dark), Inter, its components (cards, segmented controls, the
  plots' tools, fields, callouts, badges) and its hero on the start page; the section and the
  gathers drawn as PAC draws them: Vs in cividis with PAC's colour bar, "Position (m)" and
  "Elevation (m)", receivers ▽ and the shot ★ in PAC's blue; the gathers as wiggles, positive
  lobes filled, a gain (Ctrl+wheel), each trace to its peak or all to the gather's, zoom and pan.
  Copied into `synthlines/web`, each file saying it is adapted from PAC's (synthlines does not
  depend on PAC). The section stays an SVG (an editor's handles), the gathers a canvas.
- No freehand pen (the user, 2026-12-08: removed): regions, the surface and the water table are
  drawn by their points.
- The water table: a drawn curve, the soil regions' (their rock physics under it); an elastic
  region is dry (the user, 2026-12-08: "You either model elastic models dry, or you model soil models with water table that are converted to elastic models through santiludo code"). A water table with no soil region is refused (nothing reads it). Both
  generators.
- Topography: a drawn surface, no ground above it; each grid column's ground is the surface there
  and its column starts at it (its position's z, sigpipe's top elevation); receivers and shots
  stand on it. SPECFEM2D's mesh follows it (no steeper than 45°, flat beside and under the
  absorbing layers), its stations and source on it; the modal generator takes each column below
  its own surface, at its x (an approximation, said in the docs).
- SPECFEM2D's mode (a side agent's note, 2026-12-05): plane strain by default, the drawn section one
  model for every shot (a circle a tube across the line, both sides of a shot seen, the shared model
  FWI needs, the GPU's mode; its records already turned into a point source's); axisymmetric stays,
  exact for flat layers, its shapes rings around each shot (the app says so where the ground varies).
- Full-waveform inversion later: SPECFEM2D stays a library of runs, a run's files from the mesh,
  the model on it, the source, the stations and the typed settings (Par_file entries written over
  one template), `simulate(runs)` their seismograms. Adjoint runs (SIMULATION_TYPE 3, SAVE_FORWARD,
  adjoint sources, kernels) and a model on the GLL points (MODEL = gll) add to it, not rewrite it;
  Stacey is the boundary SPECFEM2D's adjoint runs reconstruct cheaply.
- The absorbing default: the one that holds, measured on the full-wave evaluation set's grounds
  (C-PML grew without bound on two of eleven) and against the modal generator on phase 2's
  validation grounds, within that validation's tolerance.
- Not now: Q by region (sigpipe's columns would carry Q and the modal generator weigh each mode
  by its sensitivity), fluid regions (Vs = 0), the horizontal component, cavities (holes in the
  mesh).

### Source functions and buried positions (2026-12-05, later)

The user, verbatim: "We should be able to change the source function (maybe carry some of them)
/ Also place the sources or the sensors underground , I believe it is possible on specfem2d".

- The source's wavelet becomes a choice: today's band wavelet (a sharp blow, the default), a
  Ricker, an Ormsby, a Klauder (a vibroseis sweep's autocorrelation); both generators take any of
  them, SPECFEM2D's force its causal half-integral as today (the plan's Task 13).
- A shot or receiver may lie below the surface, at a depth of its own: SPECFEM2D's (its SOURCE
  off the surface, its STATIONS at depth); the modal generator sums its modes at the surface and
  refuses a depth (the plan's Task 14).

### The waves watched (2026-12-05, later)

The user, verbatim: "Do you think we could also be able to watch the waves propagating the in an
interactive timelapse ?" SPECFEM2D dumps the whole field every few time steps
(`output_wavefield_dumps`, binary: the GLL points once, then each frame's field); the app plays
those frames for a chosen shot over the section, with its time slider, and the gather's time line
in step. The modal generator has no field inside the ground: the time-lapse is SPECFEM2D's (the
plan's Task 15).


### More sources, soils and the section's truth (2026-12-05, evening)

The user, verbatim: "And also sinusoids with number of cycles and frwq / Also being able to use a
source file that users have / Si you think you would be able to incorpore santiludo into the
modal or specfem2d / Just a curiosity since we are talking about water table, I do not know you
you are able to model it / Yep I do not know how you were planing to add water table to both
modelers but I believe we should use santiludo / And do not let users draw things that are not
physical possible like a vertical water table / Put the source stars at they try x z position as
well as the inverted triangles (untilike in paC that is only a representation) / And represent
the absorbing layers and the half medium to users to see in the reprsentati / I do not know if
one source is one shot for you, postlude yes in masw / But since synthlines should be more
generic we could place several sources that will light up at different times"

- Two more source functions in both generators: a sinusoid (its frequency and number of cycles:
  a tone burst under a Hann window, read from its middle) and the user's own file (time and
  amplitude; its band read from its spectrum) (the plan's Task 16).
- Soils by santiludo, the user's package, run through sigpipe's PetroModel and rock_physics. A
  region's material is elastic (Vs, Vp, ρ given) or a soil (sigpipe's SoilType and N); a soil's
  Vp, Vs and ρ come column by column from santiludo's chain (van Genuchten, Hertz–Mindlin,
  Biot–Gassmann) under the drawn water table, and both generators see them through the grid. An
  elastic region is dry, whatever the water table. SPECFEM2D's
  poroelastic solver is not used: it needs porosity, permeability, viscosity and tortuosity per
  material, and its slow P wave a far smaller time step (the plan's Task 17).
- What is not physical is refused: a water table at or above the surface, or steeper than 1 in 4
  (santiludo takes each column hydrostatic, as Dupuit's gently sloping table is); a buried shot
  or receiver above the surface (Tasks 17, 14; Task 12's tools keep within them).
- The section draws the truth: the ★ and ▽ at their x and z (on the surface or buried); for the
  chosen shot, SPECFEM2D's domain, its absorbing layers (C-PML, or Stacey's margin) and the
  half-space under the drawn ground; the modal generator's half-space (the plan's Task 18).
- A record may hold several sources, each firing at its own time, place and amplitude: both
  generators sum each one's record alone (the waves are linear), each run once and cached; one
  source a record, MASW's shot, stays the default (the plan's Task 19).

Order now: Task 17, 12, 14, 18, 16, 19, 15, then 6.


### Graded grounds, and santiludo gone (2026-12-05, night)

Found at Task 17: a soil's every cell was a layer of the mesh, its run 178_000 steps of 1.1e-5 s
on 2_656 elements. The user, verbatim: "what if I want a handmade ground / Show the santiludo
params of that predefined ground and let user complete the params for their own"; "it would
maybe make sense to dissolve santiludo into sigpipe no ? since it kinda works like a pipeline
already"; "You can translate it to rust so we only have rust and not rust and c++ what do you
think"; "I juste want santiludo gone / And everything else to use sigpipe uniformly".

- Grounds by the point (the plan's Task 20): SPECFEM2D reads the ground at its GLL points
  (MODEL = gll); the mesh follows only its jumps (Vs or density by more than 10 %), and a water
  table, a graded column's steps and a jump not everywhere one lie inside the elements; the time
  step comes from each element's fastest point. The soil drawing's step went from 1.15e-5 to
  5.66e-5 s on 2.3 to 2.6 times fewer elements, its runs about ten times faster.
- santiludo dissolved into sigpipe (the plan's Task 21): its rock physics in numpy
  (`petro.rock_physics`), equal to santiludo 0.2.0 on its ten soil types (pinned, 1e-9) and two to
  seven times faster than its C++, so not ported to Rust (bindings and builds for nothing).
  `SoilType` holds Carsel and Parrish's ten types, `SOILS` their properties, `SoilProperties` a
  soil's own (refused outside their ranges); a `PetroModel` holds any type, and the soil figures
  name the types they hold. PAC, PACo and synthlines go through sigpipe alone; silex moves onto
  its rock physics and forward next. santiludo's repo, index and GitHub are the user's to keep or
  archive.
- The app's soil is a type or its own properties, with N and the share of its contacts that do
  not slip; the panel shows the type's grains and pores, and editing one makes the soil its own.
- Two checks of the water table inside the elements, slow: SPECFEM2D on a laterally uniform soil
  column against the modal generator's curve on the same fine profile; the same ground meshed
  with the water table as a mesh line against inside the elements. Beyond a set tolerance, the
  drawn water table becomes a mesh line.

Order now: Task 12, 14, 18, 16, 19, 15, then 6.
