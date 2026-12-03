# Step 0 Follow-up: the Curve Count, and Lines That Vary, Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One root count in sigpipe's core that gives every caller every mode in root order on
any frequency axis, fast enough for inversion. Synthetic lines whose ground varies along them and
that are shot along them. A comparison of results and inversion time, old search against new.

**Architecture:**
- **The core** (`sigpipe/core`, Rust): `mode_curves` counts the period equation's roots up from
  the bottom at each period, with a coarse step, and with the fine step only in dips. The
  `phase_velocities` every caller reaches reads it. The old tracked search stays behind
  `SIGPIPE_CORE_SEARCH=tracked`, for the comparison.
- **`sigpipe.synthetic`:**
  - grounds vary smoothly along a line (a `Variation` of the family's ground);
  - shots stand along the line, every 1 to 8 spacings, at receivers or between them;
  - modes are damped by their group velocity, in the causal form;
  - Q is drawn per line;
  - the library is redrawn and re-pinned.
- **The thin-layer method** (`sigpipe/core/src/thin_layers.rs`, Task 11): every mode at once,
  Rayleigh and Love, with no root search, in optimised Rust sharing no code with surf96. The count is
  checked against it, and it is timed beside the count and disba.
- **`sigpipe/scripts/compare_search.py`:** the comparison (speed, curves, inversions). The
  controller publishes its page.

**Order:** Task 1, then Task 11 (added at the user's request on 2026-12-02), then Tasks 2 to 10.

**Tech Stack:** Rust stable (rustup), PyO3 and maturin (the core's), Python 3.14, numpy, scipy,
matplotlib (scripts). No new Python dependency: disba runs through `uv run --with`, for the speed
only. The core may take a pure-Rust linear-algebra crate for the thin-layer method.

**Spec:** `PACo/docs/superpowers/specs/2026-12-02-step0-follow-up-design.md`. It builds on step
0's section "The synthetic lines (step 0)" in
`PACo/docs/superpowers/specs/2026-12-01-adaptive-workflow-design.md`.

## Global Constraints

- **The count:**
  - Each period is searched on its own. The period equation is scanned up from today's floor
    (0.9 × the half-space Rayleigh velocity of the slowest layer, or the slowest P velocity of
    a fluid layer) to today's top (the fastest Vs).
  - Each sign change through zero is a root; a sign change across a pole is not. Root n
    (counted from 0) is mode n.
  - This holds for any mode, Rayleigh and Love, on any frequency axis.
  - The coarse step is the caller's `dc`. The fine step, `FINE_DC_KM_S = 0.0002` km/s, is used
    only where the equation dips toward zero without changing sign.
  - One Rust loop, with no Python call per period and no threads.
- **The APIs keep their meaning:**
  - `phase_dispersion` raises `DispersionError`, and `rayleigh_phase` returns None, where M0 is
    missing at any period asked.
  - A higher mode is 0, or left out, where it does not exist.
- **The old search** (`phase_velocities_tracked`) is reached only through `SIGPIPE_CORE_SEARCH`,
  read once per process:
  - `tracked`: the old search;
  - unset or `count`: the count;
  - any other value: a panic naming the two.
- **Speed target:** an inversion within 1.5 times today's time. It is measured, never assumed,
  and a miss is reported with where the time goes.
- **The core's version:** 0.2.0 in `core/Cargo.toml` and `core/pyproject.toml`. sigpipe's pin
  (`sigpipe-core==0.1.0`) and the locks stay as they are: the release (a pushed `core-v0.2.0`
  tag) is the user's step.
- **Building and testing with the local core:**
  - Every command that builds the core runs with `PATH="$HOME/.cargo/bin:$PATH"`.
  - In sigpipe: `uv pip install ./core`, then only `uv run --no-sync …`. A plain `uv run` puts
    the released core back.
  - In PAC and PACo: `UV_NO_SYNC=1 uv pip install ../sigpipe/core`, then `UV_NO_SYNC=1 uv run …`.
  - The core's own checks, in `sigpipe/core`: `cargo test --release`, `cargo fmt --check` and
    `cargo clippy --release -- -D warnings`.
- **Grounds along a line:**
  - Kinds: unchanged (about one line in eight), varying, varying with a fault, varying with a
    channel.
  - On a varying line, each layer's thickness varies by up to ±50 % and its velocities (Vs and
    Vp, density following) by up to ±25 %. The variation's length is 10 to 80 m, and the
    layers' curves are partly correlated.
  - At every point, the order of neighbouring layers' Vs is the base ground's, and the
    half-space's Vs stays within its family's range.
  - Vp > Vs·√2. The water table works as today. M0 exists at every lattice point.
- **Shots:**
  - Interior shots every 1 to 8 spacings: at receivers on half the lines, between them (half a
    spacing off) on the others.
  - End shots 1 to 10 spacings out. With shots between receivers, k − ½ spacings out.
  - Every shot and receiver stands on the lattice.
  - Traffic is heard in at most 3 shots.
  - Receivers: 24, 48, 72 or 96. Spacings: 0.5, 1, 1.5, 2, 3 or 5 m.
- **Damping:**
  - k(f) = k_el(f_s) − i·ω_s·tan(πγ/2) / U(f_s), where f_s = f·(f / 10 Hz)^−γ, ω_s = 2πf_s,
    γ = arctan(1/Q)/π, and U is the elastic group velocity at f_s (c where U is not defined).
  - Along a path, it takes the integrals of 1/c and of 1/U at f_s.
  - The truth's attenuated M0 is (f / 10 Hz)^γ·c_el(f_s), from the window's mean slowness at
    f_s.
- **Q:** log-uniform from 10 to 60 on shot lines, and from 30 to 60 on passive lines.
- **The library:**
  - 260 lines (180 active, 40 passive-active, 40 passive), every family meeting every kind in
    every mode.
  - Redrawn once and re-pinned: the indices, the smoke lines' digest, the specs' hash.
  - The heaviest line takes under 3 minutes and 4 GB.
  - The smoke lines are made within 10 s (today: 4.4 s).
- **Generic:** no rule, range or value is tuned to P2 or to a test line. Only the comparison
  reads P2.
- **Data:** nothing is written into `PAC/data`. The comparison copies what it reads.
- **Tooling:**
  - ruff, and pyright (strict) through `uv run --no-sync --with pyright pyright <paths>`, both
    clean;
  - each sigpipe test runs in under about 10 s;
  - temporary files go in `~/tmp` and are removed afterwards;
  - test basenames are unique across sigpipe's tree.
- **Git:**
  - branch `agent/workflow` in each repo, no worktree;
  - commits without a Co-Authored-By line; nothing pushed or merged;
  - in PAC and PACo, run the fast suite by hand, then commit with
    `UV_NO_SYNC=1 SKIP=fast-tests git commit`;
  - in PACo, deselect `test_sigpipe_is_imported_at_the_commit_uv_lock_records`.
- **The comparison's outputs** go in the plan's workspace,
  `sigpipe/.superpowers/sdd/2026-12-02-step0-follow-up/comparison/`, named below as `COMPARISON`.

## Review Focus

- **A layer faster than the half-space** (a stiff crust, or an inversion's stiff layer, over a
  slower half-space): the count keeps surf96's top, the fastest Vs, and agrees with the fine
  scan there (test in Task 1).
- **A water layer on top** (Vs 0): the floor is its P velocity, and the count agrees with the
  fine scan (test in Task 1).
- **A higher mode that exists at some periods of a call and not at others:** `mode_curves`
  marks it NaN where it is missing, and the old APIs keep their meaning (test in Task 1).
- **A group velocity that is not defined**, at a mode's ends, or where finite differences give
  U ≤ 0 or an infinite U near an osculation: the damping takes c there, and no record holds NaN
  or inf (test in Task 7).
- **`shots_every` at least the receiver count, and end shots half a spacing from the end
  receivers:** only the end shots are made, and the distance floor holds (test in Task 6).

---

### Before Task 1: a Rust toolchain (the controller, with the user's go)

The machine has none.
- [ ] Install it, user-level, without touching the shell's startup files:
  `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable --no-modify-path`,
  then `PATH="$HOME/.cargo/bin:$PATH" rustup component add clippy rustfmt`.
- [ ] Take a baseline with nothing changed:
  - `cargo test --release` passes in `sigpipe/core`;
  - after `uv pip install ./core`, `uv run --no-sync python -c "import sigpipe_core; print(sigpipe_core.__file__)"`
    names sigpipe's venv;
  - `uv run --no-sync pytest -q -p no:cacheprovider --basetemp ~/tmp/pytest` gives 983 passed,
    1 skipped.
- [ ] Write the toolchain's version and the baseline in the ledger.

---

### Task 1: The root count in the core

**Files:**
- Modify: `sigpipe/core/src/surf96.rs` (the count, the switch, the old search renamed, the
  module doc), `sigpipe/core/src/lib.rs`, `sigpipe/core/sigpipe_core.pyi`,
  `sigpipe/core/Cargo.toml` and `sigpipe/core/pyproject.toml` (0.2.0), `sigpipe/core/README.md`
  (its line on the root search)
- Create: `sigpipe/tests/algorithms/test_core_count.py`,
  `sigpipe/tests/algorithms/data/crowded_grounds.json`

**Interfaces:**
- Produces (Rust, `surf96`):
  - `pub const FINE_DC_KM_S: f64 = 0.0002;`
  - `pub fn mode_curves(t: &[f64], d: &[f64], a: &[f64], b: &[f64], rho: &[f64], max_mode: usize, wave: Wave, dc: f64) -> Vec<Vec<f64>>`:
    modes 0..=max_mode (outer), periods in t's order (inner), in km/s, 0.0 where the mode does
    not exist at that period.
  - `pub fn phase_velocities(…)`, with today's signature: it reads `mode_curves`
    (`Err(NoFundamentalMode)` where any period lacks M0, else row `mode`), or
    `phase_velocities_tracked` under the switch.
  - `pub fn phase_velocities_tracked(…)`: today's `phase_velocities` body, unchanged.
  - `pub enum Search { Count, Tracked }` and `pub fn search() -> Search`, which reads
    `SIGPIPE_CORE_SEARCH` once (`std::sync::OnceLock`).
- Produces (Python, `sigpipe_core`):
  - `mode_curves(periods, thickness, vp, vs, rho, max_mode, wave="rayleigh", dc=0.005) -> numpy.ndarray`:
    shape (max_mode + 1, periods.size), in km/s, NaN where the mode does not exist. The periods
    are positive, in any order.
  - `search() -> str`: `"count"` or `"tracked"`.
  - `FINE_DC: float`, in km/s.

- [ ] **Step 1: Save the grounds where today's search derails.** Do this before anything changes.
  - For step 0's library lines 121, 178 and 205 (`library()[121]` and so on, 0-based as step
    0's ledger numbers them; line 121 derails near x = 70 m from 54 to 108 Hz), reproduce
    `make_line`'s ground:
    `draw_line_ground(spec.family, spec.lateral, (spec.receivers - 1) * spec.spacing_m, np.random.default_rng(spec.seed), water_table_m=spec.water_table_m, step_m=lines._path_step(spec.spacing_m))`.
    Check it once against `make_line(spec).truth.line_ground`.
  - At each lattice point's ground, compare today's call over GRID with single-period calls
    (each searched from the bottom).
  - Save to `crowded_grounds.json`, with layer columns in km, km/s and g/cm³:
    - the grounds where the two differ, at most 12, with their line and x;
    - four hand-made crowded models: a stiff crust over soft soil, a velocity inversion, thin
      layers, and a 20 m soft layer over bedrock.
  - The finding script lives in `~/tmp` and is not committed.
- [ ] **Step 2: Write the failing Rust tests** in `surf96.rs`'s `tests`:
  - `the_count_finds_two_roots_closer_than_its_step`:
    - the model: the 20 m soft layer (Vs 0.15) over bedrock (Vs 0.8), Vp = 2 Vs, ρ as in
      `layered()`, periods 1/120 to 1/60 s;
    - `mode_curves(…, 5, Wave::Rayleigh, 0.005)` equals `mode_curves(…, 5, Wave::Rayleigh, FINE_DC_KM_S)`
      within 2·TOLERANCE·v;
    - at some period, two neighbouring modes lie closer than 0.005 km/s, so the case is real.
  - `every_root_counted_is_a_root_and_not_a_pole`: on `layered()` and on the stiff crust,
    Rayleigh and Love, modes 0..=5:
    - the equation changes sign between v·(1 − 4·TOLERANCE) and v·(1 + 4·TOLERANCE);
    - |Δ(v)| < 0.01 · min(|Δ(v·(1 − 1e-3))|, |Δ(v·(1 + 1e-3))|).
  - `a_layer_faster_than_the_half_space_is_counted_to_the_fastest_vs`: a crust (Vs 0.6, 1 m)
    over soil (Vs 0.15, 4 m) over a half-space (Vs 0.4). Modes 0..=3 equal the fine scan's.
  - `a_water_layer_is_counted_from_its_p_velocity`: water (2 m, Vp 1.5, Vs 0, ρ 1.0) over soil
    over a half-space. Modes 0..=2 equal the fine scan's.
  - `a_mode_missing_at_some_periods_is_zero_there`: on `layered()`, M1 is 0.0 at the longest
    periods and > 0 at the shortest.
- [ ] **Step 3: Run them.** `cargo test --release` → FAIL (`mode_curves` not defined).
- [ ] **Step 4: Implement `mode_curves`, `FINE_DC_KM_S`, `Search`/`search()` and the dispatch.**
  - At each period, evaluate Δ at floor + j·dc up to the top.
  - A sign change brackets a root, which `refine` refines. A refined point whose |Δ| is not
    below the bracket ends' is a pole, not a root.
  - Where three consecutive samples have the same sign and the middle |Δ| is the least, scan
    between the outer two at `FINE_DC_KM_S`, and bracket each sign change found.
  - Stop at max_mode + 1 roots, or past the top.
  - The dip test's exact form is the implementer's, within these tests and Step 6's.
- [ ] **Step 5: Run the checks.** `cargo test --release` (the three existing tests too),
  `cargo fmt --check` and `cargo clippy --release -- -D warnings` → PASS, clean.
- [ ] **Step 6: Bindings and docs.**
  - Add the bindings, the stubs, version 0.2.0, and the README's line.
  - Replace the module doc's paragraph on the tracked search (`surf96.rs:52-58`) with the
    count's, and keep the tracked search's under `phase_velocities_tracked`.
  - Build with `uv pip install ./core`.
- [ ] **Step 7: Write the Python tests** in `test_core_count.py`:
  - `test_every_mode_is_counted_from_the_bottom_on_crowded_grounds`, parametrized over the
    fixture's grounds: at GRID's periods, `mode_curves(…, 2, dc=0.005)` equals
    `mode_curves(…, 2, dc=FINE_DC)` (rtol 1e-5, NaN alike). The hand-made grounds go to mode 5.
  - `test_a_modes_velocity_is_the_same_on_any_axis`: on the fixture's line-121 grounds, with
    axes of 0.1 Hz from 10 Hz and 0.25 Hz from 5 Hz, both to 60 Hz, M0 to M2 agree at 10, 20,
    30, 40, 50 and 60 Hz (rtol 1e-5).
  - `test_the_old_apis_read_the_count`:
    - `rayleigh_phase(…, mode, dc)` is `mode_curves`' row, NaN as 0;
    - `phase_dispersion` returns the periods where the row is finite, and its values there.
  - `test_the_switch_selects_the_old_search`, in subprocesses:
    - with `SIGPIPE_CORE_SEARCH=tracked`, `sigpipe_core.search() == "tracked"`, and on a
      fixture line-121 ground the 0.1 Hz axis's M0 differs from the count's by over 20 % at
      some frequency;
    - unset, `"count"`;
    - with `SIGPIPE_CORE_SEARCH=bogus`, the first curve exits non-zero, its stderr naming
      `count` and `tracked`.
- [ ] **Step 8: Run them.** `uv run --no-sync pytest -q -p no:cacheprovider --basetemp ~/tmp/pytest tests/algorithms`
  → PASS, `tests/algorithms/test_inversion_surf96.py` included. Run ruff and pyright on the new
  test file → clean.
- [ ] **Step 9: Commit** in sigpipe: core/ and the two test files, with a message saying the
  core counts every mode's roots from the bottom, and that the tracked search stays behind
  `SIGPIPE_CORE_SEARCH=tracked`.

### Task 11: The thin-layer method in the core, and the check (after Task 1, before Task 2)

The user's requests (2026-12-02):
- a fully independent check of the forward model, by a method that gets every mode at once as
  the eigenvalues of a matrix, with no root search, so it cannot skip one;
- that method in full, optimised Rust, so that its speed compares with the count's.

Rayleigh and Love waves.

**Files:**
- Create: `sigpipe/core/src/thin_layers.rs` (the method, and its Rust tests).
- Modify: `sigpipe/core/src/lib.rs` (the binding), `sigpipe/core/sigpipe_core.pyi`,
  `sigpipe/core/README.md` (a line), and `sigpipe/core/Cargo.toml` only if a pure-Rust
  linear-algebra crate is used.
- Create: `sigpipe/tests/algorithms/test_thin_layers.py`.

**Interfaces:**
- Consumes:
  - `sigpipe_core.mode_curves(periods, thickness, vp, vs, rho, max_mode, wave="rayleigh", dc=0.005)`
    (Task 1);
  - the fixture `tests/algorithms/data/crowded_grounds.json`;
  - `tests/algorithms/surf96_reference.json` (disba's curves);
  - `sigpipe.synthetic.grounds.draw_ground` and its families.
- Produces (Rust, `thin_layers`):
  - `pub const VS_FRACTION: f64`: 0.98, or closer to 1 where the method stays within its
    accuracy there;
  - `pub fn thin_layer_curves(t: &[f64], d: &[f64], a: &[f64], b: &[f64], rho: &[f64], max_mode: usize, wave: Wave, accuracy: f64) -> Vec<Vec<f64>>`:
    modes 0..=max_mode (outer), periods in t's order (inner), in km/s, 0.0 where the method
    does not resolve the mode, at or above `VS_FRACTION` times the half-space's Vs.
- Produces (Python, `sigpipe_core`):
  - `thin_layer_curves(periods, thickness, vp, vs, rho, max_mode, wave="rayleigh", accuracy=1e-4) -> numpy.ndarray`:
    - inputs as `mode_curves`';
    - shape (max_mode + 1, periods.size), in km/s, NaN where not resolved;
    - a layer with Vs = 0, or an accuracy outside (0, 0.01], raises ValueError;
  - `THIN_LAYER_VS_FRACTION: float`.
- It shares no code with `surf96.rs`.
- Task 3 times it at accuracy 1e-4 and 1e-3. Task 4 compares both searches with it.

- [ ] **Step 1: Write its own tests** in `test_thin_layers.py`, against answers that owe nothing
  to the core:
  - `test_a_half_space_gives_its_rayleigh_velocity`: 10 m over a half-space of the same rock
    (Vs 0.3, Vp 0.6, ρ 2.0). At 10, 50 and 100 Hz, M0 equals the Rayleigh velocity within 1e-4
    relative, and M1 is NaN. The test finds the Rayleigh velocity by bisection on the Rayleigh
    function.
  - `test_m0_tends_to_the_top_layers_rayleigh_velocity`: 5 m of Vs 0.15, Vp 0.3, ρ 1.8 over
    Vs 0.6, Vp 1.2, ρ 2.2. At 150 and 200 Hz, M0 equals the top layer's Rayleigh velocity within
    1e-4 relative.
  - `test_the_reference_curves`: the Rayleigh curves of `surf96_reference.json` (disba's),
    within 1e-4 relative wherever the method resolves them.
  - `test_love_waves_in_a_layer_over_a_half_space_match_their_equation`: 10 m of Vs 0.2, ρ 1.8
    over Vs 0.5, ρ 2.2. Love M0 to M5 at 10 to 100 Hz equal the roots of
    tan(ωh·√(1/β₁² − 1/c²)) = μ₂·√(1/c² − 1/β₂²) / (μ₁·√(1/β₁² − 1/c²)), one on each branch of
    the tangent, found by bisection in the test, within 1e-4 relative; NaN where cut off.
  - `test_the_accuracy_asked_is_met`: the first two cases at accuracy 1e-3 and 1e-4, each
    within the accuracy asked.
- [ ] **Step 2: Run them** → FAIL (`thin_layer_curves` not defined).
- [ ] **Step 3: Implement `thin_layer_curves` in `thin_layers.rs`.**
  - **Sublayers:** at each period, cut each layer into sublayers as thin as the accuracy asks
    for the shortest wavelength there. Continue the half-space by sublayers thickening with
    depth, down to where a mode at `VS_FRACTION` times its Vs has decayed, over a fixed base.
  - **Matrices:** Kausel's thin-layer matrices: for Rayleigh waves, made real and symmetric by
    scaling the vertical displacements; for Love waves, the SH problem's, symmetric already.
  - **Modes, every one:** take either
    - the eigenvalues of the problem linearised in k², or
    - the exact count of the discrete modes below a velocity, by the inertia (Sylvester's law)
      of the banded symmetric matrix, each mode located by that count.

    Either way none can be skipped. The choice is the implementer's, measured, with the reasons
    in the report.
  - **Optimised:**
    - banded storage;
    - no allocation per period after the first;
    - one Rust loop over the periods, with no Python call per period and no threads, as the
      count.
  - **Pure Rust:** no system LAPACK, so the wheels build as today. A pure-Rust crate (faer or
    nalgebra) only if one is needed.
  - The element order and the sublayers' rule are the implementer's, within Step 1's tests.
- [ ] **Step 4: Run the checks.**
  - In core: `cargo test --release`, `cargo fmt --check` and
    `cargo clippy --release -- -D warnings`.
  - In sigpipe: `uv pip install ./core`, then `test_thin_layers.py` → PASS, each case under
    about 10 s.
- [ ] **Step 5: Write the check**, `test_the_count_matches_the_thin_layer_method`.
  - **Grounds and periods:**
    - the fixture's 16 grounds, and two grounds of each family
      (`draw_ground(family, np.random.default_rng(i))`, i = 0 and 1);
    - every fourth GRID period, or as many as fit about 10 s a case, plus the periods of the
      review's cases below.
  - **Compared:** `mode_curves(…, 5, wave)` with `thin_layer_curves(…, 5, wave)`, Rayleigh and
    Love.
  - **The error `err`:** 1e-4 relative, as Step 1 bounds it, unless the implementer measures a
    larger one on these grounds and says so.
  - **Counts in every gap:** wherever the method's modes leave a gap wider than 4·err, the
    count has as many roots below the gap as the method has modes. A crowded cluster is judged
    as a whole, so a pair skipped inside it still shows.
  - **Velocities where isolated:** where the method's mode n lies more than 4·err from its
    neighbours, the count's mode n is within 2·err of it.
  - **Nothing hidden:** the report lists, with their places (ground, period, mode, velocity),
    the count's values judged for order only (inside a cluster) and those not judged at all (at
    or above the method's limit). Task 4 writes the same lists for its grounds.
  - **Check the check** on f535054's core (Task 1's first commit, installed from
    `git archive f535054 core` in `~/tmp`, the current core reinstalled after). It must fail on
    the review's cases: x74 at 63, 63.5, 64 and 71.5 Hz; x75 at 68 Hz; x90 at 59.5 Hz; x70 at
    96 and 96.5 Hz; Love x70 at 49 Hz and x62 at 109 Hz. That core has no `thin_layer_curves`, so the method's values for these
    cases are computed first with the current core and kept in `~/tmp`.
- [ ] **Step 6: Run it** on the current core → PASS. If the count fails anywhere, stop with
  DONE_WITH_CONCERNS and list every mismatch (ground, period, mode, both values). The count is
  fixed before the check is committed.
- [ ] **Step 7: Check.** ruff and pyright (strict) on the test → clean.
- [ ] **Step 8: Commit** in sigpipe: the core's files and the test, with a message saying the
  core gains the thin-layer method and the count is checked against it.

### Task 2: Every caller on the count

**Files:**
- Modify: `sigpipe/src/sigpipe/synthetic/modes.py`:
  - the curves come from `sigpipe_core.mode_curves`, one call per ground and frequencies,
    caching modes 0 to 2;
  - `_computed`'s retry period by period, and `_DC`, go;
  - every value at or above the half-space's Vs is dropped (NaN): those roots are surf96's
    continuation, not waves trapped near the surface (the user's choice, 2026-12-02; the core
    keeps them for the inversions);
  - the module's and `phase_velocities`' docstrings change to match.
- Modify: `sigpipe/tests/synthetic_lines/test_synthetic_modes.py`, replacing the retry's tests.
- Modify, only with evidence that the fine scan agrees with the new value, each named in the
  report: any test in sigpipe, PAC or PACo that pins a value the old search got wrong.

**Interfaces:**
- Consumes: `sigpipe_core.mode_curves`, `sigpipe_core.FINE_DC` (Task 1).
- Produces: `modes.phase_velocities(ground, mode, fs) -> np.ndarray`, with an unchanged
  signature (m/s, NaN where the mode is missing or at or above the half-space's Vs). Modes
  above 2 call `mode_curves(max_mode=mode)`.

- [ ] **Step 1: Write the failing tests** in `test_synthetic_modes.py`:
  - `test_the_curves_are_the_cores_count`: `phase_velocities(ground, m, GRID)` equals
    `1000 · mode_curves(…)[m]` for m 0 to 2 below the half-space's Vs, NaN alike, and is NaN
    where the core's value is at or above it.
  - `test_no_mode_reaches_the_half_spaces_vs`: on a ground with a layer faster than the
    half-space, where the core returns modes above the half-space's Vs, `phase_velocities` is
    below it or NaN for every mode and frequency. Use a stiff crust and the fixture's
    line-121 grounds, read from `Path(__file__).parents[1] / "algorithms" / "data" / "crowded_grounds.json"`.
  - `test_one_call_gives_a_grounds_three_modes`: after `phase_velocities(ground, 0, fs)`,
    asking modes 1 and 2 at the same fs is answered from the cache, so the misses grow by one
    for the three.
- [ ] **Step 2: Run them.** → FAIL.
- [ ] **Step 3: Implement it** in `modes.py`.
- [ ] **Step 4: sigpipe's full suite.** `uv run --no-sync pytest -q -p no:cacheprovider --basetemp ~/tmp/pytest`
  → PASS. List every test whose expectation changed, with the evidence.
- [ ] **Step 5: PAC's and PACo's suites.** Install the local core into each venv, then run each
  suite → PASS, with PACo's uv-lock test deselected.
- [ ] **Step 6: Commit** in sigpipe, and in PAC and PACo only where a test changed.

### Task 3: The count made fast, and its speed measured

**Files:**
- Create: `sigpipe/scripts/compare_search.py`, with its `speed` subcommand.
- Modify: `sigpipe/core/src/surf96.rs`, only where the target is missed.

**Interfaces:**
- Consumes: `mode_curves` and `search()` (Task 1); `thin_layer_curves` (Task 11).
- Produces: `compare_search.py speed --out COMPARISON` writes `speed.json`:
  - for each ground set, mode, method and `dc`: the median time per curve (µs);
  - the ratios count / tracked, and each other method's time against the count's.
- Each search is measured in a subprocess that runs the script itself with
  `SIGPIPE_CORE_SEARCH` set, since the switch is read once per process. The tracked curves come
  from `phase_dispersion`, since `mode_curves` always counts.

- [ ] **Step 1: Write `speed`.**
  - The grounds: 50 drawn with `grounds.draw_ground(family, np.random.default_rng(i))` over
    every family, plus the fixture's.
  - Two settings:
    - the samplers': M0 and M1 at 30 periods log-spaced over 5 to 60 Hz, `dc = 0.005`;
    - the synthetic lines': M0 to M2 over GRID.
  - Measured:
    - tracked at 0.005, today's samplers' setting;
    - tracked at 0.0002, today's synthetic setting;
    - the count at 0.005, the new setting everywhere;
    - disba's `PhaseDispersion(…, dc=0.005)` (surf96's tracked search in numba), compiled before
      timing, in a subprocess under `uv run --no-sync --with disba`; if disba cannot run on
      Python 3.14, under `uv run --python 3.13 --with disba`, and the report says so;
    - the thin-layer method (Task 11), every mode at once, at accuracy 1e-4 (the check's) and
      1e-3.
- [ ] **Step 2: Run it.** `uv run --no-sync python scripts/compare_search.py speed --out COMPARISON`.
  Record the ratios in the report.
- [ ] **Step 3: Optimize only if the target is missed.** If the count at 0.005 is more than 1.5
  times tracked at 0.005 for M0 or M1 (median over the grounds), optimize `surf96.rs` without
  weakening Task 1's tests or Task 11's check. For example:
  - no allocation per period;
  - Δ evaluated once per sample;
  - one scan for every mode asked;
  - a coarse step growing with c, so the dip test catches what a wider step hides.
  Rebuild, then re-run Task 1's Rust and Python tests, Task 11's check, and Step 2 after each
  change.
- [ ] **Step 4: Check.** Task 1's tests and Task 11's check pass, and ruff and pyright are clean
  on the script.
- [ ] **Step 5: Commit** the script (and surf96.rs where changed). The report gives the ratios
  and, if the target is still missed, where the time goes.

### Task 4: The comparison's curves

**Files:**
- Modify: `sigpipe/scripts/compare_search.py`, with its `curves` subcommand.

**Interfaces:**
- Produces: `compare_search.py curves --out COMPARISON` writes `curves.json` and
  `curves_worst_*.png`.
  - In `curves.json`, for each ground set (families; the fixture), mode (0 to 2; 0 to 5 on the
    fixture), and frequency axis (GRID; 0.1 Hz from 10 to 60 Hz; 0.25 Hz from 5 to 60 Hz):
    - the share of values where old and new differ by more than 0.5 %;
    - the largest difference and where it falls.
  - Compared:
    - tracked at 0.005 against the count (the samplers');
    - tracked at 0.0002 against the count (the synthetic lines');
    - each of the three against the thin-layer method (Task 11), on GRID, mode by mode where it
      resolves the mode, as Task 11's check compares them.
  - The tracked curves come from `phase_dispersion` under `SIGPIPE_CORE_SEARCH=tracked`, since
    `mode_curves` always counts.
  - `curves_worst_*.png`: the six worst cases, each showing old, new, the fine scan and the
    thin-layer method.
- The `--library` flag comes in Task 10.

- [ ] **Step 1: Write `curves`,** with the family grounds as in Task 3 (100 of them) and the
  fixture's.
- [ ] **Step 2: Run it.** Ruff and pyright → clean.
- [ ] **Step 3: Commit.**

### Task 5: Grounds that vary along a line

**Files:**
- Modify: `sigpipe/src/sigpipe/synthetic/grounds.py`.
- Rename and modify: `sigpipe/tests/synthetic_lines/test_grounds.py` →
  `test_synthetic_grounds.py` (step 0's deferred minor).
- Modify: every use of `Lateral.GRADUAL`:
  - `library.py` (`_FEW_GROUNDS`, `_estimated_s`: on every varying kind, each lattice point is
    another ground);
  - `scripts/synthetic_sheet.py` (its labels only);
  - `tests/synthetic_lines/test_synthetic_modes.py`, `test_synthetic_library.py`.
- Modify: the pins in `test_synthetic_library.py` that the new draws change, each named in the
  report.

**Interfaces:**
- Produces:
  - `Lateral`: `NONE = "none"`, `VARYING = "varying"`, `FAULT = "fault"` (varying, with a
    fault), `CHANNEL = "channel"` (varying, with a channel). `GRADUAL` goes.
  - `@dataclass(frozen=True, slots=True) class Variation`, hashable, with
    `factors(x: float) -> tuple[tuple[float, ...], tuple[float, ...]]`: each layer's
    (half-space last) thickness factors and velocity factors at x (m). Beyond its span,
    `span_m: tuple[float, float]`, it gives the span's end values.
  - `draw_variation(n_layers: int, span_m: tuple[float, float], rng: np.random.Generator) -> Variation`,
    in the Global Constraints' ranges. The curves' form is the implementer's (for example, a
    sum of random sinusoids).
  - `LineGround` gains `variation: Variation | None = None`, after `water_table_m`.
    - `at(x)` applies the factors to the ground the kind puts at x (Vp scaled with Vs, density
      kept), then the water table.
    - A varying line has x0 = 0 and x1 = its length, so `modes.change_span` covers it.
  - `draw_line_ground(family, lateral, length_m, rng, *, water_table_m=None, step_m=1.0) -> LineGround`,
    with an unchanged signature. It draws again until, at every lattice point, M0 exists on
    GRID, the neighbouring layers' Vs keep the base ground's order, the half-space's Vs is in
    its family's range, and Vp > Vs·√2.

- [ ] **Step 1: Write the failing tests** in `test_synthetic_grounds.py`:
  - `test_an_unchanged_line_has_one_ground`;
  - `test_a_varying_line_stays_within_its_drawn_size`: every lattice point's factors lie in
    [1/1.5, 1.5] for thickness and [1/1.25, 1.25] for velocity;
  - `test_a_varying_line_keeps_its_family_everywhere`, for each family: the neighbour order,
    the half-space range, and Vp > Vs·√2 at every lattice point;
  - `test_the_variation_is_smooth`: between points 1 m apart, |Δ ln factor| ≤ 2π·ln(1.5)/10,
    from the largest size and the shortest length;
  - `test_a_fault_and_a_channel_vary_on_both_sides`;
  - `test_beyond_the_line_the_ground_is_its_ends`;
  - `test_the_same_generator_draws_the_same_line`;
  - `test_m0_exists_at_every_lattice_point_of_a_varying_line`.
  - Keep step 0's tests that still apply, moved from GRADUAL to VARYING.
- [ ] **Step 2: Run them.** → FAIL.
- [ ] **Step 3: Implement it.**
- [ ] **Step 4: sigpipe's full suite** → PASS, with the re-pinned values named. Ruff and pyright
  → clean.
- [ ] **Step 5: Commit.**

### Task 6: Shots along the line

**Files:**
- Modify: `sigpipe/src/sigpipe/synthetic/lines.py`:
  - `LineSpec`'s new field and its docstring;
  - `_shot_positions` and `_path_step`;
  - `_traffic` takes make_line's `step_m` (step 0's deferred minor);
  - the module docstring's geometry;
  - `make_line`'s docstring gains the refusal of M0 missing at a record frequency (deferred
    minor).
- Modify: `sigpipe/tests/synthetic_lines/test_synthetic_lines.py`, and the pins this changes.

**Interfaces:**
- Produces:
  - `LineSpec.shots_between: bool = False`, after `noise_band_hz`. True puts every shot half a
    spacing off the receivers, the end shots included.
  - `LineSpec.shots_every: int | None` keeps its meaning: interior shots every so many receivers
    (gaps, when between).
  - `_shot_positions(spec, rng) -> list[float]`:
    - at receivers: as today;
    - between: interior shots at (i + ½)·spacing for i in `range(0, receivers - 1, shots_every)`,
      and end shots at −(k − ½)·spacing and last + (k′ − ½)·spacing, with k and k′ drawn 1 to
      10.
  - `_path_step(spacing_m: float, between: bool) -> float`:
    - between: (spacing/2) / ceil(spacing/2);
    - else: spacing / ceil(spacing).

- [ ] **Step 1: Write the failing tests:**
  - `test_shots_between_every_gap_put_one_in_each_gap`: 96 receivers 1.5 m apart, every 1,
    between: 95 interior shots at 0.75, 2.25 … 141.75, and the ends a half-integer number of
    spacings out.
  - `test_shots_at_receivers_stand_on_receivers`.
  - `test_every_shot_and_receiver_stands_on_the_lattice`, for both placements and every library
    spacing.
  - `test_shots_every_at_least_the_receivers_leaves_the_end_shots`: the end shots only, and
    distances floored at half a spacing.
  - `test_a_line_shot_between_receivers_images_its_truth`: 24 receivers 1 m apart, M0 only,
    noise-free. The image of receivers 12 to 23, from the first end shot, has its ridge within
    1 % of `m0_under` over 25 to 45 Hz.
  - `test_ninety_seven_records_sort_as_their_shots`.
- [ ] **Step 2: Run them.** → FAIL.
- [ ] **Step 3: Implement it.**
- [ ] **Step 4: sigpipe's full suite** → PASS, with the re-pinned values named. Ruff and pyright
  → clean.
- [ ] **Step 5: Commit.**

### Task 7: Damping by group velocity, in its causal form

**Files:**
- Modify: `sigpipe/src/sigpipe/synthetic/shots.py`:
  - the new functions, `wavenumbers`, and `_mode`;
  - the module docstring's physics;
  - `Wavelet.top_hz`'s docstring: the causal wavelet holds 6.8 % of its in-band level past it
    (deferred minor).
- Modify: `sigpipe/src/sigpipe/synthetic/modes.py` (`group_slowness_along`), `passive.py` (the
  field's and the vehicle's wavenumbers), `lines.py` (`Truth.m0_under`), and `scoring.py` (its
  docstrings on the attenuated truth).
- Modify: the tests of shots, passive, lines and scoring that compare against the truth.

**Interfaces:**
- Produces:
  - `shots.shifted_frequencies(fs: np.ndarray, q: float) -> np.ndarray`: f·(f / Q_REFERENCE_HZ)^−γ.
  - `shots.wavenumbers(slowness: np.ndarray, group_slowness: np.ndarray, fs: np.ndarray, q: float) -> np.ndarray`:
    the path's 1/c and 1/U (s/m), taken at `shifted_frequencies(fs, q)`, broadcast with fs.
    k = 2π·f_s·S − i·2π·f_s·tan(πγ/2)·S_U, NaN where either input is.
  - `shots.attenuated_velocities(elastic, fs, q)`: today's formula. `elastic` is now the elastic
    velocity at `shifted_frequencies(fs, q)`, as its docstring says.
  - `shots.attenuated_phase_velocities(ground: Ground, mode: int, fs: np.ndarray, q: float) -> np.ndarray`:
    `attenuated_velocities(phase_velocities(ground, mode, shifted_frequencies(fs, q)), fs, q)`.
  - `modes.group_slowness_along(line, span, mode, fs, step_m=1.0) -> SlownessAlong`: 1/U of each
    lattice ground. U comes from `group_velocities` at fs; where U is NaN, ≤ 0 or not finite
    while c exists, it is 1/c; NaN where the mode is missing.
  - `Truth.m0_under(first_x, last_x, fs)`: (fs / Q_REFERENCE_HZ)^γ / S, where S is
    `path_slowness` at `shifted_frequencies(fs, q)`.

- [ ] **Step 1: Write the failing tests** in `test_synthetic_shots.py`:
  - `test_a_half_spaces_wavenumber_is_kjartanssons`: where U = c, k equals
    2π·f·S·(f/10)^−γ·(1 − i·tan(πγ/2)), today's formula.
  - `test_the_wavenumber_reads_the_curves_at_the_shifted_frequency`: on a layered ground,
    Re k = 2π·f_s / c_el(f_s) and Im k = −2π·f_s·tan(πγ/2) / U_el(f_s).
  - `test_a_mode_decays_by_its_group_velocity`:
    - the shot: Q 10, a layered ground, M0 only, noise-free, traces at 30 and 60 m;
    - at 20 Hz, the spectral amplitude ratio is √(30/60)·exp(−2π·f_s·tan(πγ/2)·30 / U(f_s)),
      within 3 %.
  - `test_the_attenuations_strength_on_a_half_space` (deferred minor): at Q 30 and 30 Hz, the
    ratio between two traces is √(r1/r2)·exp(−2π·f_s·tan(πγ/2)·(r2 − r1)/c), within 2 %.
  - `test_the_truth_is_what_the_image_holds_at_q10`:
    - a shot line at Q 10 on a dispersive ground;
    - the image's ridge follows `m0_under` within 0.5 %;
    - somewhere in its band, it is more than 1 % from (f/10)^γ·c_el(f).
  - `test_little_comes_before_the_arrival_at_q10`: on a layered ground at Q 10, the surface
    waves' energy before the window's start is under 2 % on a 4 m trace. A damping without its
    phase put 22 % of the peak there (R19).
  - `test_where_the_group_velocity_is_not_defined_the_phase_velocity_damps`: a mode at its
    cut-off, and a stiff crust whose M0 falls steeply. The records hold no NaN or inf, and
    where U is not defined the wavenumber is the 1/c form.
- [ ] **Step 2: Run them.** → FAIL.
- [ ] **Step 3: Implement it.**
  - `_mode` reads `slowness_along` and `group_slowness_along` at the shifted frequencies.
  - The passive field (its GRID modes, interpolated as today) and the vehicle read their modes
    at the shifted frequencies too.
  - The tests that compare against the truth move to `attenuated_phase_velocities`.
- [ ] **Step 4: sigpipe's full suite** → PASS. Ruff and pyright → clean.
- [ ] **Step 5: Commit.**

### Task 8: The library, redrawn and re-pinned

**Files:**
- Modify: `sigpipe/src/sigpipe/synthetic/library.py`:
  - the kinds' cycle, shots and Q;
  - the cost model re-fitted;
  - `smoke()`'s traits and docstring (deferred minor: "at most 12 do");
  - the module docstring.
- Modify: `sigpipe/src/sigpipe/synthetic/scoring.py`: the mask tolerance takes a record written
  as float32 (deferred minor; `scoring.py:38`, `:105-112`).
- Modify: `sigpipe/tests/synthetic_lines/test_synthetic_library.py`:
  - every pin;
  - the cost test's expectations, set to the new measurements (deferred minor);
  - the new requirements.
- Modify: `test_synthetic_scoring.py`.

**Interfaces:**
- Consumes: `Lateral` and `Variation` (Task 5), `LineSpec.shots_between` (Task 6), and the
  damping (Task 7).
- Produces: `library()` and `smoke()`, with unchanged signatures.
  - Shot lines draw `shots_every` from (1, 2, 3, 4, 6, 8), and `shots_between` true on half of
    them.
  - `content.q` is log-uniform over (10, 60) on shot lines and (30, 60) on passive lines,
    rounded to 0.1.

- [ ] **Step 1: Write the failing tests:**
  - `test_every_mode_holds_every_family_and_kind`;
  - `test_about_one_line_in_eight_is_unchanged`: the unchanged share is 0.10 to 0.16;
  - `test_shot_lines_are_shot_every_one_to_eight_spacings_half_between`: the share between is
    0.4 to 0.6;
  - `test_q_is_drawn_per_line_in_its_range`;
  - `test_the_smoke_set_covers_both_shot_placements`, alongside its existing coverage;
  - `test_a_mask_on_the_float32_record_is_scored`.
  - Keep the existing pin tests, which now fail on the new draws.
- [ ] **Step 2: Run them.** → FAIL.
- [ ] **Step 3: Implement it.**
  - The kinds' cycle is the implementer's, within the two tests above. For example, the 28
    distinct (family, kind) pairs come first in each mode's cycle, with extra varying kinds
    after.
- [ ] **Step 4: Make every line once and re-fit.**
  - Make all 260 lines, four at a time, in a script in `~/tmp`. Record the total, median and
    heaviest times, and the heaviest line's peak RSS (`resource.getrusage` in a subprocess).
    The heaviest must stay under 3 minutes and 4 GB.
  - Re-fit the cost model's constants on these times, and write them and the figures into the
    module docstring.
  - The realism check, a report and not a target: on the varying lines, compute M0's spread
    along the line at 15 and 30 Hz (`m0_under` over windows of W receivers, as Task 9 defines
    W). Give its distribution next to P2's, ×2 at 15 Hz and ±12 % at 30 Hz along 140 m. Tune
    nothing to it.
- [ ] **Step 5: Re-pin** the specs' hash, the smoke indices and the smoke digest. Run
  `test_each_smoke_line_is_made_as_its_spec_says` with `--durations=3`: it takes under 10 s.
- [ ] **Step 6: sigpipe's full suite** → PASS. Ruff and pyright → clean.
- [ ] **Step 7: Commit.**

### Task 9: The sheets

**Files:**
- Modify: `sigpipe/scripts/synthetic_sheet.py`. The CLI stays the same:
  `uv run --no-sync python scripts/synthetic_sheet.py --out DIR` writes the 12 smoke sheets.

**Interfaces:**
- Consumes: the redrawn `smoke()` (Task 8); `lines.write_profile`;
  `sigpipe.masw.windows.building.build_windows` and `MASWParameters`; the script's
  `phase_shift` use.
- Produces, on each sheet:
  - the header: family and kind, geometry, the shots' count and placement, Q, the modes, the
    noise;
  - the Vs section along the line (x against depth, Vs in colour, the water table);
  - the true M0 along the line: a pseudo-section of window middles against frequency, from
    `m0_under` over windows of W receivers sliding by one receiver;
  - one gather, as today: the first record that hears traffic, else the first end shot;
  - the images of the first, middle and last windows, each with its true M0 over it. Each
    image is the mean of its shots' phase-shift images, normalized per frequency. The shots
    come from `build_windows(profile, MASWParameters(length=W))` on the line's profile, written
    to a folder in `~/tmp`. A passive line's images come from its virtual shots, as today.
  - W = max(5, min(12, receivers // 4)).

- [ ] **Step 1: Rewrite the layout.**
- [ ] **Step 2: Run it** on the smoke set into `COMPARISON/../sheets`, and note the time. Ruff,
  and `uv run --no-sync --with pyright pyright scripts/synthetic_sheet.py` → clean.
- [ ] **Step 3: Commit.** The controller then looks at the sheets and redraws the validation
  page.

### Task 10: The comparison's inversions

**Files:**
- Modify: `sigpipe/scripts/compare_search.py`, with the `inversions` subcommand and the `--library`
  flag of `curves`.

**Interfaces:**
- Consumes:
  - `sigpipe.masw.inversion.invert_window(folder, parameters, modes, chain_jobs, output_folder, seed)`
    and `InversionParameters()` (PAC's defaults);
  - `scoring.vs_score`;
  - the library (Task 8) and the switch (Task 1).
- Produces:
  - `compare_search.py inversions --out COMPARISON` writes `inversions.json` and
    `inversion_*.png`.
  - **Each window is inverted three times:** the old search with seed 2026, the old search
    with seed 2027, and the new search with seed 2026.
    - The new search's roots differ from the old ones by about a millionth even where the old
      search is right, so chains with the same seed drift apart by chance.
    - The two old runs measure that chance. The new search's difference from the old counts
      only beyond it.
  - For each window and run, `inversions.json` holds:
    - the wall time;
    - the best model's misfit;
    - the median and best models' Vs at depth;
    - on synthetic windows, `vs_score` against the truth down to half the longest picked
      wavelength.
  - It also holds, per window and summed over all windows, the old-against-old spread and the
    old-against-new difference of the models, misfits and times.
  - `inversion_*.png`: per window, the three runs' median models, with the truth on synthetic
    windows.
  - `compare_search.py curves --library` adds the new library's grounds (every tenth lattice
    point of one line in five) to `curves.json`.

- [ ] **Step 1: Choose the windows.**
  - P2: about 10 windows of run `20261201-123632-f14a`
    (`PAC/data/output/active_p2/20261201-123632-f14a/xmid_*`), spread along the line, among
    those whose `DispersionCurves_0000.csv` holds M0 and M1.
    - Copy each window's `DispersionCurves_0000.csv` and `window.json` to `COMPARISON/p2/<xmid>/`.
    - The modes inverted are every mode picked there: M0, M1, and M2 where picked.
  - Synthetic: about 10 windows of the new library.
    - Five lie where modes crowd: where `curves --library` finds old and new more than 0.5 %
      apart in the window's band. Five are ordinary.
    - Each window's curves are the truth's attenuated M0 and M1 under it, over its wavelet's
      band, with a velocity std of 2 %. They are written as a `DispersionCurves_0000.csv` in
      `COMPARISON/synthetic/<line>_<x>/`.
    - M1's truth is `path_slowness(…, mode=1, shifted_frequencies(fs, q))`, attenuated as M0's.
- [ ] **Step 2: Invert one window three times,** each run in a subprocess with
  `SIGPIPE_CORE_SEARCH` set: `chain_jobs=4`, with `output_folder` under `COMPARISON`. Note the
  time, then run the rest in the background.
- [ ] **Step 3: Write `inversions.json` and the figures, and run `curves --library`.** Ruff and
  pyright → clean.
- [ ] **Step 4: Commit** the script. The report gives:
  - the inversion times' ratio, new against old, set against the target and against the two
    old runs' own spread;
  - each window where old and new differ beyond that spread.

  The controller then publishes the comparison page from `COMPARISON`.

### Task 12: The thin-layer method as an option of the seismic forward model (the user's request, R25)

**Files:**
- Modify: `sigpipe/src/sigpipe/algorithms/inversion/rayleigh/seismic/forward.py`
  (`fwd_seismic_phase`, `fwd_seismic_all_modes`).
- Modify: `sigpipe/src/sigpipe/algorithms/inversion/registry.py` (`_fwd_rayleigh`, the
  VelocityModel's entry of FORWARD_METHODS) and `sigpipe/src/sigpipe/transformers/forward.py`
  (its docstring: the keywords it passes on).
- Test: `sigpipe/tests/algorithms/test_inversion_surf96.py`, and the Forward transformer's test.

**Interfaces:**
- Consumes: `sigpipe_core.thin_layer_curves` (Task 11).
- Produces:
  - `fwd_seismic_phase(..., method: Literal["count", "thin_layers"] = "count")` and
    `fwd_seismic_all_modes(..., method=...)`. "count" is today's (`phase_dispersion`);
    "thin_layers" takes the modes from `thin_layer_curves` at its default accuracy. Both raise
    `DispersionError` where M0 is missing at a frequency asked, and give NaN where a higher mode
    is missing. Where a layer is faster than the half-space, the thin-layer method holds no mode
    at or above 0.995 times the half-space's Vs (the count continues past it). Any other method:
    ValueError.
  - FORWARD_METHODS keeps one entry a model type: `_fwd_rayleigh` takes `method` and passes it
    on, so `Forward(mode=..., fs=..., method="thin_layers")` uses it for a VelocityModel (a
    keyword for VelocityModels only, as Vp_Vs_ratio is).
- Nothing else changes: the default stays the count everywhere, the samplers and the petro
  forward are untouched, and nothing outside sigpipe names the option.

- [ ] **Step 1: Write the failing tests:**
  - `test_the_thin_layer_method_gives_the_counts_modes`: on a layered model, M0 and M1 within
    1e-3 of the count's where both exist;
  - `test_the_count_stays_the_default`: no method given is "count", to the bit;
  - `test_the_thin_layer_method_refuses_a_model_without_m0` (DispersionError) and an unknown
    method (ValueError);
  - `test_every_mode_with_the_thin_layer_method_is_the_counts`: `fwd_seismic_all_modes`;
  - `test_the_forward_transformer_takes_the_method`.
- [ ] **Step 2: Run them.** → FAIL.
- [ ] **Step 3: Implement it.**
- [ ] **Step 4: sigpipe's full suite** → PASS. Ruff and pyright → clean.
- [ ] **Step 5: Commit.**

### Task 13: The old tracked search removed (the user's ruling, 2026-12-03, spec Part 5)

**Files:**
- Modify: `sigpipe/core/src/surf96.rs` (the module's doc; `Search`, `search`, `getsol` and
  `phase_velocities_tracked` go; `phase_velocities` without the switch), `sigpipe/core/src/lib.rs`
  (`search` goes), `sigpipe/core/sigpipe_core.pyi`, `sigpipe/core/README.md`.
- Delete: `sigpipe/scripts/compare_search.py` (it can only run where the old search exists).
- Test: `sigpipe/tests/algorithms/test_core_count.py` (the switch's test goes; `_run` takes no
  search).

**Interfaces:**
- Produces: `sigpipe_core` without `search()`, `SIGPIPE_CORE_SEARCH` read nowhere;
  `phase_velocities` and `phase_dispersion` row `mode` of `mode_curves`, as without the switch.

- [ ] **Step 1: Write the failing test** `test_the_core_has_one_search`: `sigpipe_core` has no
  `search`, and in a process under `SIGPIPE_CORE_SEARCH=tracked` `phase_dispersion` gives the
  count's curve on a fixture ground where the old search's differs.
- [ ] **Step 2: Run it.** → FAIL.
- [ ] **Step 3: Remove them.**
- [ ] **Step 4: `cargo test --release`, fmt and clippy; sigpipe's full suite** → PASS. Ruff and
  pyright → clean.
- [ ] **Step 5: Commit.**

### Task 14: The samplers' forward model locates its roots from the period before (the user's ruling, 2026-12-03, spec Part 5)

**Files:**
- Modify: `sigpipe/core/src/surf96.rs` (`rayleigh_phase`; `Isolated`, `Located`, `BRACKET`,
  `WIDEST` and the located curves back from 5f76ce7^, Rayleigh waves alone, by increasing
  period), `sigpipe/core/src/lib.rs` (`rayleigh_phase`: its doc, the periods checked increasing),
  `sigpipe/core/src/data.rs` and `sigpipe/src/sigpipe/algorithms/inversion/rayleigh/seismic/data.py`
  (their docs), `sigpipe/src/sigpipe/masw/inversion/window.py` (VP_VS_RATIO's comment: the
  limit), `sigpipe/core/README.md`, `sigpipe/core/sigpipe_core.pyi`.
- Test: `sigpipe/tests/algorithms/test_core_count.py`, and a Rust test in `surf96.rs`.

**Interfaces:**
- Produces: `rayleigh_phase(t, d, a, b, rho, mode, dc)`, the same signature in Rust and Python:
  the periods increasing (the binding's ValueError otherwise, as `phase_dispersion`'s), each
  Rayleigh root located from those at the period before by `modes_below`, the period scanned
  where that count cannot vouch for them; Err (None in Python) where M0 is missing.
  `mode_curves`, `phase_velocities` and `phase_dispersion` keep the scan.

- [ ] **Step 1: Write the tests:**
  - `test_the_samplers_curves_are_the_counts_where_vp_follows_vs`: 1,000 sampler-like stacks
    (2 to 8 layers, interfaces 0.5 to 50 m, Vs 80 to 2,500 m/s, each layer at least 0.8 of the
    one above, Vp = VP_VS_RATIO × Vs, Gardner's density), the samplers' 30 periods from 5 to
    60 Hz: `rayleigh_phase`'s M0 to M2 are `mode_curves`' to 4 × TOLERANCE, 0 alike (a guard:
    it passes on the scan);
  - `test_the_samplers_shortcut_can_skip_a_folded_pair_where_vp_vs_is_high`: 5.6, 0.9 and
    7.3 m of Vs 755, 394 and 113 m/s (Vp 1345, 1253, 385) over 1058 m/s (Vp 2337), ρ 1.9, at
    5.4 Hz alone: `rayleigh_phase`'s M0 is not the slowest root `mode_curves` gives
    (328.7 m/s); the same Vs with Vp = 1.77 Vs and Gardner's density, the two agree;
  - `test_the_samplers_periods_must_increase`: ValueError;
  - Rust `located_roots_are_the_scans_where_vp_follows_vs`: 200 stacks as the first test.
- [ ] **Step 2: Run them.** → the skip and the periods tests FAIL.
- [ ] **Step 3: Implement it;** the shortcut's time per curve measured on the samplers' setting.
- [ ] **Step 4: `cargo test --release`, fmt and clippy; sigpipe's, PAC's and PACo's suites** →
  PASS. Ruff and pyright → clean.
- [ ] **Step 5: Commit.**
