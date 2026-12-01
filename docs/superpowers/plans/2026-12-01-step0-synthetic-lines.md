# Step 0: Synthetic Lines and Their Scores, Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A seeded generator of synthetic MASW lines (active, passive-active, passive) from
diverse layered grounds, with the true answers recorded, and the scores later steps use to judge
their algorithms against those answers.

**Architecture:** A new package `sigpipe.synthetic`. The modules, in order:
- grounds;
- modes (phase and group velocities from sigpipe-core's surf96, any Vp and density);
- shots (modal summation in the Hankel form, plus body waves and the air wave from arrival
  times);
- noise;
- passive records (distant noise sources, far-field form);
- lines (geometry, the records, the truth, written as a PAC profile);
- library (a fixed seeded set of line specs);
- scoring.

Nothing in PACo or PAC changes in this step.

**Tech Stack:** Python 3.14, numpy, scipy (`scipy.special.hankel2`), obspy (MiniSEED writing),
sigpipe-core (`phase_dispersion`). No new dependency.

**Spec:** `PACo/docs/superpowers/specs/2026-12-01-adaptive-workflow-design.md`, section "The
synthetic lines (step 0)".

## Global Constraints

- **The synthetic physics:** modal summation plus arrival times, not full-waveform modelling.
- **Grounds:** soft over stiff (steps or a gradient), velocity inversions, a stiff crust over
  soft soil, thin layers, shallow and deep bedrock, a water table (Vp jumping, Vs not). Some vary
  along the line, gradually or abruptly.
- **Shots:** Rayleigh modes M0 and higher (near field included); direct P, refracted P and S head
  waves and reflections; the air wave; noise of every kind listed in the spec.
- **Truth:** M0 under each window, each trace's surface-wave window, each body wave's and the air
  wave's arrival times, true Vs under each position.
- **Seeds:** every random draw from a `numpy.random.Generator` seeded per line, so the same spec
  gives the same arrays to the last bit.
- **Tooling:** ruff and pyright (strict) clean. Tests in `sigpipe/tests/synthetic/`, each under
  about 10 s, since sigpipe has no slow marker. Commits on `agent/workflow`, no Co-Authored-By
  line, nothing pushed.
- **No p2:** no value in this step comes from active_p2 or passive_p2. The ranges below are
  generic near-surface ranges.
- **Records:** written as MiniSEED. obspy cannot write SEG-2, so no file carries a trigger header.
  A trigger error is in the data (the shot after t = 0), for the workflow to find from first
  breaks.

## Review Focus

- **A mode with a cut-off:** M1 and M2 don't exist below their cut-off, where surf96 returns
  fewer values. The modal sum must skip the missing frequencies, leaving no NaN in any record
  (test in Task 3).
- **A ground where surf96 finds no M0:** sigpipe-core raises `DispersionError`. Drawing a ground
  redraws, from the same seeded generator, until M0 exists at every frequency of the grid, so
  determinism holds (test in Task 1).
- **A receiver at the source:** `hankel2(0, 0)` is infinite. Distances are floored at half a
  receiver spacing (test in Task 3).
- **Passive noise from one direction only:** the records are still made, and the truth still
  holds. The correlations are lopsided, which is the case later steps must meet (test in Task 5).
- **A profile written to disk:** `load_profile` must read it back with the same receivers,
  sources and sampling. A passive line has no `source_positions.yaml` (test in Task 6).

---

### Task 1: Grounds

**Files:**
- Create: `sigpipe/src/sigpipe/synthetic/__init__.py` (empty but for its docstring)
- Create: `sigpipe/src/sigpipe/synthetic/grounds.py`
- Test: `sigpipe/tests/synthetic/test_grounds.py`

**Interfaces:**
- Produces:
  - `Ground`: a frozen dataclass with `thickness: tuple[float, ...]` (m, the last layer's
    ignored: the half-space), `vs: tuple[float, ...]`, `vp: tuple[float, ...]` (m/s) and
    `rho: tuple[float, ...]` (kg/m³). Validated: equal lengths, at least 2 layers, all positive,
    vp > vs·√2.
  - `class Family(StrEnum)`: GRADIENT, STEPS, INVERSION, STIFF_CRUST, THIN_LAYERS,
    SHALLOW_BEDROCK, DEEP_BEDROCK. Plus `water_table(ground, depth_m) -> Ground`, which sets
    vp = max(vp, 1500) below `depth_m` and leaves vs as it is.
  - `draw_ground(family: Family, rng: np.random.Generator) -> Ground`
  - `class Lateral(StrEnum)`: NONE, GRADUAL, FAULT, CHANNEL.
  - `LineGround`: a frozen dataclass: `kind: Lateral`, `left: Ground`, `right: Ground`,
    `x0: float`, `x1: float`. Its method `at(x: float) -> Ground` returns:
    - NONE: `left`;
    - GRADUAL: layer-by-layer interpolation from `left` at x0 to `right` at x1, same layer count;
    - FAULT: `left` before x0, `right` after;
    - CHANNEL: `right` (the softer lens) between x0 and x1, `left` elsewhere.
  - `draw_line_ground(family: Family, lateral: Lateral, length_m: float, rng: np.random.Generator) -> LineGround`

The ranges for `draw_ground` (Vs in m/s, thickness in m; Vp/Vs drawn in 1.7 to 3.5; rho in 1600
to 2200 kg/m³):
- **GRADIENT:** 4 to 7 layers, the top Vs 100 to 250, each layer ×1.15 to ×1.5, thicknesses 1 to
  6, the half-space 400 to 1200.
- **STEPS:** 2 to 4 layers, the top 100 to 300, jumps ×1.5 to ×3, the half-space 500 to 1500.
- **INVERSION:** soft (100 to 250) over a stiffer layer (×1.5 to ×2.5) over a softer one (×0.5
  to ×0.8 of the stiff one) over the half-space (400 to 1000).
- **STIFF_CRUST:** a crust 0.5 to 2 thick (300 to 600) over soft soil (100 to 200, 3 to 8
  thick), the half-space 400 to 900.
- **THIN_LAYERS:** 6 to 10 layers 0.5 to 1.5 thick, Vs alternating ±10 to 25 % around a gradient
  from 150 to 500.
- **SHALLOW_BEDROCK:** soft (150 to 300) over bedrock (800 to 2000) at 2 to 8.
- **DEEP_BEDROCK:** a gradient over bedrock (800 to 2000) at 15 to 40.

Task 2 adds the check that M0 exists at every frequency of the grid. Here a draw is only
validated as a `Ground`.

- [ ] **Step 1: Write the failing tests**

```python
def test_every_family_draws_a_valid_ground():
    rng = np.random.default_rng(1)
    for family in Family:
        for _ in range(20):
            g = draw_ground(family, rng)
            assert len(g.vs) == len(g.vp) == len(g.rho) == len(g.thickness) >= 2
            assert all(v > 0 for v in g.vs) and all(p > s * 2 ** 0.5 for p, s in zip(g.vp, g.vs))

def test_draws_are_deterministic():
    a = [draw_ground(f, np.random.default_rng(7)) for f in Family]
    b = [draw_ground(f, np.random.default_rng(7)) for f in Family]
    assert a == b

def test_water_table_raises_vp_only():
    g = draw_ground(Family.GRADIENT, np.random.default_rng(3))
    w = water_table(g, depth_m=2.0)
    assert w.vs == g.vs and min(w.vp[1:]) >= 1500.0

def test_line_ground_lateral_kinds():
    rng = np.random.default_rng(5)
    line = draw_line_ground(Family.STEPS, Lateral.FAULT, 100.0, rng)
    assert line.at(line.x0 - 1) == line.left and line.at(line.x0 + 1) == line.right
    flat = draw_line_ground(Family.STEPS, Lateral.NONE, 100.0, rng)
    assert flat.at(0.0) == flat.at(100.0)
```

- [ ] **Step 2: Run them and see them fail.** `uv run pytest tests/synthetic/test_grounds.py -q` in sigpipe fails: the module does not exist.
- [ ] **Step 3: Implement `grounds.py`** as the Interfaces above say. GRADUAL interpolates two draws of the same family, the second given the first's layer count.
- [ ] **Step 4: Run them and see them pass.**
- [ ] **Step 5: Commit** `git add src/sigpipe/synthetic tests/synthetic/test_grounds.py && git commit -m "Synthetic grounds: layered families and their changes along a line"`

### Task 2: Modes

**Files:**
- Create: `sigpipe/src/sigpipe/synthetic/modes.py`
- Test: `sigpipe/tests/synthetic/test_modes.py`

**Interfaces:**
- Consumes: `Ground` (Task 1).
- Produces:
  - `phase_velocities(ground: Ground, mode: int, fs: np.ndarray) -> np.ndarray`: m/s, NaN where
    the mode doesn't exist. It calls `sigpipe_core.phase_dispersion` with the ground's own vp and
    rho, in km and g/cm³ as `sigpipe.algorithms.inversion.rayleigh.seismic.forward` passes them,
    and is cached per (ground, mode, fs bytes).
  - `group_velocities(ground: Ground, mode: int, fs: np.ndarray) -> np.ndarray`:
    U = c / (1 − (f / c)·dc/df), with dc/df by central differences on `fs`; NaN where c is NaN.
  - `path_slowness(line: LineGround, xa: float, xb: float, mode: int, fs: np.ndarray, step_m: float = 1.0) -> np.ndarray`:
    the mean of 1 / phase velocity over the grounds sampled every `step_m` from xa to xb (local
    1D). NaN where any sample lacks the mode.
  - `GRID = np.arange(1.0, 120.5, 0.5)`: the frequencies (Hz) every ground's M0 must exist at.
  - Task 1's `draw_ground` is changed here to redraw, from the same `rng`, until
    `phase_velocities(ground, 0, GRID)` is finite everywhere. sigpipe-core's `DispersionError`
    counts as missing.

- [ ] **Step 1: Write the failing tests**

```python
def test_half_space_m0_is_the_rayleigh_velocity():
    g = Ground(thickness=(10.0, 10.0), vs=(300.0, 300.0), vp=(600.0, 600.0), rho=(1800.0, 1800.0))
    c = phase_velocities(g, 0, np.linspace(5, 80, 40))
    assert np.allclose(c, 0.9194 * 300.0, rtol=0.01)  # Poisson 1/3

def test_m0_spans_top_layer_to_half_space():
    g = Ground(thickness=(4.0, 10.0), vs=(150.0, 600.0), vp=(400.0, 1400.0), rho=(1700.0, 2000.0))
    c = phase_velocities(g, 0, np.array([2.0, 100.0]))
    assert c[1] == pytest.approx(0.92 * 150.0, rel=0.04) and c[0] > 0.75 * 600.0

def test_higher_mode_missing_below_its_cut_off_is_nan():
    g = Ground(thickness=(4.0, 10.0), vs=(150.0, 600.0), vp=(400.0, 1400.0), rho=(1700.0, 2000.0))
    c1 = phase_velocities(g, 1, np.linspace(1, 100, 100))
    assert np.isnan(c1[0]) and np.isfinite(c1[-1])

def test_every_draw_has_m0_on_the_whole_grid():
    rng = np.random.default_rng(1)
    for family in Family:
        for _ in range(10):
            assert np.isfinite(phase_velocities(draw_ground(family, rng), 0, GRID)).all()

def test_group_velocity_below_phase_velocity_for_normal_dispersion():
    g = Ground(thickness=(4.0, 10.0), vs=(150.0, 600.0), vp=(400.0, 1400.0), rho=(1700.0, 2000.0))
    fs = np.linspace(5, 60, 56)
    assert np.all(group_velocities(g, 0, fs)[5:-5] < phase_velocities(g, 0, fs)[5:-5])
```

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement `modes.py`.**
- [ ] **Step 4: Run them and see them pass.**
- [ ] **Step 5: Commit** `git commit -m "Synthetic modes: phase and group velocities of any ground, slowness along a path"`

### Task 3: Shots

**Files:**
- Create: `sigpipe/src/sigpipe/synthetic/shots.py`
- Test: `sigpipe/tests/synthetic/test_shots.py`

**Interfaces:**
- Consumes: `LineGround`, `phase_velocities`, `group_velocities`, `path_slowness`.
- Produces:
  - `Wavelet`: a frozen dataclass `fmin: float, fmax: float` (Hz): flat between them, Gaussian
    edges a fifth of each band edge wide, zero phase, starting at the shot.
  - `ShotContent`: a frozen dataclass:
    - `excitation: tuple[tuple[int, float, float, float], ...]` (mode, strength, fmin, fmax: the
      band where the mode is excited);
    - `direct_p: float`, `head_waves: float`, `reflections: float`, `air_wave: float`: each the
      strength relative to M0's peak, 0 for none;
    - `q: float = 30.0` (the surface waves' quality factor).
  - `ShotTruth`: a frozen dataclass:
    - `surface_window: np.ndarray`, shape (receivers, 2): the start and end, in seconds, between
      which a trace holds at least 99 % of its surface-wave energy;
    - `arrivals: dict[str, np.ndarray]`: "direct_p", "head_p_<k>", "head_s_<k>", "reflection_<k>"
      and "air", each (receivers,) in seconds, NaN where a head wave does not exist (before its
      critical distance).
  - `synthesize_shot(line: LineGround, source_x: float, receiver_x: np.ndarray, sampling_hz: float, duration_s: float, wavelet: Wavelet, content: ShotContent, shot_time_s: float = 0.0) -> tuple[np.ndarray, ShotTruth]`:
    the traces (receivers × samples, float64) and their truth. The shot's time is `shot_time_s`
    within the record (a trigger error when > 0).

How each part is made:
- **The surface waves:** for each mode, in the frequency domain, at distance r = max(|x − s|,
  spacing/2):
  - the Hankel term `hankel2(0, ω·S·r)`, where S is `path_slowness` from the source to the
    receiver;
  - times the mode's excitation band, the wavelet, and the damping exp(−ω·S·r/(2Q));
  - summed over modes, NaN frequencies skipped;
  - `irfft` to `duration_s`.
- **The body waves**, as band-limited pulses, kinematic, from the ground under the shot (`at(s)`):
  - the direct P, at r/vp₁;
  - each interface k's P and S head waves, beyond their critical distance at the intercept-time
    line;
  - reflections at √(t₀² + r²/v_rms²);
  - amplitudes falling as 1/r.
- **The air wave**, at 343 m/s, high-passed above 30 Hz.
- **`surface_window`** is measured, not assumed: from the modal-only traces' cumulative energy,
  the 0.5 % and 99.5 % times.

- [ ] **Step 1: Write the failing tests**

```python
def test_the_image_ridge_follows_the_true_m0():
    # Noise-free, M0 alone: the phase-shift image's maximum within 2 % of the true M0 at 10-60 Hz.
    ...
    assert np.median(np.abs(picked / true - 1)) < 0.02

def test_surface_window_holds_the_modal_energy():
    xt, truth = synthesize_shot(... content with surface waves only ...)
    inside = energy within truth.surface_window per trace
    assert np.all(inside / total >= 0.99)

def test_direct_p_first_break_is_at_r_over_vp1():
    xt, truth = synthesize_shot(... content with direct_p only ...)
    assert np.allclose(first_breaks(xt), truth.arrivals["direct_p"], atol=2 / sampling_hz)

def test_head_wave_only_beyond_its_critical_distance():
    _, truth = synthesize_shot(...)
    crit = np.isnan(truth.arrivals["head_p_1"])
    assert crit[:3].all() and not crit[-3:].any()

def test_air_wave_at_343_m_per_s():
    _, truth = synthesize_shot(...)
    assert np.allclose(truth.arrivals["air"], offsets / 343.0)

def test_no_nan_when_a_mode_has_a_cut_off_and_a_receiver_sits_on_the_source():
    xt, _ = synthesize_shot(line, source_x=receiver_x[3], ...)  # a receiver at the source
    assert np.isfinite(xt).all()
```

The `...` stand for the test's shot. Each test builds it from a fixed `LineGround` (Task 1's
`Ground` written out, NONE lateral), 24 receivers 2 m apart, 1000 Hz, 2 s, `Wavelet(3, 80)`, the
content named in the comment. `first_breaks` is the first sample over 5 % of a trace's peak.

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement `shots.py`.**
- [ ] **Step 4: Run them and see them pass.**
- [ ] **Step 5: Commit** `git commit -m "Synthetic shots: modes in the Hankel form, body waves and the air wave from the layers, their truth"`

### Task 4: Noise and defects

**Files:**
- Create: `sigpipe/src/sigpipe/synthetic/noise.py`
- Test: `sigpipe/tests/synthetic/test_noise.py`

**Interfaces:**
- Produces, each returning a new array and never changing its input. `xt` is receivers ×
  samples; `level` is measured as the median trace's RMS inside its surface window:
  - `add_white(xt, snr_db, rng, band=None) -> np.ndarray`: white, or band-limited to `band` (Hz).
  - `add_bursts(xt, count, rng) -> np.ndarray`: short broadband bursts on a few neighbouring
    traces.
  - `add_moving_source(xt, receiver_x, sampling_hz, speed_mps, strength, rng) -> np.ndarray`: a
    vehicle passing along the line, as a moving point source radiating band 5 to 40 Hz.
  - `dead(xt, traces)`, `clipped(xt, traces, fraction)`, `reversed_polarity(xt, traces)`,
    `ringing(xt, traces, hz, strength)`.

- [ ] **Step 1: Write the failing tests**

```python
XT = np.sin(2 * np.pi * 20 * np.arange(2000) / 1000)[None, :] * np.ones((24, 1))

def test_white_noise_reaches_its_snr_within_1_db():
    noisy = add_white(XT, snr_db=20.0, rng=np.random.default_rng(0))
    snr = 10 * np.log10((XT ** 2).mean() / ((noisy - XT) ** 2).mean())
    assert abs(snr - 20.0) <= 1.0 and XT[0, 0] == 0.0  # the input untouched

def test_dead_trace_is_zero_and_others_untouched():
    out = dead(XT, traces=[3])
    assert not out[3].any() and np.array_equal(out[[0, 1, 2, 4]], XT[[0, 1, 2, 4]])

def test_clipped_trace_never_exceeds_its_level():
    out = clipped(XT, traces=[5], fraction=0.3)
    assert np.abs(out[5]).max() <= 0.3 * np.abs(XT[5]).max() + 1e-12

def test_reversed_trace_is_negated():
    assert np.array_equal(reversed_polarity(XT, traces=[7])[7], -XT[7])

def test_moving_source_energy_travels_along_the_line():
    out = add_moving_source(np.zeros_like(XT), np.arange(24) * 2.0, 1000.0, speed_mps=10.0,
                            strength=1.0, rng=np.random.default_rng(0))
    peaks = np.abs(out).argmax(axis=1)
    assert peaks[-1] > peaks[0]  # it passes the first receiver before the last
```

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement `noise.py`.**
- [ ] **Step 4: Run them and see them pass.**
- [ ] **Step 5: Commit** `git commit -m "Synthetic noise and bad traces"`

### Task 5: Passive records

**Files:**
- Create: `sigpipe/src/sigpipe/synthetic/passive.py`
- Test: `sigpipe/tests/synthetic/test_passive.py`

**Interfaces:**
- Consumes: `LineGround`, `path_slowness`.
- Produces:
  - `NoiseField`: a frozen dataclass `sources: int`, `distance_m: tuple[float, float]` (how far
    the sources are from the line's middle), `azimuth_spread_deg: float` (360: from every
    direction; 30: from one side), `azimuth_deg: float` (the main direction), and `band: tuple[float, float]`.
  - `synthesize_passive(line: LineGround, receiver_x: np.ndarray, sampling_hz: float, duration_s: float, field: NoiseField, rng: np.random.Generator) -> np.ndarray`:
    the traces (receivers × samples). Each source emits random noise in its band, through M0 and
    M1 in the far-field form exp(−iω·S·r)/√r (sources far: no Hankel needed). The sources are
    summed one at a time, so memory stays one source's spectrum.

- [ ] **Step 1: Write the failing tests**

```python
def test_isotropic_noise_correlations_follow_the_true_m0():
    # 30 s, 24 receivers 2 m apart, 100 sources from every direction, 500 Hz: the correlations
    # of each receiver with the first, stacked over 1 s segments, then phase-shifted: the
    # ridge's median within 5 % of the true M0 over 10-40 Hz.
    ...
    assert np.median(np.abs(ridge / true - 1)) < 0.05

def test_one_sided_noise_still_makes_records():
    xt = synthesize_passive(..., NoiseField(..., azimuth_spread_deg=30.0, ...), rng)
    assert np.isfinite(xt).all() and xt.std() > 0
```

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement `passive.py`.**
- [ ] **Step 4: Run them and see them pass.**
- [ ] **Step 5: Commit** `git commit -m "Synthetic passive records: distant noise sources through the ground's modes"`

### Task 6: Lines and their truth

**Files:**
- Create: `sigpipe/src/sigpipe/synthetic/lines.py`
- Test: `sigpipe/tests/synthetic/test_lines.py`

**Interfaces:**
- Consumes: every module above.
- Produces:
  - `LineSpec`: a frozen dataclass:
    - `mode: Literal["active", "passive-active", "passive"]`;
    - `family: Family`, `lateral: Lateral`;
    - `receivers: int`, `spacing_m: float`, `sampling_hz: float`, `duration_s: float`;
    - `shots_every: int | None` (interior shots every so many receivers; None: the two ends
      only);
    - `content: ShotContent`, `wavelet: Wavelet`;
    - `noise_snr_db: float`, `bursts: int`, `moving_source: float`;
    - `bad_traces: tuple[tuple[str, int], ...]` (kind, receiver);
    - `trigger_error_s: tuple[float, float]` (the range a shot's error is drawn in; (0, 0) for
      none);
    - `field: NoiseField | None` (passive only);
    - `seed: int`.
  - `Truth`, with methods:
    - `m0_under(first_x: float, last_x: float, fs: np.ndarray) -> np.ndarray`: M0 of the mean
      slowness under the span;
    - `surface_window(record: str) -> np.ndarray`;
    - `arrivals(record: str) -> dict[str, np.ndarray]`;
    - `shot_time(record: str) -> float`;
    - `vs_at(x: float) -> Ground`.
  - `SyntheticLine`: a frozen dataclass `spec: LineSpec`, `receiver_x: np.ndarray`,
    `records: dict[str, np.ndarray]` (file name → traces), `sources: dict[str, float]` (empty for
    passive), `truth: Truth`.
  - `make_line(spec: LineSpec) -> SyntheticLine`
  - `write_profile(line: SyntheticLine, folder: Path) -> None`: the records as MiniSEED
    (`<n>.mseed`), `receiver_positions.yaml`, and, for shots, `source_positions.yaml`, all as
    `sigpipe.masw.profiles` reads them.

The geometry:
- **Shots:** one past each end, 1 to 10 spacings out, plus the interior shots when
  `shots_every` is set.
- **Passive-active lines:** the same shots as an active line.
- **Passive lines:** records of `duration_s` from the noise field.

- [ ] **Step 1: Write the failing tests**

```python
def test_a_written_profile_reads_back(tmp_path):
    line = make_line(spec)
    write_profile(line, tmp_path / "input" / "syn")
    profile = load_profile("syn", Workspace(input_dir=tmp_path / "input", output_dir=tmp_path / "out"))
    assert len(profile.receivers) == spec.receivers and len(profile.records) == len(line.records)

def test_a_passive_line_has_no_sources_file(tmp_path): ...

def test_m0_under_a_window_is_the_mean_ground_s(): ...  # on a FAULT line, a window over the
    # fault gets a velocity between the two sides' at every frequency

def test_same_spec_same_arrays():
    assert all(np.array_equal(make_line(spec).records[k], make_line(spec).records[k]) for k in make_line(spec).records)

def test_trigger_error_puts_the_shot_after_zero():
    line = make_line(replace(spec, trigger_error_s=(0.01, 0.02)))
    assert all(0.01 <= line.truth.shot_time(name) <= 0.02 for name in line.records)
```

The workspace is `sigpipe.masw.workspace.Folders(input_dir=..., output_dir=..., workers=1)`,
as sigpipe's own run tests build it.

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement `lines.py`.**
- [ ] **Step 4: Run them and see them pass.**
- [ ] **Step 5: Commit** `git commit -m "Synthetic lines: geometry, records and truth, written as a PAC profile"`

### Task 7: The library

**Files:**
- Create: `sigpipe/src/sigpipe/synthetic/library.py`
- Test: `sigpipe/tests/synthetic/test_library.py`

**Interfaces:**
- Consumes: `LineSpec`.
- Produces:
  - `library() -> tuple[LineSpec, ...]`: 260 specs (180 active, 40 passive-active, 40 passive),
    fixed. Each spec is drawn from `np.random.default_rng(2026)` in a fixed order: the family ×
    lateral kind cycled, then the geometry, content and noise drawn in the ranges below.
  - `smoke() -> tuple[LineSpec, ...]`: 12 specs from `library()`, one per family plus one per
    mode, for fast tests.

The ranges:
- **Geometry:** spacing in {0.5, 1, 1.5, 2, 3, 5} m; receivers in {24, 48, 72, 96}; sampling in
  {500, 1000, 2000} Hz; active duration 1 to 4 s; passive 60 to 300 s.
- **Content:** M1 and M2 strength 0 to 1.2 times M0's, over random high bands; direct P 0.05 to
  0.8; head waves 0 to 0.6; reflections 0 to 0.2; air wave 0 to 0.5.
- **Noise:** SNR in {10, 20, 40} dB; 0 to 3 bursts; a moving source on one line in four; 0 to 3
  bad traces; trigger errors 0 or 1 to 20 ms on one line in three.
- **Lines:** a water table on one line in four.
- **Passive fields:** 50 to 400 sources, spread 30° to 360°.

- [ ] **Step 1: Write the failing tests**

```python
def test_library_is_fixed_and_covers_every_case():
    specs = library()
    assert specs == library() and len(specs) == 260
    assert {s.family for s in specs} == set(Family) and {s.lateral for s in specs} == set(Lateral)
    assert {s.mode for s in specs} == {"active", "passive-active", "passive"}
    assert any(s.content.air_wave > 0 for s in specs) and any(s.trigger_error_s != (0, 0) for s in specs)

def test_smoke_set_is_a_subset():
    assert set(smoke()) <= set(library()) and len(smoke()) == 12
```

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement `library.py`.**
- [ ] **Step 4: Run them and see them pass.**
- [ ] **Step 5: Commit** `git commit -m "The synthetic library: 260 seeded lines over every family, change, geometry and noise"`

### Task 8: Scores

**Files:**
- Create: `sigpipe/src/sigpipe/synthetic/scoring.py`
- Test: `sigpipe/tests/synthetic/test_scoring.py`

**Interfaces:**
- Consumes: `Truth`, `ShotTruth`.
- Produces:
  - `MuteScore(surface_kept: float, other_removed: float)`, from
    `mute_score(raw: np.ndarray, muted: np.ndarray, surface: np.ndarray, body: np.ndarray) -> MuteScore`.
    `surface` and `body` are the record's surface-wave-only and body-and-air-only parts (the
    generator keeps them apart):
    - `surface_kept` is the energy of `surface` the mute keeps, as a share: ‖mask·surface‖² /
      ‖surface‖², the mask being muted / raw where raw ≠ 0;
    - `other_removed` is 1 − ‖mask·body‖² / ‖body‖², over the body waves arriving outside the
      surface waves' velocities only.
  - `M0Score(median_error: float, within_5: float)`, from
    `m0_score(fs, vs, true_vs_at_fs) -> M0Score`: the median of |vs/true − 1|, and the share of
    points within 5 %.
  - `length_ratio(errors_by_length: Mapping[int, float], chosen: int) -> float`: the chosen
    length's error over the best length's.
  - `vs_score(depths, vs, true_ground, informed_m) -> float`: the median |Vs/true − 1| down to
    `informed_m`.
  - `band_kept(image_band: tuple[float, float], true_fs: np.ndarray) -> float`: the share of
    the frequencies where the true M0 holds energy (`true_fs`) that lie inside the image's band.

`make_line` keeps each record's surface-wave-only and body-and-air-only parts in `Truth` (as
`parts(record) -> tuple[np.ndarray, np.ndarray]`). That is a change to Task 6's `Truth`; add it
there in this task.

- [ ] **Step 1: Write the failing tests**

```python
def test_no_mute_keeps_everything_and_removes_nothing():
    s = mute_score(raw, raw, surface, body)
    assert s.surface_kept == pytest.approx(1.0) and s.other_removed == pytest.approx(0.0)

def test_a_perfect_mute_keeps_the_surface_waves_and_removes_the_rest():
    s = mute_score(raw, surface + inside_body, surface, body)  # inside: body waves within the
    assert s.surface_kept == pytest.approx(1.0) and s.other_removed == pytest.approx(1.0)  # cone

def test_m0_score_on_a_curve_5_percent_off():
    fs = np.linspace(5, 50, 46); true = 200 + 1000 / fs
    s = m0_score(fs, true * 1.05, true)
    assert s.median_error == pytest.approx(0.05) and s.within_5 == pytest.approx(1.0)

def test_length_ratio_is_1_for_the_best_length():
    assert length_ratio({9: 0.04, 13: 0.02, 17: 0.03}, chosen=13) == pytest.approx(1.0)
    assert length_ratio({9: 0.04, 13: 0.02}, chosen=9) == pytest.approx(2.0)

def test_band_kept_counts_the_true_frequencies_inside():
    assert band_kept((10.0, 40.0), np.array([5.0, 10.0, 20.0, 40.0, 60.0])) == pytest.approx(0.6)
```

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement `scoring.py`** and `Truth.parts`.
- [ ] **Step 4: Run them, and the whole synthetic suite, and see them pass.**
- [ ] **Step 5: Commit** `git commit -m "Synthetic scores: the mute, M0, the window length and Vs against the truth"`

### Task 9: A look at the library, for you to validate

**Files:**
- Create: `sigpipe/scripts/synthetic_sheet.py`: draws, for `smoke()`, each line's ground, a
  shot's gather with its true surface window and arrivals drawn, and an image with the true M0.
  It writes one PNG per line into a folder given on the command line.

- [ ] **Step 1: Run it** to a scratch folder and look at the 12 sheets. Body waves must show as
  separate arrivals, the surface waves inside their window, and the true M0 on the image's
  slowest ridge where it holds energy.
- [ ] **Step 2: Show you the sheets** (an artifact page) and ask you to validate the generator's
  realism before step 1 uses it.
- [ ] **Step 3: Commit** `git commit -m "A sheet of the synthetic library's smoke lines"`
