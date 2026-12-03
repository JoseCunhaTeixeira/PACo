# Step 0 follow-up: the curve count, and lines that vary — design

Date: 2026-12-02. Follows the adaptive workflow's step 0 ("The synthetic lines (step 0)" in
`2026-12-01-adaptive-workflow-design.md`; plan `../plans/2026-12-01-step0-synthetic-lines.md`;
ledger, rulings R1 to R56, in `sigpipe/.superpowers/sdd/2026-12-01-step0-synthetic-lines/`).

## Why

- Every later step scores against the synthetic lines' truth, and every inversion rests on the
  same dispersion curves. Step 0's final review found that surf96's search can return a higher
  root as M0 (R56: library lines 121, 178, 205), its answer depending on the frequency axis
  asked. Higher modes skip roots the same way, and a wrong M0 lifts every mode above it. The
  user wants this fixed for every caller and every mode, and fast enough for inversion.
- The library's ground changes at most once per line, and a line holds at most 13 shots. Real
  lines vary along their whole length and are shot all along it. P2 is an example: 96
  receivers 1.5 m apart, 97 shots, one between each pair, and a picked M0 that at 15 Hz runs
  243, 344, 207 then 410 m/s along 140 m (±12 % at 30 Hz). The workflow works window by window
  along a line, stacking each window's shots (a P2 window: 7 receivers, 36 shots), so the
  synthetic lines must look like that.

## Goals

1. One root count in sigpipe's core, used by every caller, right for any mode (Rayleigh and
   Love) on any frequency axis. The user works with Rayleigh waves; Love waves come along, since
   the core computes both (the user's, 2026-12-02).
2. Fast enough for inversion: the target is an inversion within 1.5 times today's time.
3. Synthetic lines whose ground varies along them and that are shot along them, in varied
   geometries. The library is redrawn once and re-pinned.
4. The validation page's six questions settled.
5. A comparison at the end: results and inversion time, old search against new.

## Non-goals

- Exciting the modes from the ground's response (they stay excited by band).
- Parallel frequencies inside the core (see Part 1).
- Full-waveform modelling or 2D media: each position stays local 1D, and paths stay integrals
  along the line.
- Lines that copy P2. Receiver counts, spacings and shot densities stay varied.

## Anti-goals

- A fix that is right only on the grounds or axes it was tested on. That is what failed at
  R53 and R56.
- An inversion that gets slower without the user knowing the figure.
- Rules, ranges or lines tuned to P2 or to the test lines. P2 is a check of realism, never a
  target.

## Constraints

- **The core ships as wheels.** sigpipe pins `sigpipe-core==0.1.0` from its wheel index, and
  PAC, PACo and santiludo get the core through that release.
  - Work on the core with `uv pip install ./core`, then `uv run --no-sync` in sigpipe, which
    keeps the local core.
  - In PAC and PACo, install the local core into their venvs too (`UV_NO_SYNC=1`) before
    running their suites.
  - The fix bumps the core's version (0.2.0). Its release (a pushed `core-v0.2.0` tag) and the
    new pins in sigpipe, santiludo and the locks are the user's step. Nothing is pushed.
- **Every caller of the search:**
  - the samplers (`core/src/data.rs`, DREAM and transdimensional, step 5 m/s);
  - `sigpipe_core.phase_dispersion` (default step 5 m/s) and `rayleigh_phase`;
  - sigpipe's seismic and petrophysical forward models, `masw/inversion/measuring.py`, and
    `dataio` forward and plotting;
  - the synthetic modes (step 0.2 m/s);
  - santiludo.
  - PAC and PACo compute no curves of their own.
- **Inversions already use every core.** They run one thread per process
  (`sigpipe.workers.one_thread_each`), their chains in processes.
- **The machine:** 12 cores, 30 GB. The library is made four lines at a time.
- **Process:**
  - subagent-driven, an implementer and a reviewer per task;
  - branch `agent/workflow` in each repo, no worktree;
  - commits without a Co-Authored-By line; nothing pushed or merged;
  - `UV_NO_SYNC=1` in PAC and PACo;
  - temporary files in `~/tmp`, cleaned up after;
  - concise docs.

## Approaches

**The curve fix.** The user chose a count at every frequency and asked for it to be fast.
- Chosen: count the roots up from the bottom at each frequency, with a coarse step, and switch
  to the fine step only where the period equation dips toward zero without changing sign. The
  whole scan runs in Rust as one loop.
- Rejected: the fine step (0.2 m/s) everywhere. It costs 40 to 55 times today's search at the
  inversions' step, which is too slow for inversion.
- Rejected: keeping the tracked search and adding frequencies where curves crowd. It is right
  only if it spots every crowding.
- Dropped: a thin-layer solver, which finds all modes at once. It would change the forward
  model the inversions rest on.

**The ground along a line.**
- Chosen: one ground per line, its layers varied smoothly along it by random curves of a drawn
  size and length. This sets the variation's size directly.
- Rejected: a chain of grounds drawn along the line and blended. Neighbours would differ as
  much as two random grounds do, so the size is not controlled.
- Dropped: a 2D grid model, which gains nothing for local 1D modes.

## Part 1: the curve count (sigpipe core)

**Decided:**
- **Each period is searched on its own.**
  - The period equation is scanned up from today's floor: 0.9 times the half-space Rayleigh
    velocity of the slowest layer, or the slowest P velocity of a fluid layer.
  - The scan goes up to today's top, the fastest Vs.
  - Each sign change is a root, and root n, counted from 0, is mode n.
  - Roots are refined as today (Illinois regula falsi to `TOLERANCE`).
- **Coarse and fine steps.** The scan takes a coarse step. Where the equation dips toward zero
  without changing sign, two roots may hide, and a fine search there decides whether zero or
  two roots lie in the dip and brackets them.
- **One Rust loop over every period**, with no Python call per period. One scan per period
  serves every mode up to the one asked.
- **Per-period results.** A period where a mode is missing says so, and the synthetic modes
  read that. The callers' APIs keep their meaning: `DispersionError` where they raise today,
  and 0 where a higher mode does not exist.
- **Above the half-space's Vs** (the user's, 2026-12-02). Where a layer is faster than the
  half-space, the count returns roots up to the fastest Vs, as today: surf96's continuation,
  partly leaky waves, which the thin-layer method cannot judge. The core keeps them, so the
  inversions see what they see today. The synthetic modes drop every value at or above the
  half-space's Vs, so the gathers and the true curves carry only waves trapped near the
  surface.
- **No parallel frequencies.** The inversions already occupy every core with one thread per
  process, and threads inside the core would compete for those cores. Revisit this only if
  the comparison shows that a caller computing curves one at a time is too slow. (My call: the
  user was unsure.)
- **The old tracked search stays**, reachable only through a switch that the comparison uses,
  until the user has read the comparison.
- **The synthetic modes' workaround goes:** `modes._computed`'s retry period by period.

**Requirements, each a test:**
- **Root order.** Every mode up to at least M5, at every period, Rayleigh and Love, equals a
  reference scan at the fine step (0.2 m/s) everywhere. This holds on grounds where modes
  crowd: every family, the grounds of step 0's library lines 121, 178 and 205, and velocity
  inversions and stiff crusts drawn widely.
- **Any axis.** A mode's velocity at a period is the same, to the refinement's tolerance,
  whichever other periods are asked with it.
- **Close roots.** A built case with two roots closer than the coarse step finds both.
- **Poles.** A sign change across a pole of the period equation is not a root. Love waves'
  normalized equation can have one (`surf96.rs`, line 57).
- **Speed.** Each curve is timed against today's search at the inversions' step (5 m/s) and at
  0.2 m/s. Target: the inversion within 1.5 times today's time (my call). If the target is
  missed, the comparison says by how much and where the time goes. disba (surf96's tracked
  search in numba) and the thin-layer method are timed beside them (the user's, 2026-12-02).
- **An independent check** (the user's, 2026-12-02). The thin-layer method gets every mode at
  once, as the eigenvalues of a matrix, with no root search, so it cannot skip one.
  - sigpipe's own, in the core's Rust, optimised so that its speed compares with the count's
    (the user's), and sharing no code with surf96. Solid layers only.
  - Checked first against answers that owe nothing to the core: a half-space's Rayleigh
    velocity, M0's limit at high frequency, disba's reference curves, and Love waves in a layer
    over a half-space.
  - The count then agrees with it mode by mode, Rayleigh and Love, on the fixture's grounds and
    grounds of every family, wherever it resolves the mode: below the half-space's Vs, and apart from its
    neighbours by more than its error. (My calls: its own module, no code shared with surf96;
    pure Rust, no system LAPACK, so the wheels build as today; solid layers only, since no
    family has a water layer.)

**Left to the builder:**
- the steps' values (absolute, or relative to c);
- the dip test;
- how the switch to the old search is exposed.

## Part 2: lines that vary, shot along them (sigpipe.synthetic)

**The ground:**
- **Smooth variation.** Each line takes one ground from its family. The thickness and the
  velocities (Vs, Vp, with density following) of each layer are varied along the line by
  smooth random curves.
  - The size is drawn per line: thickness up to about ±50 %, velocities up to about ±25 %.
  - The length is drawn per line, about 10 to 80 m.
  - The layers' curves are partly correlated.
  - Vp stays above Vs·√2, and the water table works as today.
- **The family's character holds at every point,** within its own bounds. That means a
  gradient's rise, the steps' contrasts, an inversion's soft layer, and a crust over its soil.
  A variation that breaks it is drawn again. The half-space varies too, within its family's
  bounds. The count keeps surf96's top, the fastest Vs. (My call.)
- **Kinds of line:**
  - unchanged, about one line in eight;
  - varying;
  - varying, with a fault: another ground of the family beyond x0, as today, with both sides
    varying;
  - varying, with a channel: today's lens.
  - Today's gradual change becomes a varying line with a long length.
  - Every family meets every kind in every mode (active, passive-active, passive).
- **M0 at every lattice point.** As today, the ground is redrawn until M0 exists at every
  lattice point.
- **A check of realism, not a target.** From mild to strong, the library's spread of M0 along
  its lines covers real lines like P2.

**The shots:**
- **Interior shots** every 1 to 8 spacings, drawn per line, plus the end shots, 1 to 10
  spacings out as today.
- **Placement.** Half the lines put the shots between receivers, half a spacing off as in P2;
  the others put them at receivers.
- **The lattice** is fine enough that every shot stands on it.
- **Traffic** is heard in at most 3 shots, as today.
- **Receivers** stay at 24 to 96, and spacings at 0.5 to 5 m.

**The physics, from the page's questions:**
- **Damping by group velocity, in its causal form (question 2).** Changing the decay alone
  would put energy before the arrival again, as R19 found. With one Q in every layer, every
  velocity takes Kjartansson's factor, and a mode's wavenumber is then the elastic one at a
  shifted frequency:
  - k(f) = k_el(f_s) − i·ω_s·tan(πγ/2) / U(f_s), where f_s = f·(f/f_ref)^−γ, ω_s = 2πf_s,
    and U is the elastic group velocity at f_s.
  - This is the constant-Q wavenumber k_el(f_s·(1 − i·tan(πγ/2))) to first order in 1/Q, in
    its real part too (Task 7's review: up to 3.3 % of Re k off at Q 10 near an Airy phase,
    the records and the truth alike). The decay goes by the group velocity, about
    exp(−ωr/2QU), and the dispersion matches it.
  - Along a path, it takes the integrals of 1/c and of 1/U at f_s.
  - The shots, the passive field and the vehicle all use it (R22). Where U is not defined, use
    c.
  - The truth's attenuated M0 becomes (f/f_ref)^γ·c_el(f_s), against today's
    (f/f_ref)^γ·c_el(f). That moves it by about (c/U − 1)·γ·ln(f/f_ref): a few per cent at the
    band's ends at Q 10, and more where curves are steep. (My call.)
- **Q drawn per line (question 5):** log-uniform from 10 to 60 on shot lines, and 30 to 60 on
  passive lines.
- **The truth as today (question 1):** the mean slowness under a window.
- **Spacings and modes as they are (questions 3 and 4).**

**The library:**
- **260 lines, in the same mix of modes.** They are redrawn once with all of the above, then
  re-pinned (indices and digest).
- **The smoke set is chosen again.** It covers every family, kind, mode, traffic and both shot
  placements, and its fast tests stay about as fast as today.
- **Cost.** The cost model's estimate is about 45 minutes on one core, or 8 on four. The
  heaviest line stays under 3 minutes.
- **Memory.** Peak memory is measured. The heaviest line stays under about 4 GB, since four
  lines are made at a time (my call).
- **Step 0's six deferred minors** (in its ledger) are fixed along the way.

**The sheets and the page:**
- **Each sheet shows:**
  - the Vs section along the line;
  - the true M0 along it, as a pseudo-section like PAC's;
  - one shot gather;
  - the images of three windows (start, middle, end), each stacked from its shots as PAC
    does, with the truth over each.
- **The validation page is redrawn.** Its six questions are closed with these answers, and it
  asks new questions only where the new sheets raise them.

## Part 3: the comparison

- **Curves.** Old search against new, over a sample of the new library's grounds (every
  family and kind) and the grounds of step 0's lines 121, 178 and 205.
  - Modes M0 to M2 throughout, and up to M5 on a subset.
  - At 5 m/s and at 0.2 m/s, on two frequency axes.
  - Reported: the share of values that differ by more than 0.5 %, the largest differences,
    plotted examples, and the time per curve.
  - Both searches are also compared with the thin-layer method, mode by mode.
- **Inversions.** PAC's default inversion (sigpipe.masw.inversion: the transdimensional chains,
  then DREAM), old against new, with the same chains and cores. Each window runs three times:
  the old search with two seeds, and the new search with the first of them.
  - The new search's roots differ from the old ones by about a millionth even where the old
    search is right, so chains with the same seed drift apart by chance.
  - The two old runs measure that chance, in the models, the misfits and the times.
  - The new search's effect counts only beyond that spread.
  - About 10 P2 windows from run `20261201-123632-f14a` in `PAC/data/output/active_p2`.
    These are the active run's composite windows, the ones holding M0 and M1. Each window is
    inverted with every mode picked there (M0, M1, and M2 where picked), since higher modes are
    where crowding matters. PAC inverts the labels it is given. (My call.)
  - About 10 synthetic windows with a known truth, half of them where modes crowd.
  - Reported: the models (median and best), the misfit, the Vs error against the truth down to
    the depth informed, and the wall time.
- **Delivered as a private page for the user.**

## Part 4: the thin-layer method as a forward option (the user's request, 2026-12-02)

- sigpipe's seismic forward model (`fwd_seismic_phase`, `fwd_seismic_all_modes`) and the
  Forward transformer take an optional method: the count, the default, or the thin-layer method
  (`sigpipe_core.thin_layer_curves`), for a sigpipe pipeline that wants it. FORWARD_METHODS
  keeps one entry a model type; the method is a keyword the transformer passes on.
- It replaces nothing: the default stays the count everywhere, the samplers are unchanged, and
  nothing outside sigpipe names it.

## Part 5: after the comparison (the user's rulings, 2026-12-03)

- The old tracked search goes, with its switch (`SIGPIPE_CORE_SEARCH`), its tests and the
  comparison's script, which needs it: the comparison stays on its page and in git (2852934).
- The samplers' forward model (`rayleigh_phase`, which the seismic inversion's chains and its
  measures call) takes the shortcut back, about 1.2 times the old search's inversion time
  against the scan's 6: each Rayleigh root located from the roots at the period before by the
  modes below a velocity, the period scanned where that count cannot vouch for them, by
  increasing period. Below the half-space's Vs it errs only where a branch folds back among the
  roots wanted, which took a high Vp/Vs with a deep Vs drop: none was seen with Vp = 1.77 Vs, as
  the inversion takes it. At or above a slower half-space's Vs a higher mode may differ, as the
  scan's own may (M1 and M2, about one model in 12,000 at the inversion's ratio and drop). The
  limit is written where the inversion fixes Vp/Vs, and tests on the inversion's own ratio, drop
  and forward model pin it, with one of its speed. The synthetic truth and the seismic and petro
  forward models (`mode_curves`, `phase_dispersion`) keep the scan.

## Order

1. Part 1 and its tests, then the thin-layer check, every caller switched. sigpipe's, PAC's and
   PACo's suites pass with the local core.
2. The comparison's curves, on grounds drawn from every family and on the grounds of lines 121,
   178 and 205.
3. Part 2.
4. The library redrawn, then the sheets and the page.
5. The comparison's inversions, the new library's grounds added to its curves, and the
   comparison page.
6. The thin-layer method as a forward option (Part 4).
7. Part 5, after the comparison.
8. The core's release, which is the user's step.

## Left to the builder

- the search's steps and dip test, within Part 1's tests;
- the form of the variation's curves (for example, a sum of random sinusoids or a smoothed
  random walk) and the exact shares;
- how the switch to the old search is exposed;
- how the work is split into tasks.
