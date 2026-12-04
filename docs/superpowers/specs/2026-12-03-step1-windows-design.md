# Step 1: the windows — design

Step 1 of the adaptive workflow (`2026-12-01-adaptive-workflow-design.md`, Order of work 1), as
settled with the user on 2026-12-03. Where this document and the main spec differ, this one holds,
and the main spec's lines it changes say so.

## Intent

The workflow chooses the windows as a person does in PAC, but from the images. The window
length is one for the whole line, the same at every xmid, its windows sliding by one receiver,
and the lengths are compared at the positions every length holds (your call, 2026-12-04). The
nearest and farthest shots are chosen at each xmid, on an active line and on a passive-active
one alike, whose shots are imaged through their correlations as PAC images them (your call,
2026-12-04). A clear image means what the user means by it: the slowest ridge,
continuous at every frequency and rising into its lobe at the low ones. A smooth or wide ridge is
fine. Nothing is rewarded for sharpness, depth or settings, and nothing is ranked by an M0
picked from each candidate.

Why: the line's images should be the clearest the data allow, and the workflow, and later the
agent, should be judged against the best image the data allow, which nobody knows yet. So
before anything is scored, the synthetic library is made demanding enough along a line, and
step 1 builds that yardstick.

## The user's decisions

- **One window length per line**, the same at every xmid, as in PAC (2026-12-03: "a window length
  equal along the line for each xmid, like for PAC, but the rest can vary"). This replaces the
  main spec's "one window length per position". The composite is removed, since it changes the
  window with frequency.
- **Every other setting may vary per xmid or per shot:** the shot distances here, then the mute
  and the band in their own steps.
- **The library's variation is widened first** ("1 yes"): the deep layers change along a line
  from gently to beyond P2's change. The range is not tuned to P2. The library, its pins and its
  sheets are then redrawn.
- **The yardstick** ("2 yes"): at each window of the synthetic lines, the best image the data
  allow, with a clean twin of each line as a diagnostic.
- **Code first, then the model only if it brings real value.** Code tunes a setting only if it
  is precise enough: it meets the bar on the library. Only where code misses does the model
  choose, among code's top candidates and by eye, in the autonomous mode. It is kept only if it
  scores clearly better than code, measured the same way. The model's measurement runs on a
  sample of lines, and its token cost is told to the user before it runs.
- **Done inline, no subagents** (their token cost). Reviews are done by the builder, who says
  they are weaker than a fresh reviewer's and offers one with its cost.

## Goals

1. **The widened library.**
   - Each line draws how strongly its deeper layers change along it, log-uniformly from today's
     bounds (thickness within ×/÷1.5, velocities within ×/÷1.25) up to thickness within ×/÷3 and
     velocities within ×/÷1.6. The deeper layers are the half of a ground's layers above the
     half-space nearest to it, at least one. The shallow layers and the half-space keep today's
     bounds.
   - A gradual trend on the varying lines (the user's choice, 2026-12-03, after the first
     measure showed the widening alone left plain varying lines changing about 1.13 times): the
     deeper layers' thickness changing log-linearly from one end of the line to the other, by a
     total factor drawn log-uniformly from 1 to 4, deepening or shallowing, as a dipping bedrock.
     Thickness alone, so no layer's Vs changes order with its neighbour's.
   - The target: M0 at 15 Hz changing along a line by anything from about 1.1× to 3× or more,
     measured as the largest over the smallest true M0 at 15 Hz under windows along the line
     (the sheets' window length).
     The range is set first, then the outcome measured and reported with P2's change beside it,
     not iterated toward P2.
   - The library, its pinned values (the fingerprint, the smoke set, the cost model) and the
     sheets are redrawn.
2. **The image reader** (PACo), without the truth. It follows an image's slowest ridge up
   from its low-frequency lobe and measures its continuity, the share of the band it covers,
   its rise into the lobe, and big jumps (mixed modes or noise). Small smooth bumps (velocity
   inversions) are not penalised. Its rules are generic: set once, checked on the library, never
   fitted to a line or to the truth.
3. **The yardstick** (PACo's scoring harness), with the truth.
   - An image is scored by an independent reading. At each frequency of the true M0, it takes
     the slowest ridge above the image's noise floor (G2's coherent-energy measure), with no
     tracking along the curve. The score is the share of the true M0's frequencies where that
     ridge lies within 5 % of the truth; a frequency without one counts against it. An xmid's
     error is 1 minus that share.
   - It shares no logic with the reader, so the reader's blind spots don't flatter the
     workflow.
   - For each line and its clean twin:
     - every ladder length (5, 7, 9, 11, 13, 15, 17, 21, 25, 33, 41, 47 receivers, up to half
       the line's receivers) at every xmid;
     - the lengths compared at one shot range: every shot off the window, out to the line's
       reach (G1's);
     - the best single length: the one with the least mean error over the xmids;
     - at that length, every combination of nearest shot, farthest shot and stacking at each
       xmid, and the best one kept. Both stackings, linear and phase-weighted, are tried, to show
       whether the fixed one loses anything.
   - The band is not searched: the reading is per frequency, so a narrower band can only lose
     frequencies of the true M0. Step 5 chooses the band.
   - The results are kept per line in one file: each length's error at each xmid, the best
     length, and each xmid's best settings and error.
   - The clean twin has the same ground and shots, without noise, traffic, bad traces or trigger
     errors. Damping stays, since it is physics.
4. **The workflow's choice** (PACo).
   - **The line's length** is the one the reader finds clean at the most xmids. Its tie-breaker
     is consistency: the length whose ridges change least between neighbouring xmids.
   - **The nearest shot at each xmid** is far enough that the near field does not bend the
     longest wavelengths its image resolves.
   - **The farthest shot at each xmid** is as far as the surface waves still reach the window
     above the noise (G1's signal-to-noise ratio by offset).
   - **The step** is fixed at 1 receiver.
   - **Passive lines:** only the length applies; they have no shots, their virtual shots are
     step 4's. Passive-active lines take their shot distances like active ones (your call,
     2026-12-04).
5. **The bars.**
   - The length: the chosen length's error at most 1.2 times the best single length's, or within
     2 points of it, on 90 % of lines.
   - The shot distances: the chosen range's error at most 1.2 times the best range's at that
     length, or within 2 points of it, at 90 % of xmids. These are starting values; the builder
     may only tighten them. The 2 points are the user's (2026-12-03): with an error that is a
     share of frequencies, a near-perfect length (2 % against 3 %) would fail a ratio alone.
   - Each is reported on the library and on its clean twins.
6. **The model, only if code misses a bar.** The model chooses among code's three best lengths,
   shown the line's images at those lengths, neighbouring xmids together. It is measured on a
   sample of lines against the yardstick, with its cost told first, and kept only if it scores
   clearly better than code.
   Moved to step 8 (the user, 2026-12-04): code misses (82 % of lines), and the model is
   measured there, on the final images and inside the agent.
7. **G2 reviewed.**
   - Kept: coherent energy, ridges at the grid's edges, band edges, and band against usable.
   - Competing ridges become a note only (M0 only).
   - What G2 asks becomes the xmid's (shots, band) or the line's velocity grid. Its asks for
     another length become notes, since the line's length is chosen from the images. The line
     loop's line-wide length trials go.
8. **Removed in the same step:**
   - the composite: PACo's `qc/composite.py`, sigpipe's `masw.composite` and their callers;
   - the ladder's line-wide trial choice, which today keeps the length whose trial windows G3
     passes most (`qc/coherence.py`);
   - the composite's readers in PAC's run pages (`masw/io/quality/files.py`, `done.py`): old
     composite runs show as plain runs, as the main spec says.
   The agent's stretches go at step 8.
9. **The final check.** active_p2 and passive_p2 are run once at the end, with the chosen length
   and shot ranges shown. Nothing is tuned to them.

## Non-goals

- The mute, filtering, interferometry, the band, picking and the inversion: their own steps. The
  band enters here only as one of the yardstick's searched settings.
- PAC's hand pages, which are unchanged.
- Higher modes.
- The installs and dependencies across the repos: a separate task at the end (TASKS.md).

## Anti-goals

- Rules or thresholds set by looking at P2, or at the truth of a line. The truth scores images;
  it never tunes the reader.
- A yardstick that agrees with the workflow because both read images the same way.
- A length chosen by a picked M0.
- Code kept "just in case": the composite and the trial ladder go.

## Constraints

- Synthetic lines first; P2 only as the final check.
- sigpipe holds signal processing and inversion only; the reader, the window images, the
  synthetic lines and the scoring are PACo's, with the workflow and the gates (your rule,
  2026-12-03).
- Commits stay local on `agent/workflow`, with no co-author line. The core is built locally.
- The cost is measured before the full yardstick runs. Where every combination at every xmid of
  the 260 lines and their twins would not fit in about 12 hours on 12 cores, the xmids are
  sampled evenly (every second, then every fourth). The sampling is said in the results.

## Approaches

- **A) An image reader** (chosen, with B as its tie-breaker). Cheap and generic, with
  no picker involved. It can be fooled by a bright block or a flat streak; the bar shows whether
  it is.
- **B) Consistency along the line.** Robust to noise, but it favours long windows that smear
  real lateral changes such as a fault. Used as a tie-breaker only.
- **C) The model's eye for every line.** The nearest to the user's judgment, but costly in tokens
  and time on every line. The spec keeps the model for where code falls short, so it is used as
  goal 6 says.
- **Rejected: today's trial ladder**, which keeps the length whose trial picks G3 passes most. It
  ranks by a picked M0, which the user ruled out.

## Left to the builder

- The reader's internals: its noise floor, continuity tolerance, lobe detection and what counts
  as a big jump.
- The tie-breaker's exact form.
- The yardstick's grids for the nearest shot, the farthest shot and the band, and the noise
  floor its independent reading uses.
- The variation's exact shape within the range in goal 1.
- The sample for the model's measurement, if it is needed.
- How the work is split into tasks.

## Calls made in the builder's read

- The deeper layers: the nearer half to the half-space, at least one.
- M0's change along a line measured as the sheets measure it.
- The lengths compared at one shot range, then the shot ranges searched at the best length: a
  combination that only works together can be missed, which the clean twins help show.
- The band not searched in this step, and the two stackings tried as a diagnostic.
- G2's asks for another length kept as notes.
- A window whose range would leave it no shot the signal checks keep takes its own shots
  instead.
- PAC's readers of the composite updated with its removal.
