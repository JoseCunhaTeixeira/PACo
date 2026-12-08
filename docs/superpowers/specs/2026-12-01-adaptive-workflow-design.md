# The adaptive workflow and agent: PAC's settings, tuned along the line

Status: draft for approval. Branch `agent/workflow` in sigpipe, PACo and PAC; nothing pushed.

## Intent

PACo's workflow and agent set the same parameters, in the same order, as a person does in PAC's
hand pages, but adapt each one along the line instead of holding one value for the whole run.
A parameter an algorithm can tune almost perfectly and generally is tuned by code. One it cannot
is left to the model, in the autonomous mode, when the model can do it. Some parameters are fixed
or left out. Only M0 is picked. Everything the new workflow no longer needs is removed from
sigpipe, PACo and PAC, and the pages that explain a run say what the new workflow did and why.

Why: a person sets one value per run because it is easier by hand, but the ground, the noise and
the surface waves change along a line. Code and a model can follow those changes, shot by shot
and position by position. The mute matters most: each shot's records must keep the surface waves
and nothing else.

## Goals

- Every parameter of PAC's hand pages reviewed one by one, in their order, each given one of
  four outcomes: tuned by code, done by the model, fixed, or left out. Each outcome has its
  reason.
- Settings adapted along the line: each shot gets its own trigger and mute, each position its own
  shot distances and band; one window length for the whole line. (Changed 2026-12-03: one window length for the whole line, the same at every xmid, as in PAC; `2026-12-03-step1-windows-design.md`.)
- Code's accuracy measured against known answers on synthetic lines before any real line is
  used. The model takes a parameter only where code falls short of the bar.
- Every gate reviewed: each one kept, changed, merged or removed, and every gate left in code
  used and useful.
- No legacy left in the three repos, the interface's explanations included.

## Non-goals

- PAC's hand pages: the Active, Passive, Passive-active, Dispersion picking, Seismic inversion
  and Petrophysical inversion forms stay as they are, one setting for the whole line.
- Pushing or relocking the repos: that's yours, when you choose.

## Anti-goals (failure even if it works)

- Thresholds or rules tuned on active_p2 or passive_p2. Those lines are the final test only.
- A mute that passes tests because the test data hold nothing to mute.
- Hand work changed: a person's curves, models and runs stay verified and untouched.
- Code kept "just in case": a module, setting, prompt or page with no use in the new workflow.

## Constraints

- PAC's hand processing pages are not changed. Only the workflow, the agent, the gates and the
  pages that explain runs and agent work (Visualization, the chat) change.
- The order of decisions follows PAC's pages: windows, then preprocessing (trigger, mute,
  filter), then interferometry (passive and passive-active lines), then the dispersion image,
  then picking, then the inversion.
- Synthetic lines first: every algorithm is developed and scored on synthetic lines with known
  answers. active_p2 and passive_p2 are run only once a step is done, as its final check.
- Code where an algorithm can tune a parameter almost perfectly and generally; the model only
  where it cannot, and only if it can.
- Generic: no rule or threshold set by looking at a test line.
- sigpipe holds signal processing and inversion only: it never imports PAC or PACo and holds
  nothing about the workflow or the agent; what only the workflow or the agent uses is PACo's
  (your rule, 2026-12-03).
- Commits stay local on `agent/workflow`, with no co-author line.

## Approaches

1. **Replace step by step, in PAC's order (chosen).** The synthetic generator first, then one
   parameter step at a time: its algorithm scored on the synthetic lines, its PACo
   step and gates, the agent's part where code cannot do it, the explaining pages, a final check
   on p2. The code it replaces is deleted in the same step. One pipeline at all times.
2. **Build beside the old, then switch.** The old keeps working while the new is built, but two
   pipelines must be maintained, and gates and interface change all at once at the end.
3. **Rewrite PACo's workflow from scratch.** Cleanest code, but it discards behaviour that took
   long to get right and would have to be proven again: hand work never overridden, attempts
   logged and replayed, budgets, the chat's tools.

You chose 1: each parameter is proven on synthetic lines before the next one builds on it, and
the code it replaces goes at once.

## Decisions you made

- Settings are free along the line (B): each shot its own mute, each position its own shot
  distances and band. (Changed 2026-12-03: one window length for the whole line, the same at every xmid, as in PAC; `2026-12-03-step1-windows-design.md`.)
- One window length per line on every kind of line, chosen by code from the clearest images along
  it. The composite (each frequency its own window) is removed. (Changed 2026-12-03: one window length for the whole line, the same at every xmid, as in PAC; `2026-12-03-step1-windows-design.md`.)
- PAC's hand pages are unchanged. The per-shot and per-position values are shown on the run's
  card in Visualization, not edited in the hand forms.
- Filtering is left out. Stacking is fixed at the earlier workflow's methods: linear image
  stacking for active shots, phase-weighted for correlations.
- M0 is what every step is judged on. The higher modes stay as today (labelled with M0, inverted,
  checked by G5) until they are measured: kept only if their points pass step 6's
  identification bar and, at step 7, synthetic lines inverted with them give clearly better Vs models
  against truth than M0 alone, no line clearly worse; else removed (your call, 2026-12-04: M0
  only unless they prove better; your fear, the modes misidentified).
- Code tunes a parameter when an algorithm can do it almost perfectly and generally; the model
  does it otherwise.
- The accuracy bars below, as starting values a step may only tighten.
- One phase-velocity grid for the whole line.
- Settings typed in the chat apply to the whole line and are never adapted.
- Auto-pick on the Dispersion picking hand page picks the modes the workflow picks.
- The synthetic physics: modal summation plus arrival times, not full-waveform modelling.
- The adapted settings stored in run.json; old composite and free-agent runs shown as plain runs;
  the chat's evaluation suite kept and rewritten.
- Synthetic lines from complicated, diverse models first, with nothing tuned on p2.

## The synthetic lines (step 0)

A generator in PACo (`paco.synthetic`, moved from sigpipe on 2026-12-03 by the rule above), with
the library, the scores and the yardstick. It replaces
the free agent's atlas, which held single shots on one ground.

**Grounds.** Layered 1D models drawn from families, each with randomized parameters:

- soft over stiff, in steps or a gradient;
- velocity inversions;
- a stiff crust over soft soil;
- thin layers;
- shallow and deep bedrock.

All dry: a water table is a soil model's, through the rock physics, never an elastic ground's
(the user, 2026-12-08: "You either model elastic models dry, or you model soil models with water table that are converted to elastic models through santiludo code").

Lines change along their length: gradually (a slope in layer depth or Vs), abruptly (a fault, a
buried channel), or not at all. Each source-receiver path takes the ground between them (path
average, local 1D).

**Shots.** Each shot holds, from the ground itself:

- **Rayleigh modes:** M0 and higher modes from sigpipe's surf96 forward model, summed with the
  Hankel form, so the near field is in it, and excited with variable strength by frequency.
- **Body waves:** the direct P wave, refracted P and S head waves from each interface (critical
  distances and intercepts from the layers), and reflections.
- **The air wave:** about 343 m/s, high-pass.
- **A source wavelet** of variable band.

**Noise and defects:**

- white and band-limited noise;
- bursts and spikes;
- another source (traffic moving along or across the line);
- dead, clipped, reversed and ringing traces;
- trigger errors, constant or varying from shot to shot.

**Passive and passive-active lines.** Ambient noise as many sources with uneven directions and
spectra through the same ground, as long records. Passive-active lines come from the shots.

**Geometry:** spacing, receiver count, shot positions (ends, inside the line, several), record
length, sampling and line length, all varied.

**Truth recorded for every line:**

- the M0 phase velocity under each window, for any length (from the ground under it);
- each trace's surface-wave arrival window;
- each body wave's and the air wave's arrival times;
- the true Vs model under each position.

**Physics** (your call): modal summation and analytic body-wave arrivals, not full-waveform
modelling. That is enough to approximate the diversity you asked for, and it is fast enough for a
library of hundreds of lines.

**The scoring harness.** The same scores serve every step:

- the mute: the share of true surface-wave energy kept, and of body-wave and air-wave energy
  removed;
- the window length: M0 error against truth on the chosen image, against the best length at
  that position;
- the band and the grid: whether the image holds the true M0;
- M0: its error against truth, and the share of windows within 5 %;
- the modes' identification, point by point: each point of each curve the workflow or the
  agent names, M0 included, on the wrong mode when it lies within 5 % of another true mode and
  not within 5 % of its own (where two modes nearly meet, a point near both is right);
- the inversion: Vs error against truth, down to the depth informed.

The library is a few hundred lines in a fixed, seeded set. Its scores are tracked in tests, so a
change that makes a score worse fails.

## Parameter by parameter, in PAC's order

For each parameter: what the workflow does today, the decision, the granularity, how, and how
it's scored. "Bar" means the score code must reach on the synthetic library to keep the job.
None come from p2.

**The bars** (your call, starting values; a step can only tighten them):
- the mute keeps at least 95 % of the true surface-wave energy and removes at least 90 % of the
  body-wave and air-wave energy outside the surface waves' velocities, on 95 % of shots;
- the window length gives an M0 error at most 1.2 times the best single length's, or within 2
  points of it, on 90 % of lines (the 2 points the user's, 2026-12-03, step 1's design); (Changed 2026-12-03: one window length for the whole line, the same at every xmid, as in PAC; `2026-12-03-step1-windows-design.md`.)
- M0 is within 5 % of truth in 95 % of the windows that hold it;
- no point of M0 on another mode in 95 % of the windows (the median error above lets a partial
  jump pass, often at the low end, which sets the deepest Vs); the same for each higher mode in
  95 % of the windows where it is named.

**Where the adapted settings live** (your call): in the run itself (run.json). Each record keeps
its own trigger and mute; each window keeps its length, shot distances, band, and a passive
window's slicing and selection. A run made in PAC's hand pages keeps only the line's settings,
as now.

**Ladder lengths** (my call): the same ladder as today (5, 7, 9, 11, 13, 15, 17, 21, 25, 33, 41,
47 receivers) up to half the line, thinned by the builder if the cost of imaging every length
at every position is too high.

### Windows card

1. **Length** (receivers). Today: the composite on active lines, the ladder's single length on
   passive ones, and the agent's stretches.
   - Decision: tuned by code, one per line. (Changed 2026-12-03: one window length for the whole line, the same at every xmid, as in PAC; `2026-12-03-step1-windows-design.md`.)
   - How: at each position, image the window at each ladder length up to half the line's
     receivers. Keep the clearest image, judged on the image itself as you define clear: the
     slowest ridge continuous at every frequency and rising into its lobe at the low ones. A
     smooth or wide ridge is fine: no reward for sharpness, depth or any setting. No ranking by
     an M0 picked from each candidate. The lengths are kept coherent along the line: no
     single-position spike unless the images demand it.
   - Scored on M0 against truth, relative to the best length at each position. If code misses
     the bar, the model chooses among code's top candidates by eye, in the autonomous mode.
2. **Step.** Fixed at 1 receiver, so every position is computed. Reason: a position is what the
   rest adapts to.
3. **Nearest shot** (distance_min). Today: half the trial curves' longest wavelength.
   - Decision: tuned by code, per position.
   - How: keep shots far enough that the near field doesn't bias the longest wavelengths the
     position's image resolves.
   - Scored on M0 error at long wavelengths, on synthetic shots with the near field in them.
4. **Farthest shot** (distance_max). Today: the line's reach from G1.
   - Decision: tuned by code, per position.
   - How: keep shots whose surface waves reach the window above the noise (G1's signal-to-noise
     ratio by offset).
   - Scored on M0 error and image clarity with and without far shots.

### Preprocessing card

5. **Trigger delay.** Today: from the first breaks when the files' value is off.
   - Decision: tuned by code, per shot, from its first breaks (as today, but each shot its own).
   - Scored on the synthetic trigger errors.
6. **Mute** (vmin, vmax, signal width, taper; the time window from/to not used). Today: five
   candidate mutes judged by G3 pass counts.
   - Decision: tuned by code, per shot. This is the most important step.
   - How: measure each shot's surface-wave cone from its own gather (after its trigger), from
     the envelope in the band the surface waves fill. That gives the earliest and latest
     surface-wave arrival with offset, then vmax and vmin with a margin, the signal width at the
     shot, and a taper. Body waves arrive earlier and faster and are cut. The air wave, when it
     falls inside the surface waves' velocities, can't be cut by velocity: G3's air-wave check
     stays for that.
   - Scored on the share of true surface-wave energy kept and of body-wave and air-wave energy
     removed, on every synthetic shot. If code misses the bar, the model checks each shot's
     gather with the mute drawn on it and moves the bounds, in the autonomous mode.
7. **Filtering.** Left out: it stays off, nothing tunes it (your call).

### Interferometry card (passive and passive-active lines)

8. **Slicing** (segment length and step, passive). Today: sized to the line's window.
   - Decision: tuned by code, per position.
   - How: the segment is long enough for the slowest wave to cross the position's window a set
     number of times.
   - Scored on M0 against truth on synthetic passive lines.
9. **Segment selection** (FK threshold, velocity band, passive). Today: a trial on sample
   windows.
   - Decision: tuned by code, per position.
   - How: the selection whose kept segments' correlations converge best (the two halves' virtual
     shots agree), with enough segments kept.
   - Scored on M0 against truth with directional noise.
10. **Spectral whitening** (passive). Fixed at one-bit, the earlier workflow's default (your
    call, 2026-12-04).
11. **Temporal normalization** (passive). Fixed at one-bit, the earlier workflow's default (your
    call, 2026-12-04).
12. **Correlation stacking** (passive, passive-active). Fixed at phase-weighted, the earlier
    workflow's method (your call).

### Dispersion image card

13. **Frequencies** (from, to). Today: capped by the records' median usable band.
    - Decision: tuned by code, per position.
    - How: the usable band of the window's own records (signal over noise, from G1), below
      Nyquist.
    - Scored on whether the image holds the true M0's band.
14. **Phase velocities** (from, to, steps). Today: PAC's defaults, widened when G2 asks.
    - Decision: tuned by code, one grid for the line (your call: images along the line stay
      comparable, and the grid is a sampling choice, not the ground's).
    - How: covers every position's slowest ridge with margin (G2's edge measures), and the step
      is fine enough for the sharpest ridge.
    - Scored on no truncated ridge and enough resolution, on the synthetic library.
15. **Image stacking** (active). Fixed at linear, the earlier workflow's method (your call).

### Picking (Dispersion picking)

16. **M0.** Today: the line's modes M0, M1 and M2 labelled together, then the judge and the agent.
    - Decision: code, per position. The line labeller keeps M0: the slowest ridge from its lobe
      up, continuous along the line, from λmin (two receiver spacings) up. The other ridges tell
      which ridge is M0; their curves (M1, M2) stay as today until step 7 decides.
    - The model's part, in the autonomous mode, only where the scores show code falls short.
      Likely candidates: M0's low end where its ridge stops showing, and a big bump of mixed
      modes. Every model change is refereed: kept only when G3 is no worse.
    - The tracker's own settings (threshold, corridor, wavelengths and the rest): step 6 decides
      which follow the position (your call, 2026-12-04).
    - Scored on M0 against truth: the median error and the share of windows within 5 %.

### Inversion (Seismic inversion)

17. **Curves.** M0, with the higher modes until step 7's measurement decides.
18. **Layers, bounds, deepest interface, half-space, Vs drop.** Code, per position, from the
    curve (today's checks before the inversion), reviewed against truth on synthetic lines. The
    layering is the free one, the data choosing the layers at each position, as today; the
    agent (step 8) may run a position with the fixed layering where it judges it needed, without
    waiting for the scores, kept only when G5 finds it no worse (your call, 2026-12-04).
19. **Sampling** (iterations, burn-in, chains). Code, per position (G5's convergence retries,
    as today).
20. **Petrophysics.** Silex model choice by code (the range check, the most curves covered), as
    today.

## Gates, one by one

Each gate's thresholds are checked against the synthetic library. Its actions change from asking
for a line-wide change to asking for a per-shot or per-position change.

- **G1 signal** (per record). Kept: dead, clipped and NaN traces, decay outliers, the trigger,
  the usable band, the signal-to-noise ratio by offset (now the farthest shot per position). New
  in G1: each shot's mute checked against its gather, measuring how much surface-wave energy it
  keeps and how much early energy survives. G1's standing "no filter, no mute asks" rule is
  replaced: its mute check asks for a change of that shot's mute.
- **G2 image** (per window). Kept: coherent energy, ridges at the grid's edges, band edges, band
  against usable. Its "competing ridges" check is now only a note (M0 is judged). Its actions ask the
  window's own length, band or the line's grid. The line loop's line-wide changes go.
- **G3 curve** (per window). Kept on M0: sharpness, prominence, on_data, wavelength range,
  points, mode jump, the air wave, normal dispersion. Checks about other modes stay until step 7 decides on the higher modes.
- **G4 profile** (whole line). Kept, and more important now that settings vary along the line:
  M0 against its neighbours. An outlier is picked again guided by its neighbours, as today.
- **G5 model** (per window), **G6 models** (whole line). Kept; reviewed against synthetic truth.
- **G7 petrophysics** (per window), **G8 petrophysical line**. Kept; reviewed.
- **S2 rules and S4 checks.** S2's line-level ladder and trials are replaced by the per-position
  and per-shot rules above. The S4 checks are kept.
- **Removed:** the line loop, the mute trial, the ladder's line-wide choice, the passive segments
  trial, the composite's halves test, and the bounded agent's stretch referee as it is today.

## The agent (autonomous mode)

- **Same order.** It follows the workflow's order. At each step it does only what the scores
  give to the model; everything else is code's.
- **How the model is asked.** In structured forms with images:
  - the shot's gather with the mute drawn, for the mute;
  - code's top candidate images at a position, for the length;
  - the window's image beside its neighbours with M0 drawn, for M0.
- **Prompts.** One short prompt per task, with the same rules as today: M0 the slowest ridge
  from its lobe up, read from the neighbours, small bumps are the ground, big bumps are mixed
  modes, no ridge means no mode.
- **Referee.** A model change is kept only when its gates are no worse than code's result.
- **Budget, records and replay** as today: calls and dollars a line, every answer and decision in
  the run, answers replayed for the same inputs.
- What the scores give the model is decided step by step, from the scores. Today's judge and
  bounded agent are rebuilt into these steps; the window-stretch machinery goes.

## The chat

Both modes keep the chat, whose model takes the user's requests. Settings the user types apply to
the whole line and stay as given; the rest adapts along the line (your call).

## What is removed

**sigpipe:**
- the composite package;
- if step 7 finds they do not help, the higher-mode outputs (M1 and M2 curves, their labels and
  records), keeping what the labeller needs to find M0;
- whatever only those used.

**PACo:**
- the composite step, the ladder's line-wide trials, the mute trial, the line loop, the passive
  segments trial;
- the free agent (`paco.autonomous` and its tests), and `paco/adaptive` (an empty folder);
- today's judge and stretch agent, rebuilt as above, with their prompts;
- review_picks remnants and the explanations of all of the above;
- the docs and the chat's evaluation scenarios, rewritten for the new workflow (your call: the
  evaluation suite is kept, rewritten, since it measures the chat).

**PAC:**
- Visualization's explanations of the composite, the ladder, the mute trial, the free agent's
  studies, and, if step 7 removes them, higher modes on the workflow's runs;
- the free agent's leftovers in the chat;
- the hand pages are not touched.
- Auto-pick on Dispersion picking picks what the workflow picks: M0 alone if step 7 removes the
  higher modes, sigpipe's higher-mode labelling then going. A person can still lasso and name any
  mode by hand.
- Old runs made by the composite or the free agent: no compatibility code is kept, so they show
  as plain runs, with less explanation than before (your call: no legacy).

## PAC: what changes

- **Visualization's run card** says, for each parameter, what the workflow chose along the line
  and why:
  - per shot: trigger, mute, drawn on the gather;
  - per position: length, shot distances, band;
  - fixed: the stacking, the grid;
  - the agent's decisions.
- **The gates' cards** follow the reviewed gates.
- **The chat** describes the two modes as they are.

## Order of work

Each step is done when its scores meet their bars on the synthetic library, its tests pass, p2
has been run as the final check, and the code it replaces is gone.

0. The synthetic generator and scoring harness (now PACo's).
1. Windows: length, step, shot distances, per position. The composite and the ladder's
   line-wide choice are removed, and G2 is reviewed.
2. Trigger and mute, per shot. The mute trial is removed and G1 reviewed.
3. Filtering left out.
4. Interferometry: slicing and selection per position, the rest fixed. The segments trial is
   removed.
5. Dispersion image: the band per position, the grid per line, stacking fixed. The line loop is
   removed.
6. M0: the labeller, G3 and G4, the model's part if the scores ask for it; the higher modes as
   they are.
7. Inversion and petrophysics: reviewed against truth, with G5 to G8; synthetic lines inverted
   with and without the higher modes, which are kept or removed by the result.
8. The agent: the autonomous mode's steps, referee, budget and records. The free agent and the
   old judge and stretch agent are removed. The model's part where code misses a bar is measured
   here, on the final images: first step 1's window length (code 82 % of the library's lines
   within the bar, against 90 %; moved here by the user, 2026-12-04).
9. PAC: Visualization and chat explanations, the gates' cards, the removals; the docs.
10. Final: fresh p2 runs, compared with the original and current ones on the comparison page.

## Success

- On the synthetic library: every tuned parameter meets its bar, set and recorded at its step.
  The mute keeps nearly all surface-wave energy and removes nearly all body-wave and air-wave
  energy. The window length is close to the best single length for each line. M0 is within
  5 % of truth in nearly every window that holds it.
- On p2, run once at the end: M0 continuous along the line, with fewer flips where resolved than
  today's workflow, and no gate passing fewer windows. Nothing tuned to it.

## Left to the builder

- Each algorithm's internals and its bar, from the synthetic library's scores.
- The generator's ranges, within the families above.
- The layout of the Visualization explanations.
