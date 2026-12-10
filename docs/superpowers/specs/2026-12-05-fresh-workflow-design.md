# The fresh workflow — design

Status: under the approved spec (`2026-12-01-adaptive-workflow-design.md`), which keeps every
decision it made: the steps in PAC's order, the per-shot and per-xmid settings, the bars,
synthetic lines first and P2 last, no legacy. This design changes how they are built. Revised
2026-12-10 to the names the code uses; the synthetic lines as the adaptive design's revision says.

## Intent

The user, 2026-12-05: "develop the new workflow using the synthetic as test and then see if we
need an agent; if not, anything should go away (unless it is the chat), and the things that are
not used anymore should go away"; "you can even start fresh for PACo's workflow and agent".

So the workflow is built anew, small, on sigpipe's base, instead of step by step inside PACo's old
engine (the gates' framework, the line loop, the trials, the judge, the bounded agent and the free
agent, about 30_000 lines). The old engine is not maintained; it goes once the new workflow makes
a line's run end to end and the chat and PAC's pages call it.

## Approaches

1. **Step by step inside the old engine** (the spec's first choice): each step proven, then its
   old part removed. It keeps the old engine working throughout, which the user no longer wants.
2. **A new package, step by step, the old one removed at the end**: each step's rule built and
   scored alone; nothing runs end to end until the last step.
3. **A new package, end to end first (chosen)**: a skeleton makes a line's run end to end with
   step 1's windows and PAC's defaults elsewhere; each step then replaces its default by its
   tuned rule, scored on the library against its bar. The new workflow works from the start, its
   scores are measured from a baseline, and the old engine can go as soon as the chat and PAC's
   pages are moved to it.

## The package: `paco.workflow`

Functions of sigpipe's objects, its own data classes on sigpipe's `Model`:

- `windows`: step 1's choice, moved from `paco.qc` (`windows`, `reading`, `images`):
  the line's length, each xmid's shot range.
- `shots`: step 2, each shot's trigger and mute (`paco.qc.cone` moved).
- `passive`: step 4, each xmid's slicing and selection.
- `bands`: step 5, each xmid's band and the line's velocity grid.
- `picking`: step 6, mode 0 at each xmid and its checks (G3, G4).
- `inversion`: step 7, each xmid's inversion and its checks (S4, G5, G6), the petrophysics
  (range check, G7, G8).
- `run`: a line end to end into a sigpipe run folder (each record its own preset, each window
  its own settings), its choices and their reasons in the run.

Each gate's checks become its step's measures, recorded in the run; a check that can change no
setting is a note. The gates' names stay, for PAC's cards.

sigpipe holds what a hand run and the workflow share: the seismic inversion's run moves from PAC's
runners into sigpipe's line (`sigpipe.applications.line`) beside the processing and the
petrophysics.

## Scoring

`paco.synthetic` stays (the families, the library, a line's truth, the scores, the yardstick), on
sigpipe's `Model`. Each step reports its scores on the library and its clean twins, against its
bar, in `scripts/`.

## Removed

Once `run` makes a line's run end to end and the chat's tools and PAC's pages use it: `paco.qc`
but what moved, `paco.autonomous`, the judge and the bounded agent, the free agent's scenarios,
and PAC's readers of the old QC log. The chat stays. The autonomous agent is decided at step 8
from the scores: where code meets every bar, there is none.

## Order

1. The skeleton, end to end (with the inversion's run in sigpipe).
2. Step 2: trigger and mute per shot.
3. Steps 4 and 5: the passive slicing and selection, the band and the grid.
4. Step 6: mode 0 and its checks.
5. Step 7: the inversion and petrophysics, the higher modes kept or removed.
6. The switch: the chat and PAC's pages on the new workflow, the old engine removed (step 9).
7. Step 8: the agent's decision. Step 10: fresh P2 runs, compared.

One plan a phase, executed as step 1's was, its rulings in its ledger.
