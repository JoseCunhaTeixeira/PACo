# The workflow's scores

The mode 0 bar (the spec's): mode 0 within 5 % of the truth in 95 % of the windows. Each step is
measured by `scripts/workflow_scores.py` on the library's sample (`paco.synthetic.library.smoke`: 12
lines covering every family, lateral change and mode) and its clean twins: each window's mode 0
against the truth under its receivers, over the source's band (the wavelet's; a passive line's noise
field's).

- within 5 %: the share of windows whose mode 0's median error is within 5 % (a window without mode
  0 a miss);
- error: the median of the windows' median errors;
- covered: the median share of the source's band a window's mode 0 spans;
- outside: the mean share of a pick's span outside the source's band, where the records hold no
  energy.

| Step | Lines: within 5 % | error | covered | outside | Twins: within 5 % | error | covered | outside |
|---|---|---|---|---|---|---|---|---|
| Skeleton (2026-12-05): step 1's windows, PAC's defaults elsewhere | 0.56 | 4.4 % | 0.50 | 0.22 | 0.71 | 2.3 % | 0.58 | 0.18 |

Within 5 % by mode, lines / twins:

| Step | Active | Passive-active | Passive |
|---|---|---|---|
| Skeleton | 0.56 / 0.68 | 0.56 / 0.77 | 0.44 / 0.72 |

These scores are of the records made before each mode was excited as a vertical force at the
surface excites it (sigpipe, 2026-12-07: higher modes and low frequencies much weaker on soft over
stiff grounds); they are made again on the new records with the synthetic data.
