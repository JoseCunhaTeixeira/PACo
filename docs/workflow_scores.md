# The workflow's scores

The mode 0 bar (the spec's): mode 0 within 5 % of the truth in 95 % of the windows. Each step is
measured by `scripts/workflow_scores.py` on the library's sample (`paco.synthetic.library.smoke`: 12
lines covering every family and lateral change) and its clean twins: each window's mode 0 against
the truth under its receivers, over the source's band (the wavelet's).

- within 5 %: the share of windows whose mode 0's median error is within 5 % (a window without mode
  0 a miss);
- error: the median of the windows' median errors;
- covered: the median share of the source's band a window's mode 0 spans;
- outside: the mean share of a pick's span outside the source's band, where the records hold no
  energy.

Each step adds a row here: within 5 %, error, covered and outside, on the lines and on their twins.
No step is scored yet on the library's lines (SPECFEM2D's active shots): the first row comes with
the synthetic data.
