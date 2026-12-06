"""What the workflow is scored on, built on synthlines' lines with known answers: library (the
fixed, seeded set of 260 line files every step is scored on, and 12 of them light enough for
fast tests), scoring (the scores a step is judged by against a line's truth: the mute, mode 0, the
window length, the image's band and grid, and the inversion's Vs) and yardstick (the best a
line's images allow, searched per window, and code's choices scored against it).
"""
