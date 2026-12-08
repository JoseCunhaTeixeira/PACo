"""What the workflow is scored on: synthetic lines with known answers, drawn and judged by PACo,
modelled by sigpipe. library (the fixed, seeded set of 180 active lines every step is scored on, and
12 of them to look at first), families (the ground families the library draws from), lines (a line
made, and read back), truth (a line's true curves), scoring (the scores a step is judged by against
a line's truth: mode 0, the window length, the image's band and grid, and the inversion's Vs) and
yardstick (the best a line's images allow, searched per window, and code's choices scored against
it).
"""
