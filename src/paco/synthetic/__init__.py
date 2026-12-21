"""What the workflow is scored on: synthetic profiles with known answers, drawn and judged by PACo,
modeled by sigpipe. library (the fixed, seeded set of 180 active profiles every step is scored on,
and 12 of them to look at first), families (the ground families the library draws from), profiles (a
profile modeled, and read back), truth (a profile's true curves), scoring (the scores a step is
judged by against a profile's truth: mode 0, the window length, the image's band and grid, and the
inversion's Vs) and yardstick (the best a profile's images allow, searched per window, and code's
choices scored against it).
"""
