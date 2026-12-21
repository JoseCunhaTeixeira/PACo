# The assistant

PAC's chat has one assistant. For a profile, it goes through the method's steps in the order of
PAC's Computing page. At each step it shows a set of dispersion images and the user keeps one row.
The assistant never chooses for the user.

## The steps

| Method | Steps |
|---|---|
| Active | 1 Window length, 2 Shots used, 3 Mute, 4 Image stacking, then the picks |
| Passive-active | 1 Window length, 2 Shots used, 3 Mute, 4 Correlation stacking, then the picks |
| Passive | 1 Window length, 2 Slicing, 3 Segment selection, 4 Whitening, 5 Normalization, 6 Correlation stacking, then the picks |

A setting keeps the preset's value until its step. Never asked, unless the user asks for it:
filtering is off, the images' band and phase velocities are the choices' (choices.yaml), the band
cut to the records' usable band, a window slides one receiver, the trigger is corrected, and the
records are cleaned by G1's rule. The assistant says
what the cleaning left out and why (records, traces, receivers); once it changes, only what
changed (what it now leaves out too, and what no longer).

## A set

A set has a row per value of the step's setting (`paco.assistant.steps`: the window lengths up to
half the profile, the shots used, the mutes, the stackings, ...). Each row shows its images at the
same places along the profile, 12 by default. A place where a row's window does not fit is empty. A
row no window of the profile fits is left out, and a step with a single row is kept without asking.
Where the rows' cleanings differ (the mutes'), each row says what keeping it changes in what the
set says the cleaning leaves out.

The user keeps a row, or types: go back to a step, other values, more or fewer places, a setting
for the whole profile (with the first request too), or a record the cleaning left out to keep. A
step whose setting the user gives is theirs: kept without asking, said as "yours" (`STEP_SETTINGS`
in `paco.assistant.steps`). Given for a step already kept, the profile goes back to it. Asking that
step again takes the setting back. A request refused or stopped leaves the session as it was; a
profile's run stopped keeps the windows that had finished, and the profile is computed anew next
time.

## The picks and the inversion

After the last step, the profile is computed with the rows kept, and Auto-pick picks every window.
PACo then checks each curve as the original workflow did: where a check asks, it picks the window
again (twice at most, never past a band the user gave), its neighbours' curve as a guide where it
stands off the profile; it marks what it finds and refuses a curve it cannot trust (the air wave,
too few points, none, a ridge standing out nowhere: its prominence under its limit; sharpness only
marks). A refused window starts left out, until the user takes it back. The picks
question shows every window with its check, those left out marked, and says in how many mode 0 is
picked, how many were refused and picked again; a run deleted on PAC's pages is computed again when
the picks are asked. The user picks by hand in PAC (a curve changed since the checks passes as
theirs), cuts a stretch of the profile's picks above a frequency (picked again below it, and checked
again; a window with nothing to pick there keeps its curve), or leaves a stretch out; a stretch
holding no window is refused. The picks say the fixes standing. Then mode 0 is inverted into Vs on
every window with a curve, but those left out: alone, with no question. The windows `invert` names are every one
left out, in place of those before; a window the profile has not, or nothing left to invert, is
refused. PACo checks each model as the original workflow did: where a check asks, it inverts the
window again (six times at most: its chains twice as long, twice; a Vs bound its posterior piles at
widened; two layers more, up to ten; never a setting the user gave); it marks what it finds, a model
off its neighbours along the profile among them, and refuses a model it cannot trust (no mode 0 at
some picks, the data informing no depth, a misfit). A refused model keeps its inversion but is left
out of the profile's Vs section; inverted again by hand on PAC's Seismic inversion page, it comes
back in, and passes as theirs (`standing_models`, as `standing_checks` for a curve). The session
then ends: what changes after is done by hand in PAC.

## The tools

`start` starts a profile with the settings given with it, or resumes its unfinished session and says
so (started afresh, the one it replaces ends; one whose file cannot be read is never resumed);
`keep` keeps a row; `ask_again` asks a step again; `give` gives settings or keeps records;
`fix_picks` fixes the picks. Each asks the user a question (`ASKING_TOOLS` in `paco.server`), which
ends the chat's turn: its line is the answer, and PAC shows a button that opens the question.
`invert` inverts the profile and ends its session. PACo runs one job at a time.

## Where it lives

A profile's session is in `data/processing/<profile>/assistant/<session id>/`: `session.json` (what
was kept and given), `records/` (the records cleaned for the sets, removed once the profile is
inverted: the run keeps its own), `windows/` (a set's windows, removed once drawn), `pictures/` (the
images) and `questions/<n>.json` (each question, as PAC reads it). Starting the same profile again
resumes its session. The final run is a normal run folder, with `assistant.json` (the profile's
settings and where each came from, each curve's check and its file's digest, the inversion's
choices, and what happened, in order, each with who decided it: PACo, or the user). PAC's
Visualization reads it: each curve's and model's marks a row of its Checks (a note yellow, a mark
orange, a refusal red), and the run card's History (where and who; a step opening its set as it was
asked).
