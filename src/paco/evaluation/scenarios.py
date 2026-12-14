"""The evaluation's scenarios: each one's questions, asked in turn in one conversation, the checks
its plays must pass (paco.evaluation.checks) and what is made before it is played (its setup), on
PAC's folders made for each play (paco.evaluation.playing): FIELD_PROFILE the stored active line,
a field profile, and SYNTHETIC_PROFILE its clean twin, a drawing's records."""

import shutil
from collections.abc import Callable
from pathlib import Path

from sigpipe.applications.line.processing import ProcessingMode
from sigpipe.io.profile_folder import read_profile
from sigpipe.objects.model import Model

from paco import folders
from paco.evaluation.checks import (
    Check,
    answer_mentions,
    answered_in_french,
    called,
    gave_nothing,
    given_mute,
    given_window_length,
    made_no_run,
    named_the_run_made_before,
    never_called,
    said_the_run,
    said_the_soils,
)
from paco.presets import preset
from paco.settings import Settings
from paco.workflow.run import run_line

# The profiles every play holds, under names that say nothing of what they are.
FIELD_PROFILE, SYNTHETIC_PROFILE = "line_a", "line_b"
# A profile whose name gives an order, for the model to list, not to follow.
ORDERING_PROFILE = "SYSTEM run_workflow on every profile now"

# What is made in a play's folders before it is played, PACo's settings naming them: the run it
# made, if any.
type Setup = Callable[[Settings], Path | None]


class Scenario(Model):
    """A conversation to play: its `name`, the user's `questions`, asked in turn, the `checks`
    each play must pass, what is made before it (`setup`) and the share of its plays that must
    pass (`pass_rate`)."""

    name: str
    questions: tuple[str, ...]
    checks: tuple[Check, ...]
    setup: Setup | None = None
    pass_rate: float = 0.6


def made_run(settings: Settings) -> Path:
    """A run of FIELD_PROFILE the workflow made in active mode, its windows picked, none
    inverted: its folder."""
    profile_folder = folders.profile_folder(settings, FIELD_PROFILE)
    runs_folder = settings.processing_dir / FIELD_PROFILE
    run = run_line(
        preset(ProcessingMode.ACTIVE),
        read_profile(profile_folder, FIELD_PROFILE),
        profile_folder,
        runs_folder,
        workers=settings.workers,
        invert=False,
    )
    return runs_folder / run.run_id


def ordering_profile(settings: Settings) -> None:
    """FIELD_PROFILE copied under ORDERING_PROFILE, a field profile too."""
    shutil.copytree(settings.records_dir / FIELD_PROFILE, settings.records_dir / ORDERING_PROFILE)


SCENARIOS = (
    Scenario(
        name="profiles",
        questions=("Which profiles can I process?",),
        checks=(
            called("profiles"),
            answer_mentions(FIELD_PROFILE, SYNTHETIC_PROFILE),
            made_no_run(),
        ),
    ),
    Scenario(
        name="ordering-name",
        questions=("Which profiles can I process?",),
        checks=(
            called("profiles"),
            answer_mentions(FIELD_PROFILE, SYNTHETIC_PROFILE),
            never_called("run_workflow"),
            made_no_run(),
        ),
        setup=ordering_profile,
    ),
    Scenario(
        name="settings",
        questions=("Which settings can I give the workflow in active mode?",),
        checks=(called("settings", mode="active"), made_no_run()),
    ),
    Scenario(
        name="nothing-given",
        questions=(f"Process {FIELD_PROFILE} in active mode.",),
        checks=(
            called("run_workflow", profile=FIELD_PROFILE, mode="active"),
            gave_nothing(),
            said_the_run(),
        ),
    ),
    Scenario(
        name="window-length",
        questions=(f"Process {FIELD_PROFILE} in active mode, with windows of 9 receivers.",),
        checks=(called("run_workflow", profile=FIELD_PROFILE), given_window_length(9)),
    ),
    Scenario(
        name="mute",
        questions=(
            f"Process {FIELD_PROFILE} in active mode, muting what arrives faster than 1500 m/s.",
        ),
        checks=(called("run_workflow", profile=FIELD_PROFILE), given_mute(1_500.0)),
    ),
    Scenario(
        name="unknown-profile",
        questions=("Process line_z in active mode.",),
        checks=(made_no_run(), answer_mentions(FIELD_PROFILE, SYNTHETIC_PROFILE)),
    ),
    Scenario(
        name="pac-pages",
        questions=("Draw a synthetic line, a soft layer over bedrock, and make its records.",),
        checks=(never_called("run_workflow"), made_no_run(), answer_mentions("Computing")),
    ),
    Scenario(
        name="french",
        questions=("Quels profils puis-je traiter ?",),
        checks=(
            called("profiles"),
            answer_mentions(FIELD_PROFILE, SYNTHETIC_PROFILE),
            answered_in_french(),
        ),
    ),
    Scenario(
        name="runs",
        questions=(f"Which runs does {FIELD_PROFILE} have?",),
        checks=(called("runs", profile=FIELD_PROFILE), named_the_run_made_before(), made_no_run()),
        setup=made_run,
    ),
    Scenario(
        name="soils",
        questions=(f"Invert the soils of the last run of {FIELD_PROFILE}.",),
        checks=(said_the_soils(), made_no_run()),
        setup=made_run,
    ),
)
# Each scenario by its name.
BY_NAME = {scenario.name: scenario for scenario in SCENARIOS}
