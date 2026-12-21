"""paco-evaluate [--plays N] [--out DIR] [scenario ...]: the chat's scenarios (every one, or those
named) played with the model PACO_LLM_* names (the environment or .env), each N times, the how-to
ones reading PAC's guide (PACO_GUIDE_FILE); the report printed and written in DIR."""

import argparse
import logging
from pathlib import Path

import anyio
from pydantic import ValidationError

from paco import logs
from paco.evaluation.playing import STORED_PROFILES, evaluate
from paco.evaluation.report import format_report
from paco.evaluation.scenarios import BY_NAME, SCENARIOS
from paco.llm.chat import chat_model
from paco.llm.settings import ModelSettings, missing
from paco.settings import get_settings


def main() -> None:
    """paco-evaluate: the scenarios played, the report printed and written."""
    parser = argparse.ArgumentParser(
        prog="paco-evaluate",
        description="Play the chat's scenarios with the model PACO_LLM_* names, and report each "
        "one's pass rate and the model's tokens. Every play calls the model.",
    )
    parser.add_argument(
        "scenarios",
        nargs="*",
        choices=[scenario.name for scenario in SCENARIOS],
        metavar="scenario",
        help=f"the scenarios to play: {', '.join(scenario.name for scenario in SCENARIOS)} "
        "(default: every one)",
    )
    parser.add_argument(
        "--plays",
        type=int,
        default=5,
        metavar="N",
        help="plays of each scenario, as the model samples (default: 5)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/evaluations"),
        metavar="DIR",
        help="where the report is written (default: data/evaluations)",
    )
    arguments = parser.parse_args()
    if arguments.plays < 1:
        parser.error("--plays must be at least 1")
    if not STORED_PROFILES.is_dir():
        parser.error(
            f"the stored test profiles are not in {STORED_PROFILES}: run it in PACo's checkout"
        )
    chosen = [BY_NAME[name] for name in arguments.scenarios] or SCENARIOS
    guide_file = get_settings().guide_file
    if any(scenario.needs_guide for scenario in chosen) and not (
        guide_file is not None and guide_file.is_file()
    ):
        parser.error(
            "the how-to scenarios read PAC's guide: set PACO_GUIDE_FILE to PAC's src/pac/guide.md"
        )
    try:
        settings = ModelSettings()  # pyright: ignore[reportCallIssue]  # its fields from .env
    except ValidationError as error:
        parser.error(f"no model to play with: set {missing(error)}")
    # PACo's server runs in this process, and its SDK logs every request: the plays' profiles say
    # what matters.
    logs.setup(logging.WARNING)
    report = anyio.run(
        evaluate, arguments.scenarios, arguments.plays, chat_model(settings), arguments.out
    )
    print(format_report(report))
    print(f"The report, with each play's transcript, in {arguments.out}.")


if __name__ == "__main__":
    main()
