"""What the model has seen of the committed line: each window's pick, as look showed it (its image,
a sheet, a review sheet), so that decide accepts no pick unseen when the model sees the images, and
look review shows the next windows to see. A pick is seen once a figure showed it after it was made:
a later pick of the window, or a commit of the line, makes it unseen again."""

from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict
from sigpipe.dataio.run import RunManifest

from paco.autonomous.tools.trials import Study
from paco.qc.log import latest, read_attempts
from paco.qc.models import Attempt

SEEN = "seen.jsonl"  # in the study's folder


class Glance(BaseModel):
    """A window's pick shown to the model: the run, the window, when its pick was made."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    unit: str
    picked_at: str | None  # its latest picking attempt's end, as logged; None: never picked
    at: datetime


def picked_windows(run_folder: Path, manifest: RunManifest) -> list[str]:
    """The line's windows with a pick of their own (a picking attempt), along the line."""
    attempts = read_attempts(run_folder)
    return [
        window.folder
        for window in manifest.windows
        if latest(attempts, window.folder, "picking") is not None
    ]


def record(study: Study, run_folder: Path, run_id: str, units: Iterable[str]) -> None:
    """`units`' current picks, shown to the model now."""
    attempts = read_attempts(run_folder)
    now = datetime.now(UTC)
    with (study.folder / SEEN).open("a", encoding="utf-8") as file:
        for unit in units:
            file.write(
                Glance(
                    run_id=run_id, unit=unit, picked_at=_picked_at(attempts, unit), at=now
                ).model_dump_json()
                + "\n"
            )


def unseen(study: Study, run_folder: Path, run_id: str, units: Sequence[str]) -> list[str]:
    """Those of `units` whose current pick no figure has shown the model, in their order."""
    path = study.folder / SEEN
    glances = (
        [Glance.model_validate_json(line) for line in path.read_text("utf-8").splitlines() if line]
        if path.exists()
        else []
    )
    seen = {(one.unit, one.picked_at) for one in glances if one.run_id == run_id}
    attempts = read_attempts(run_folder)
    return [unit for unit in units if (unit, _picked_at(attempts, unit)) not in seen]


def _picked_at(attempts: tuple[Attempt, ...], unit: str) -> str | None:
    picked = latest(attempts, unit, "picking")
    return picked.finished_at.isoformat() if picked is not None and picked.finished_at else None
