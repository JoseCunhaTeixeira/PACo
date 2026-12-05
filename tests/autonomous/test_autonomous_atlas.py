"""PACo's atlas: reference figures of good and bad data, each sheet's caption read as a prompt
is; made up for each case, drawn again alike."""

from pathlib import Path

import numpy as np
import pytest

from paco.autonomous import prompts
from paco.autonomous.atlas import (
    CORRELATIONS,
    GATHER_TITLE,
    GATHERS,
    IMAGES,
    image,
    make,
    true_m0,
)


def test_each_sheet_has_its_caption_and_figure() -> None:
    sheets: dict[str, tuple[str, bytes]] = dict(zip(prompts.ATLAS, prompts.atlas(), strict=True))

    for name, (caption, figure) in sheets.items():
        assert caption.startswith("PACo's atlas, ") and name in caption.splitlines()[0]
        assert figure.startswith(b"\x89PNG")
        # A paragraph or a list item on one line, as the model reads it.
        assert all(len(line) > 60 for line in caption.splitlines() if line), name
    # Each panel the figure titles, the caption names, in order.
    for name, titles in (
        ("gathers", [GATHER_TITLE, *(title for _, title, _ in GATHERS)]),
        ("images", [one.title for one in IMAGES]),
        ("correlations", [one.title for one in CORRELATIONS]),
    ):
        items = [line for line in sheets[name][0].splitlines() if line.startswith("- ")]
        assert [item[2:].split(" (")[0] for item in items] == titles, name


@pytest.mark.parametrize(
    ("title", "green"),
    [
        ("1. Clean", None),  # M0's energy held from its lowest frequency to its highest
        ("6. A gap, one mode", (14.0, 22.5)),  # M0 silenced there
        ("9. A big bump", (30.0, 40.5)),  # a brighter, faster mode in its place
        ("16. No surface waves", (0.0, 100.0)),  # no mode excited
    ],
)
def test_the_true_m0_is_green_where_its_image_holds_none_of_its_energy(
    title: str, green: tuple[float, float] | None
) -> None:
    # Green: nothing to guess, as the caption says; white: the pick to make.
    example = next(one for one in IMAGES if one.title == title)

    fs, _, held = true_m0(example.shot, image(example.shot))

    low, high = green or (0.0, 0.0)
    assert np.array_equal(held, ~((fs > low) & (fs < high))), title


@pytest.mark.slow
def test_the_atlas_is_drawn_again_alike(tmp_path: Path) -> None:
    # A change of a case or of the drawing that moves a figure asks to draw it again, to read its
    # caption again, and a new prompts' version.
    make(tmp_path / "atlas")

    for name in prompts.ATLAS:
        drawn = (tmp_path / "atlas" / f"{name}.png").read_bytes()
        assert drawn == (prompts.ATLAS_FOLDER / f"{name}.png").read_bytes(), name
