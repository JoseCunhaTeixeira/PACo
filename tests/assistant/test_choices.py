"""What the assistant's sets try: a value PACo refuses, refused at its own key."""

import pytest
from pydantic import ValidationError
from sigpipe.objects.model import load_yaml

from paco.assistant.choices import CHOICES_FILE, MAX_PLACE_COUNT, Choices

# Each pair of choices a lowest and a highest: their keys, and the highest's value.
PAIRS = [
    ("standard_mute_min_velocity_m_per_s", "standard_mute_max_velocity_m_per_s", 1_500.0),
    ("image_min_frequency_hz", "image_max_frequency_hz", 50.0),
    ("image_min_velocity_m_per_s", "image_max_velocity_m_per_s", 1_000.0),
]


@pytest.mark.parametrize(("lowest_key", "highest_key", "highest"), PAIRS)
@pytest.mark.parametrize("over", [0.0, 500.0])
def test_a_pairs_lowest_at_or_over_its_highest_is_refused_at_the_highest(
    lowest_key: str, highest_key: str, highest: float, over: float
) -> None:
    given = load_yaml(CHOICES_FILE, Choices, "assistant choices").model_dump() | {
        lowest_key: highest + over,
        highest_key: highest,
    }

    with pytest.raises(ValidationError) as refused:
        Choices.model_validate(given)

    assert [error["loc"] for error in refused.value.errors()] == [(highest_key,)]


def test_a_set_s_windows_are_bounded() -> None:
    given = load_yaml(CHOICES_FILE, Choices, "assistant choices").model_dump()
    kept = Choices.model_validate(given | {"place_count": MAX_PLACE_COUNT})

    with pytest.raises(ValidationError) as refused:
        Choices.model_validate(given | {"place_count": MAX_PLACE_COUNT + 1})

    assert kept.place_count == MAX_PLACE_COUNT
    assert [error["loc"] for error in refused.value.errors()] == [("place_count",)]
