"""What the assistant's sets try: a value PACo refuses, refused at its own key."""

import pytest
from pydantic import ValidationError
from sigpipe.objects.model import load_yaml

from paco.assistant.choices import CHOICES_FILE, Choices

FASTEST_M_PER_S = 1_500.0


@pytest.mark.parametrize("slowest_m_per_s", [FASTEST_M_PER_S, 2_000.0])
def test_a_mutes_slowest_at_or_over_its_fastest_is_refused_at_the_fastest(
    slowest_m_per_s: float,
) -> None:
    given = load_yaml(CHOICES_FILE, Choices, "assistant choices").model_dump() | {
        "standard_mute_min_velocity_m_per_s": slowest_m_per_s,
        "standard_mute_max_velocity_m_per_s": FASTEST_M_PER_S,
    }

    with pytest.raises(ValidationError) as refused:
        Choices.model_validate(given)

    assert [error["loc"] for error in refused.value.errors()] == [
        ("standard_mute_max_velocity_m_per_s",)
    ]
