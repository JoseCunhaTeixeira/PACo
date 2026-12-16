"""What the assistant's sets try (Choices): choices.yaml beside this module, PACo's own; the file
the settings name (assistant_choices_file, PAC's own) gives any of its keys in its place. Read at
each set: a file changed holds from the next set on."""

from pathlib import Path
from typing import Annotated

from pydantic import AfterValidator, Field, PositiveInt, ValidationInfo, field_validator
from sigpipe.objects.model import Model, NonNegative, Positive, load_yaml

from paco.settings import get_settings

CHOICES_FILE = Path(__file__).with_name("choices.yaml")
# The shortest window sigpipe's windowing takes (Windowing.receiver_count's bound), receivers.
MIN_WINDOW_RECEIVER_COUNT = 3
# The fewest places a set shows its rows at.
MIN_PLACE_COUNT = 2


def _shortest_first(counts: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(sorted(set(counts)))


class Choices(Model):
    """What the assistant's sets try, a row each value of a list (choices.yaml's keys, each said
    there), null a step's usual rule or none; no list empty, a set needing a row."""

    place_count: Annotated[int, Field(ge=MIN_PLACE_COUNT)]
    window_receiver_counts: Annotated[
        tuple[Annotated[int, Field(ge=MIN_WINDOW_RECEIVER_COUNT)], ...],
        Field(min_length=1),
        AfterValidator(_shortest_first),
    ]
    reach_fractions: Annotated[
        tuple[tuple[PositiveInt, PositiveInt] | None, ...], Field(min_length=1)
    ]
    nearest_window_lengths: Annotated[tuple[Positive | None, ...], Field(min_length=1)]
    correlated_nearest_window_lengths: Annotated[tuple[NonNegative, ...], Field(min_length=1)]
    correlated_farthest_window_lengths: Annotated[tuple[Positive, ...], Field(min_length=1)]
    standard_mute_min_velocity_m_per_s: Positive
    standard_mute_max_velocity_m_per_s: Positive
    mute_cone_widening: Annotated[float, Field(gt=1)]
    segment_crossing_counts: Annotated[tuple[PositiveInt, ...], Field(min_length=1)]
    selection_thresholds: Annotated[
        tuple[Annotated[float, Field(gt=0, le=1)] | None, ...], Field(min_length=1)
    ]

    @field_validator("standard_mute_max_velocity_m_per_s")
    @classmethod
    def _standard_mute_fast_over_slow(cls, fastest: float, info: ValidationInfo) -> float:
        """The standard mute's fastest over its slowest, refused at the fastest's key: said beside
        the two (the slowest, refused on its own, is left to its own reason)."""
        slowest = info.data.get("standard_mute_min_velocity_m_per_s")
        if slowest is not None and fastest <= slowest:
            raise ValueError("Input should be greater than the slowest")
        return fastest


def choices() -> Choices:
    """What the sets try: PACo's file, each key the file the settings name gives in its place."""
    pacos = load_yaml(CHOICES_FILE, Choices, "assistant choices")
    given = get_settings().assistant_choices_file
    return (
        pacos if given is None else load_yaml(given, Choices, "assistant choices", defaults=pacos)
    )
