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
# The fewest places a set shows its rows at, and the most: a row's pictures a page holds, each
# an image made for every row.
MIN_PLACE_COUNT = 2
MAX_PLACE_COUNT = 50
# Each pair's highest, by key: its lowest's key, and the word that names the lowest.
HIGHEST_OVER = {
    "standard_mute_max_velocity_m_per_s": ("standard_mute_min_velocity_m_per_s", "slowest"),
    "image_max_frequency_hz": ("image_min_frequency_hz", "lowest"),
    "image_max_velocity_m_per_s": ("image_min_velocity_m_per_s", "slowest"),
}


def _shortest_first(counts: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(sorted(set(counts)))


class Choices(Model):
    """What the assistant's sets try, a row each value of a list, and what every set takes
    (choices.yaml's keys, each said there), null a step's usual rule or none; no list empty, a set
    needing a row."""

    place_count: Annotated[int, Field(ge=MIN_PLACE_COUNT, le=MAX_PLACE_COUNT)]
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
    image_min_frequency_hz: NonNegative
    image_max_frequency_hz: Positive
    image_min_velocity_m_per_s: Positive
    image_max_velocity_m_per_s: Positive

    @field_validator(*HIGHEST_OVER)
    @classmethod
    def _highest_over_lowest(cls, highest: float, info: ValidationInfo) -> float:
        """A pair's highest over its lowest (HIGHEST_OVER), refused at the highest's key: said
        beside the two (the lowest, refused on its own, is left to its own reason)."""
        assert info.field_name is not None  # a field's validator
        key, word = HIGHEST_OVER[info.field_name]
        lowest = info.data.get(key)
        if lowest is not None and highest <= lowest:
            raise ValueError(f"Input should be greater than the {word}")
        return highest


def read_choices(file: Path | None) -> Choices:
    """PACo's file, each key `file` gives in its place (None: PACo's alone). ValueError, naming the
    file and the key, for one it cannot read."""
    pacos = load_yaml(CHOICES_FILE, Choices, "assistant choices")
    return pacos if file is None else load_yaml(file, Choices, "assistant choices", defaults=pacos)


def choices() -> Choices:
    """What the sets try: PACo's file, each key the file the settings name gives in its place."""
    return read_choices(get_settings().assistant_choices_file)
