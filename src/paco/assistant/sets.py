"""A set: a step's rows imaged at the same places along the profile (make_set), each picture the
image's area alone, as PAC draws a dispersion image (draw_picture), PAC drawing the frames, ticks
and captions. Nothing is made twice: a records' processing's records are preprocessed and cleaned
once (records/<key>/), and a row's picture at a place drawn once (pictures/<key>.png and its .json),
each under the SHA-256 of what makes it."""

import hashlib
import json
import math
import shutil
import threading
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.image import imsave
from pydantic import Field
from sigpipe.algorithms.acquisition.windowing import build_windows
from sigpipe.applications.profile.folder import RECORDS_FOLDER as RUN_RECORDS_FOLDER
from sigpipe.applications.profile.folder import XMID_MARGIN_M, load_image, window_folder
from sigpipe.applications.profile.measuring import image_band
from sigpipe.applications.profile.processing import ProfileProcessing, check_processing
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.acquisition.window import Window
from sigpipe.objects.dispersion.dispersion import DispersionImage
from sigpipe.objects.model import Model
from sigpipe.pipelines.steps.files import Plot
from sigpipe.pipelines.steps.records import NoSegmentSelected, SelectionFK
from sigpipe.running.tasks import check

from paco.assistant.choices import MIN_PLACE_COUNT
from paco.assistant.cleaning import Cleaned, LeftOut, clean_records, left_out_of
from paco.assistant.imaging import image_windows
from paco.assistant.profile import GRID_EDGES
from paco.assistant.profile_run import (
    Clean,
    OnProgress,
    Prepared,
    prepare_records,
    profile_trigger_s,
)
from paco.assistant.steps import STEP_TITLES, ProfileFacts, Row, StepName

# A picture's largest side, pixels.
MAX_PICTURE_PX = 320
# The colours of PAC's dispersion images (PAC's plots/colormaps.ts), on each frequency's energies
# scaled to their largest, squared.
COLORMAP = "gist_stern_r"
# In a set's folder: the records of each records' processing, the pictures, and a row's windows
# while their pictures are drawn; in a records' folder, their cleaning.
RECORDS_FOLDER = "records"
PICTURES_FOLDER = "pictures"
WINDOWS_FOLDER = "windows"
CLEANED_FILE = "cleaned.json"
# A window's failure as sigpipe gives it (WindowOutcome.error) where its segment selection kept no
# segment.
NO_SEGMENT_ERROR = f"{NoSegmentSelected.__name__}: "
# The same failure as the pages say it, their step's name.
NO_SEGMENT_SAID = "Segment selection kept no segment."


class Picture(Model):
    """A window's image drawn alone: its PNG (`file`, in the set's folder), the window's middle
    (`xmid_m`), and the image's grid it spans, its first and last frequencies and velocities."""

    file: str
    xmid_m: float
    min_frequency_hz: float
    max_frequency_hz: float
    min_velocity_m_per_s: float
    max_velocity_m_per_s: float


class SetRow(Row):
    """A row of a set as the user sees it, its step's Row (its label, detail and settings, which
    keeping it keeps) with its pictures, one a place, None where its window does not fit (past the
    profile's end, or no shot within its distances) or failed; and why each window failed (`errors`,
    a place each, failure_said's; None where it imaged or no window fits; none in a question saved
    before they were kept). Where the rows' cleanings differ, its own (`left_out`; None where they
    agree, the set's), and what keeping it changes in what the set says the cleaning leaves out
    (`cleaning`, as the answer after it says it; written in its place)."""

    pictures: tuple[Picture | None, ...]
    errors: tuple[str | None, ...] = ()
    cleaning: str = ""
    left_out: LeftOut | None = Field(default=None, exclude=True)


class Lowered(Model):
    """A set made with a lower segment selection than its profile's: the Segment selection row it
    was made with (`row`), the profile's threshold (`threshold`), in how many of the set's windows
    that threshold kept no segment (`failed_count` of `window_count`), and at which places
    (`failed_m`, by their middles; none in a question saved before)."""

    row: Row
    threshold: float
    failed_count: int
    window_count: int
    failed_m: tuple[float, ...] = ()


class ImageSet(Model):
    """A step's rows imaged at the same places along the profile (`places_m`); what the records'
    cleaning left out of their windows (`left_out`: their rows', or where the rows' cleanings
    differ, the records' unmuted: G1's, whose records the user may keep), the profile's trigger the
    mutes run with (`trigger_s`, profile_trigger_s: None where the files' triggers stand), and the
    segment selection it was made with where the profile's kept no segment (`lowered`)."""

    step: StepName
    places_m: tuple[float, ...]
    rows: tuple[SetRow, ...]
    left_out: LeftOut = Field(default_factory=LeftOut)
    trigger_s: float | None = None
    lowered: Lowered | None = None


def failure_said(error: str) -> str:
    """A window's failure as sigpipe gives it (WindowOutcome.error: "<type>: <message>") said to
    the user: a segment selection that kept none in the pages' words (NO_SEGMENT_SAID: its rows,
    or the profile, say the threshold), else its message; the whole where no message follows the
    type."""
    if error.startswith(NO_SEGMENT_ERROR):
        return NO_SEGMENT_SAID
    _, _, message = error.partition(": ")
    return message.strip() or error.strip()


def window_count(rows: Sequence[SetRow]) -> int:
    """The windows of a set's `rows`: their places holding a picture or an error (a window that
    fits, imaged or failed)."""
    return sum(
        picture is not None or error is not None
        for row in rows
        for picture, error in zip(
            row.pictures, row.errors or (None,) * len(row.pictures), strict=True
        )
    )


def places(facts: ProfileFacts, receiver_count: int, count: int) -> tuple[float, ...]:
    """`count` places along the profile of `facts`, evenly spread from its first window of
    `receiver_count` receivers to its last (sliding a receiver), each a window's middle: its middle
    receiver (an odd count), or midway between its two middle ones; each window once where the
    profile holds fewer windows. ValueError for fewer than 2 places, or a window longer than the
    profile."""
    if count < MIN_PLACE_COUNT:
        raise ValueError(f"A set has {MIN_PLACE_COUNT} places or more, not {count}.")
    window_count = facts.receiver_count - receiver_count + 1
    if window_count < 1:
        raise ValueError(
            f"A window of {receiver_count} receivers is longer than the profile's "
            f"{facts.receiver_count}."
        )
    positions_m = facts.receiver_positions_m
    # Each window once at most: a count over the profile's windows costs no more than its windows.
    spread = np.linspace(0, window_count - 1, min(count, window_count))
    starts = sorted({round(one) for one in spread})
    middles = [start + (receiver_count - 1) / 2 for start in starts]
    return tuple(
        (positions_m[math.floor(middle)] + positions_m[math.ceil(middle)]) / 2 for middle in middles
    )


def make_set(
    folder: Path,
    step: StepName,
    rows: Sequence[Row],
    processing_of: Callable[[Row], ProfileProcessing],
    places_m: Sequence[float],
    profile: Profile,
    profile_folder: Path,
    *,
    workers: int,
    given: Collection[str] = (),
    kept_records: Collection[str] = (),
    selection_fallbacks: Sequence[Row] = (),
    stop: threading.Event | None = None,
    on_progress: OnProgress | None = None,
) -> ImageSet:
    """`step`'s `rows` imaged at `places_m` on `profile` (its records' files in
    `profile_folder`), on `workers` processes, into the set's `folder`. Each row's processing is
    `processing_of` it, the usual rules applied but to the settings set (`given`, their names, and
    the row's), its records cleaned and its trigger read as a profile's run does (prepare_records),
    those the user keeps though the cleaning left them out (`kept_records`) in its windows,
    without the figures; a row's window at a place is the profile's window whose middle is nearest
    it, within half a receiver spacing. A row no window of the profile fits (check_processing) is
    left out; none fitting, the first's ValueError raised. What is on disk already is not made
    again.
    `on_progress` is told the records preprocessed and the windows imaged, n of the set's to
    image; `stop`, once set, stops the set (Stopped). A window that fails says why (SetRow.errors),
    imaged again when asked again. Where the profile's segment selection kept no segment in some
    window (NoSegmentSelected), the set is made again with the next of `selection_fallbacks`
    (Segment selection rows) over every row's settings, as given, its rows keeping their own
    (`lowered`, counted on the profile's)."""

    def told(stage: str) -> None:
        if on_progress is not None:
            on_progress(stage)

    clean = _cleaner(folder, profile, profile_folder, workers, stop, told)

    def made(
        processing_of: Callable[[Row], ProfileProcessing], given: Collection[str]
    ) -> tuple[ImageSet, dict[str, str]]:
        return _made(
            folder, step, rows, processing_of, places_m, profile, clean,
            workers=workers, given=given, kept_records=kept_records, stop=stop, told=told,
        )  # fmt: skip

    image_set, errors = made(processing_of, given)
    failed_count, profile_window_count = _no_segment_count(errors), window_count(image_set.rows)
    failed_m = tuple(
        place_m
        for place, place_m in enumerate(image_set.places_m)
        if any(row.errors and row.errors[place] == NO_SEGMENT_SAID for row in image_set.rows)
    )
    lowered: Row | None = None
    fallbacks = iter(selection_fallbacks)
    while _no_segment_count(errors) and (fallback := next(fallbacks, None)) is not None:
        check(stop)
        told(
            f"imaging the {STEP_TITLES[step].lower()} set again, segment selection "
            f"{fallback.label.lower()}"
        )
        image_set, errors = made(
            _with_settings(processing_of, fallback.settings), {*given, *fallback.settings}
        )
        lowered = fallback
    if lowered is None:
        return image_set
    selection = processing_of(rows[0]).windows.first(SelectionFK)
    assert selection is not None  # a window's selection kept no segment
    return image_set.replace(
        lowered=Lowered(
            row=lowered,
            threshold=selection.threshold,
            failed_count=failed_count,
            window_count=profile_window_count,
            failed_m=failed_m,
        )
    )


def _made(
    folder: Path,
    step: StepName,
    rows: Sequence[Row],
    processing_of: Callable[[Row], ProfileProcessing],
    places_m: Sequence[float],
    profile: Profile,
    clean: Clean,
    *,
    workers: int,
    given: Collection[str],
    kept_records: Collection[str],
    stop: threading.Event | None,
    told: OnProgress,
) -> tuple[ImageSet, dict[str, str]]:
    """make_set's set made once with `processing_of` each row and the settings `given`, and its
    failed windows' errors, as sigpipe gives them (WindowOutcome.error), by their pictures' keys."""
    within_m = profile.receiver_spacing_m / 2 + XMID_MARGIN_M
    planned: list[tuple[Prepared, set[str], dict[str, Window]]] = []
    keys: list[list[str | None]] = []  # each row's pictures' keys, a place each (None: no window)
    unmuted: Cleaned | None = None  # the records' cleaning unmuted: every row's
    left_outs: list[LeftOut] = []  # what each row's cleaning left out of its windows
    shown: list[Row] = []  # the rows some window of the profile fits
    refused: ValueError | None = None
    for row in rows:
        check(stop)
        row_given = {*given, *row.settings}
        processing = _without_figures(processing_of(row))
        try:
            check_processing(processing, profile)
        except ValueError as error:  # no window fits it: left out of the set
            refused = refused or error
            continue
        shown.append(row)
        prepared = prepare_records(
            processing, profile, clean, given=row_given, kept_records=kept_records
        )
        unmuted = unmuted or prepared.unmuted
        left_outs.append(prepared.left_out)
        windows = build_windows(profile, prepared.processing.windowing)
        row_keys: list[str | None] = []
        to_make: dict[str, Window] = {}
        for place_m in places_m:
            window = _nearest(windows, place_m, within_m)
            if window is None:
                row_keys.append(None)
                continue
            key = _picture_key(prepared, window, row_given)
            row_keys.append(key)
            if _picture(folder, key) is None:
                to_make[key] = window
        planned.append((prepared, row_given, to_make))
        keys.append(row_keys)

    if not shown:
        assert refused is not None  # rows were given, each refused
        raise refused
    assert unmuted is not None  # a row shown, its records cleaned
    total = sum(len(to_make) for _, _, to_make in planned)
    title = STEP_TITLES[step].lower()

    def counted(before: int) -> Callable[[int, int], None]:
        return lambda done, _: told(f"imaging the {title} set: {before + done} of {total}")

    done = 0
    errors: dict[str, str] = {}  # the failed windows' errors, sigpipe's, by their pictures' keys
    for prepared, row_given, to_make in planned:
        if to_make:
            errors |= _image(
                folder, prepared, row_given, to_make, profile, workers, stop, counted(done)
            )
            done += len(to_make)
    apart = any(one != left_outs[0] for one in left_outs)  # the rows' cleanings differ
    image_set = ImageSet(
        step=step,
        places_m=tuple(places_m),
        rows=tuple(
            SetRow(
                label=row.label,
                detail=row.detail,
                settings=row.settings,
                pictures=tuple(None if key is None else _picture(folder, key) for key in row_keys),
                errors=tuple(
                    failure_said(errors[key]) if key in errors else None for key in row_keys
                ),
                left_out=left_out if apart else None,
            )
            for row, row_keys, left_out in zip(shown, keys, left_outs, strict=True)
        ),
        left_out=left_out_of(unmuted, profile) if apart else left_outs[0],
        trigger_s=profile_trigger_s(unmuted, profile),
    )
    return image_set, errors


def _with_settings(
    processing_of: Callable[[Row], ProfileProcessing], settings: Mapping[str, object]
) -> Callable[[Row], ProfileProcessing]:
    """`processing_of` each row with `settings` over its own."""
    return lambda row: processing_of(row.replace(settings={**row.settings, **settings}))


def _no_segment_count(errors: Mapping[str, str]) -> int:
    """How many of the windows' `errors` (sigpipe's) say their segment selection kept none."""
    return sum(error.startswith(NO_SEGMENT_ERROR) for error in errors.values())


def draw_picture(image: DispersionImage, folder: Path, file: str, *, xmid_m: float) -> Picture:
    """`image` drawn as PAC draws a dispersion image's area, alone (no axes, no curve): each
    frequency's energies scaled to their largest and squared, in COLORMAP, the fastest velocity at
    the top, at most MAX_PICTURE_PX a side (a pixel the largest of the samples it covers, so that
    no ridge fades); saved as PNG `file` of `folder`. Its Picture, the window's middle `xmid_m`."""
    energies = np.asarray(image.energies, dtype=np.float64)
    largest = energies.max(axis=1, keepdims=True)
    scaled = (energies / np.where(largest > 0, largest, 1.0)) ** 2
    shown = _shrunk(_shrunk(scaled, axis=0), axis=1)
    path = folder / file
    path.parent.mkdir(parents=True, exist_ok=True)
    imsave(path, colormaps[COLORMAP](shown.T[::-1]))
    return Picture(
        file=file,
        xmid_m=xmid_m,
        min_frequency_hz=float(image.frequencies_hz[0]),
        max_frequency_hz=float(image.frequencies_hz[-1]),
        min_velocity_m_per_s=float(image.velocities_m_per_s[0]),
        max_velocity_m_per_s=float(image.velocities_m_per_s[-1]),
    )


def _cleaner(
    folder: Path,
    profile: Profile,
    profile_folder: Path,
    workers: int,
    stop: threading.Event | None,
    told: OnProgress,
) -> Clean:
    """prepare_records' cleaning for a set in `folder`: each records' processing's records
    preprocessed and cleaned once, in records/<key>/, their cleaning kept beside them."""

    def clean(processing: ProfileProcessing, reach_m: float | None) -> tuple[Path, Cleaned]:
        key = _key(
            profile.model_dump(mode="json"),
            processing.records.model_dump(mode="json"),
            image_band(processing.windows),  # the band the records' signal is measured in
            reach_m,
        )
        records_folder = folder / RECORDS_FOLDER / key
        known = records_folder / CLEANED_FILE
        if known.exists():
            return records_folder, Cleaned.load(known)
        told("preprocessing the records")
        cleaned = clean_records(
            processing, profile, profile_folder, records_folder, workers,
            reach_m=reach_m, stop=stop,
        )  # fmt: skip
        cleaned.save(known)
        return records_folder, cleaned

    return clean


def _image(
    folder: Path,
    prepared: Prepared,
    given: Collection[str],
    to_make: dict[str, Window],
    profile: Profile,
    workers: int,
    stop: threading.Event | None,
    on_progress: Callable[[int, int], None],
) -> dict[str, str]:
    """A row's windows `to_make` (by their pictures' keys) imaged in the set's `folder`, a picture
    drawn of each that succeeded, the windows removed after: the failed ones' errors, as sigpipe
    gives them (WindowOutcome.error), by their keys."""
    windows_folder = folder / WINDOWS_FOLDER / _key(prepared.processing.model_dump(mode="json"))
    try:
        _, outcomes = image_windows(
            prepared.processing,
            profile,
            list(to_make.values()),
            prepared.records,
            prepared.folder / RUN_RECORDS_FOLDER,
            windows_folder,
            workers,
            prepared.exclusions,
            given=given,
            on_progress=on_progress,
            stop=stop,
        )
        by_folder = {outcome.folder: outcome for outcome in outcomes}
        errors: dict[str, str] = {}
        for key, window in to_make.items():
            window_name = window_folder(window.xmid_m)
            outcome = by_folder.get(window_name)
            if outcome is not None and outcome.status == "succeeded":
                image = load_image(windows_folder / window_name)
                file = f"{PICTURES_FOLDER}/{key}.png"
                picture = draw_picture(image, folder, file, xmid_m=window.xmid_m)
                picture.save(folder / PICTURES_FOLDER / f"{key}.json")
            elif outcome is not None and outcome.error is not None:
                errors[key] = outcome.error
        return errors
    finally:
        shutil.rmtree(windows_folder, ignore_errors=True)


def _picture_key(prepared: Prepared, window: Window, given: Collection[str]) -> str:
    """The key of `window`'s picture with `prepared`'s processing, on its records (their key, its
    records' folder's name) without what their exclusions leave out, the grid's edges of the
    settings `given` never raised (raise_grids; none given, a key as before they counted)."""
    edges = sorted(set(given) & GRID_EDGES)
    return _key(
        prepared.processing.model_dump(mode="json"),
        window.xmid_m,
        prepared.folder.name,
        prepared.exclusions.model_dump(mode="json"),
        *([edges] if edges else []),
    )


def _picture(folder: Path, key: str) -> Picture | None:
    """The picture drawn under `key` in the set's `folder`; None where none is (not made yet, or
    its window failed)."""
    path = folder / PICTURES_FOLDER / f"{key}.json"
    return Picture.load(path) if path.exists() else None


def _nearest(windows: Sequence[Window], place_m: float, within_m: float) -> Window | None:
    """The window of `windows` whose middle is nearest `place_m`, within `within_m`; None."""
    nearest = min(windows, key=lambda window: abs(window.xmid_m - place_m), default=None)
    if nearest is None or abs(nearest.xmid_m - place_m) > within_m:
        return None
    return nearest


def _without_figures(processing: ProfileProcessing) -> ProfileProcessing:
    """`processing` without its figures' steps: a set's windows and records are only pictured."""
    return processing.replace(
        records=processing.records.without(Plot), windows=processing.windows.without(Plot)
    )


def _key(*parts: object) -> str:
    """The SHA-256 of `parts` (JSON's), what makes a file a set keeps."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def _shrunk(values: np.ndarray, *, axis: int) -> np.ndarray:
    """`values` at most MAX_PICTURE_PX long along `axis`, each new sample the largest of those it
    covers."""
    count = values.shape[axis]
    if count <= MAX_PICTURE_PX:
        return values
    starts = np.linspace(0, count, MAX_PICTURE_PX + 1)[:-1].round().astype(int)
    return np.maximum.reduceat(values, starts, axis=axis)
