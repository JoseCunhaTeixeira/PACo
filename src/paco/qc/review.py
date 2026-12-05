"""The line's picks reviewed by eye: every window (or only those its labels leave open: a small
margin, or M0 far from both neighbours'), each shown to the model beside its neighbours (PAC's
colours, the picks drawn, the reviewed window's pieces numbered), which says of each piece its
mode or none, where M0's ridge stops showing at its low end, and, where a ridge is not followed,
a lasso around it to pick it with. Its answers are verdicts the line is labelled again with
(sigpipe's Verdict: the labels a piece may take), low ends its M0 is cut at and lassos its modes
are picked again with; they are kept in the run (review.json) and taken again when the same
pieces are picked again, so that a pick made again is the same and costs nothing more."""

import base64
import io
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import anyio
import numpy as np
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sigpipe.algorithms.picking.dispersion.lines import Verdict, WindowLabels, mode_points
from sigpipe.dataio.run import load_image, xmid_of
from sigpipe.dataio.run.writing import write_atomic

from paco import prompts
from paco.llm.protocol import ChatModel, Filled

if TYPE_CHECKING:
    from matplotlib.axes import Axes

REVIEW_FILE = "review.json"
# The picks as PAC's figures draw them: M0 white, M1 cyan, M2 magenta.
COLOURS = {0: "white", 1: "#00d5ff", 2: "#ff4fd8"}
MARKERS = {0: "o", 1: "^", 2: "s"}


class ReviewRules(BaseModel):
    """Which windows are reviewed, and how many."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    every: bool = Field(default=True, description="Every window reviewed; else the open ones.")
    most_windows: int = Field(default=12, ge=0, description="The open ones reviewed at most.")
    concurrency: int = Field(default=4, ge=1, description="Windows asked of the model at once.")
    open_margin: float = Field(default=1.0, ge=0, description="A label under it is open.")
    jump: float = Field(
        default=0.1, gt=0, description="M0 this far from both neighbours' (ln f, ln v): jumped."
    )
    neighbours: int = Field(default=2, ge=0, description="Windows shown each side of it.")


class PieceVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    piece: int = Field(description="The piece's number on the middle image.")
    verdict: Literal["keep", "M0", "M1", "M2", "none"] = Field(
        description="keep: its mode as given; M0, M1, M2: that mode; none: no mode's ridge."
    )
    why: str = Field(description="What the images show: at most eight words.")


class Lasso(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["M0", "M1", "M2"]
    polygon: list[list[float]] = Field(
        description="4 to 10 [frequency Hz, velocity m/s] points around the ridge, on the middle "
        "image's axes."
    )
    why: str = Field(description="Why its picks miss this ridge: at most eight words.")


class ReviewForm(BaseModel):
    """The model's review: why first (a form does not think), each piece, M0's low end, the
    ridges to pick again by lasso."""

    model_config = ConfigDict(extra="forbid")

    why: str = Field(description="What the middle image and its neighbours show: one sentence.")
    pieces: list[PieceVerdict]
    m0_from_hz: float | None = Field(
        description="The lowest frequency where M0's ridge still shows; null: where it starts."
    )
    lassos: list[Lasso] = Field(
        description="Each mode whose ridge its picks do not follow, a lasso around it; else none."
    )


SCHEMA: dict[str, Any] = ReviewForm.model_json_schema()


@dataclass(frozen=True)
class Piece:
    """A piece of ridge of the reviewed window: its number, the mode it was given (None: none),
    its band (Hz) and median velocity (m/s)."""

    number: int
    label: int | None
    fmin: float
    fmax: float
    velocity: float


@dataclass(frozen=True)
class Reviewed:
    """What a review gives the pick: verdicts and M0 low ends by window, and what each window's
    review said (its attempt's inputs)."""

    verdicts: dict[str, list[Verdict]]
    low_ends: dict[str, dict[int, float]]
    lassos: dict[str, list[tuple[str, list[tuple[float, float]]]]]
    said: dict[str, dict[str, Any]]


class ReviewError(Exception):
    """The model's review did not parse twice."""


def uncertain(
    order: Sequence[str], labels: Mapping[str, WindowLabels], rules: ReviewRules
) -> list[str]:
    """The windows of `order` to review, the most open first: those with a label under
    `open_margin` (the smallest first), then those whose M0 lies over `jump` from both
    neighbours' (the farthest first), at most `most_windows`."""
    scores: dict[str, float] = {}
    for unit in order:
        margins = [
            margin
            for margin, label in zip(labels[unit].margins, labels[unit].labels, strict=True)
            if label is not None and margin is not None
        ]
        if margins and min(margins) < rules.open_margin:
            scores[unit] = min(margins)
    m0 = {unit: mode_points(labels[unit]).get(0) for unit in order}
    for i, unit in enumerate(order):
        here = m0[unit]
        if here is None or unit in scores:
            continue
        sides = [m0[order[j]] for j in (i - 1, i + 1) if 0 <= j < len(order)]
        far = [d for side in sides if side is not None and (d := distance(here, side)) is not None]
        if far and min(far) > rules.jump:
            scores[unit] = rules.open_margin + 1 / (1 + min(far))
    return sorted(scores, key=lambda unit: (scores[unit], xmid_of(unit)))[: rules.most_windows]


def distance(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> float | None:
    """The median distance, in the (ln f, ln v) plane, from a's points within b's band to b's
    nearest point: a steep lobe and a flat ridge alike; None under 5 such points."""
    within = (a[0] >= b[0].min()) & (a[0] <= b[0].max())
    if within.sum() < 5:
        return None
    pa = np.stack([np.log(a[0][within]), np.log(a[1][within])], axis=1)
    pb = np.stack([np.log(b[0]), np.log(b[1])], axis=1)
    return float(np.median(np.sqrt(((pa[:, None] - pb[None]) ** 2).sum(axis=2)).min(axis=1)))


# The unlabelled pieces numbered beside the labelled ones, the strongest: a mode they may be.
UNLABELLED = 3


def shown_of(labels: WindowLabels) -> list[int]:
    """The segments of a window a review numbers, in their order: every labelled one, and the
    UNLABELLED strongest of the others."""
    pairs = list(zip(labels.segments, labels.labels, strict=True))
    others = sorted(
        (i for i, (_, label) in enumerate(pairs) if label is None),
        key=lambda i: -pairs[i][0].energy,
    )[:UNLABELLED]
    return sorted([i for i, (_, label) in enumerate(pairs) if label is not None] + others)


def pieces_of(labels: WindowLabels) -> list[Piece]:
    return [
        Piece(
            number=n,
            label=labels.labels[i],
            fmin=round(float(labels.segments[i].fs[0]), 3),
            fmax=round(float(labels.segments[i].fs[-1]), 3),
            velocity=round(float(np.median(labels.segments[i].vs)), 1),
        )
        for n, i in enumerate(shown_of(labels), start=1)
    ]


def strip(
    run_folder: Path, order: Sequence[str], unit: str, labels: Mapping[str, WindowLabels], side: int
) -> bytes:
    """Window `unit`'s image beside its `side` neighbours each side, as PAC draws them, the picks
    of the line's labels on each, the reviewed window framed, its pieces numbered: a PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    at = order.index(unit)
    shown = list(order[max(0, at - side) : at + side + 1])
    figure, axes = plt.subplots(1, len(shown), figsize=(3.1 * len(shown), 3.1), dpi=100)
    for ax, name in zip(np.atleast_1d(axes), shown, strict=True):
        draw(ax, run_folder / name, mode_points(labels[name]))
        ax.tick_params(labelsize=7)
        reviewed = name == unit
        ax.set_title(f"xmid {xmid_of(name):g} m" + (" (reviewed)" if reviewed else ""),
                     fontsize=9, fontweight="bold" if reviewed else "normal")  # fmt: skip
        if reviewed:
            for spine in ax.spines.values():
                spine.set_linewidth(2.5)
            segments = [labels[name].segments[i] for i in shown_of(labels[name])]
            for piece, segment in zip(pieces_of(labels[name]), segments, strict=True):
                j = segment.fs.size // 2
                ax.annotate(str(piece.number), (float(segment.fs[j]), float(segment.vs[j])),
                            xytext=(6, 6), textcoords="offset points", fontsize=8,
                            fontweight="bold", bbox={"boxstyle": "round,pad=0.15", "fc": "white",
                                                     "ec": "black", "lw": 0.6})  # fmt: skip
    figure.supxlabel("Frequency (Hz)", fontsize=8)
    figure.supylabel("Phase velocity (m/s)", fontsize=8)
    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    plt.close(figure)
    return buffer.getvalue()


def draw(
    ax: Axes,
    folder: Path,
    picks: Mapping[int, tuple[np.ndarray, np.ndarray]],
    fmax: float = 100.0,
) -> None:
    """Window `folder`'s image on matplotlib's `ax` as PAC draws it (each frequency scaled from
    its least value to its largest), up to `fmax` Hz, and `picks`, each mode's points by its
    number."""
    image = load_image(folder)
    fs, vs = np.asarray(image.fs, float), np.asarray(image.vs, float)
    values = np.asarray(image.fv_map, float)
    low = values.min(axis=1, keepdims=True)
    span = values.max(axis=1, keepdims=True) - low
    scaled = np.divide(values - low, span, out=np.zeros_like(values), where=span > 0)
    ax.pcolormesh(fs, vs, scaled.T, cmap="gist_stern_r", shading="auto", vmin=0, vmax=1)
    for number, (f, v) in picks.items():
        ax.scatter(f, v, s=10, c=COLOURS.get(number, "red"), marker=MARKERS.get(number, "o"),
                   edgecolors="black", linewidths=0.4, zorder=3)  # fmt: skip
    ax.set_xlim(float(fs.min()), min(float(fs.max()), fmax))
    ax.set_ylim(max(float(vs.min()), 30.0), float(vs.max()))


def verdicts_of(pieces: Sequence[Piece], form: ReviewForm) -> list[Verdict]:
    """The form's verdicts on the pieces it names: keep, its own label; a mode, that one; none,
    no mode."""
    by_number = {piece.number: piece for piece in pieces}
    found: list[Verdict] = []
    for said in form.pieces:
        piece = by_number.get(said.piece)
        if piece is None:
            continue
        if said.verdict == "keep":
            labels = frozenset({piece.label if piece.label is not None else -1})
        elif said.verdict == "none":
            labels = frozenset({-1})
        else:
            labels = frozenset({int(said.verdict[1])})
        found.append(
            Verdict(fmin=piece.fmin, fmax=piece.fmax, velocity=piece.velocity, labels=labels)
        )
    return found


async def ask(
    model: ChatModel, png: bytes, pieces: Sequence[Piece], facts: str
) -> tuple[ReviewForm, tuple[Filled, ...]]:
    """The model's review of a strip; a form that does not parse sent back once with its error."""
    listing = "\n".join(
        f"piece {piece.number}: {'M' + str(piece.label) if piece.label is not None else 'no mode'}"
        f", {piece.fmin:g} to {piece.fmax:g} Hz, about {piece.velocity:.0f} m/s"
        for piece in pieces
    )
    url = f"data:image/png;base64,{base64.b64encode(png).decode()}"
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": prompts.prompt("review")},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"{facts}\n\nThe middle image's pieces:\n{listing}"},
                {"type": "image_url", "image_url": {"url": url}},
            ],
        },
    ]
    fills: list[Filled] = []
    said = ""
    for _ in range(2):
        filled = await model.fill(messages, SCHEMA)
        fills.append(filled)
        try:
            return ReviewForm.model_validate_json(filled.content), tuple(fills)
        except ValidationError as error:
            said = "; ".join(str(item["msg"]) for item in error.errors())
            messages.append({"role": "assistant", "content": filled.content})
            messages.append({"role": "user", "content": f"Not valid: {said}. Fill it again."})
    raise ReviewError(said)


def review_line(
    run_folder: Path,
    order: Sequence[str],
    labels: Mapping[str, WindowLabels],
    rules: ReviewRules,
    facts: str,
    chat: Callable[[], ChatModel],
    model_name: str,
) -> Reviewed:
    """The line's windows reviewed (every one, or the open ones: uncertain): each one's review
    kept in the run taken again when its pieces are the same, else asked of the model `chat`
    makes, `concurrency` at once; what they give the pick."""
    path = run_folder / REVIEW_FILE
    record: dict[str, Any] = (
        json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"windows": {}}
    )
    jobs: list[tuple[str, bytes, list[Piece]]] = []
    forms: dict[str, ReviewForm] = {}
    for unit in list(order) if rules.every else uncertain(order, labels, rules):
        pieces = pieces_of(labels[unit])
        kept = record["windows"].get(unit)
        if kept is not None and kept.get("pieces") == [asdict(piece) for piece in pieces]:
            forms[unit] = ReviewForm.model_validate(kept["form"])
            continue
        jobs.append((unit, strip(run_folder, order, unit, labels, rules.neighbours), pieces))

    async def asked() -> dict[str, tuple[ReviewForm, tuple[Filled, ...]]]:
        model = chat()
        limit = anyio.CapacityLimiter(rules.concurrency)
        found: dict[str, tuple[ReviewForm, tuple[Filled, ...]]] = {}

        async def one(unit: str, png: bytes, pieces: list[Piece]) -> None:
            async with limit:
                found[unit] = await ask(model, png, pieces, facts)

        async with anyio.create_task_group() as group:
            for unit, png, pieces in jobs:
                group.start_soon(one, unit, png, pieces)
        return found

    answers = anyio.run(asked) if jobs else {}
    for unit, png, pieces in jobs:
        del png
        form, fills = answers[unit]
        forms[unit] = form
        record["windows"][unit] = {
            "at": datetime.now(UTC).isoformat(),
            "model": model_name,
            "pieces": [asdict(piece) for piece in pieces],
            "form": form.model_dump(mode="json"),
            "tokens": {
                "prompt": sum(one.prompt_tokens or 0 for one in fills),
                "completion": sum(one.completion_tokens or 0 for one in fills),
            },
        }
    if jobs:
        write_atomic(path, json.dumps(record, indent=1))
    reviewed = Reviewed(verdicts={}, low_ends={}, lassos={}, said={})
    for unit, form in forms.items():
        pieces = pieces_of(labels[unit])
        reviewed.verdicts[unit] = verdicts_of(pieces, form)
        if form.m0_from_hz is not None:
            reviewed.low_ends[unit] = {0: float(form.m0_from_hz)}
        reviewed.lassos[unit] = [
            (lasso.mode, [(float(point[0]), float(point[1])) for point in lasso.polygon])
            for lasso in form.lassos
            if len(lasso.polygon) >= 3 and all(len(point) == 2 for point in lasso.polygon)
        ]
        reviewed.said[unit] = {
            "model": record["windows"][unit].get("model", model_name),
            "why": form.why,
            "pieces": [
                {**asdict(piece), "verdict": one.verdict, "why": one.why}
                for one in form.pieces
                for piece in pieces
                if piece.number == one.piece
            ],
            "m0_from_hz": form.m0_from_hz,
            "lassos": [lasso.model_dump(mode="json") for lasso in form.lassos],
        }
    return reviewed
