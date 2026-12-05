"""PACo's atlas drawn again (python -m paco.autonomous.atlas [<out>]): the reference figures the
host shows a model with vision (prompts.atlas), made up for each case, none of a real line's. Each
case is a layered ground whose Rayleigh modes sigpipe's forward model gives (the phase velocity of
each mode at each frequency); its shot sums those modes, each excited as the case sets, over a
broadband source, then adds what the case adds (noise, noisy traces, a refraction, another source,
a ringing receiver); its window's image is sigpipe's phase shift of that shot, drawn as look draws
images, with the ground's true M0 dotted: white where the image holds its energy (the pick to make),
green where it holds none (nothing to guess). The images go from very clean to worse, a row a grade,
over grounds, windows and images' grids of their own. Each sheet's figure is written into <out>, by
default the prompts' atlas folder, beside its caption, which says what each case's shot holds: a
change of a case or of the drawing asks to read its caption again."""

import io
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure, SubFigure
from PIL import Image, ImageColor
from sigpipe.algorithms.dispersion.phase_shift import phase_shift
from sigpipe.algorithms.inversion.rayleigh.seismic.forward import fwd_seismic_phase
from sigpipe.algorithms.quality.image import ImageLimits, measure_image
from sigpipe.base import Coordinate, DispersionImage, LinearAcquisition, VelocityType
from sigpipe.base.stream import Stream
from sigpipe.dataio.stream.plotting import draw_stream

from paco.autonomous import prompts
from paco.autonomous.tools.look import DPI, Mute, draw_correlations, draw_image, draw_lines

# The records: 3 s at 500 Hz (columns of 1/3 Hz, as PAC's lines), receivers 1.5 m apart.
SAMPLING = 500.0
SAMPLES = 1_500
SPACING = 1.5
FREQUENCIES = np.fft.rfftfreq(SAMPLES, 1 / SAMPLING)
# The colours a sheet keeps: as sharp to the eye, a few times lighter, and the host sends the
# atlas with every call.
COLOURS = 128
# The gathers' mute, drawn: PACo's standard window, with the tail PACo gives it.
MUTE = Mute(vmin=80, vmax=1_500)
# The true M0 where the image holds none of its energy: green, a colour the images' scale has not,
# edged darker.
NO_ENERGY = "#00e64d"
NO_ENERGY_EDGE = "#00591f"

type Amplitude = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Ground:
    """A layered ground: each layer's thickness (m, the last one's standing for the half-space)
    and shear velocity (m/s), Vp twice Vs."""

    thicknesses: tuple[float, ...]
    vs: tuple[float, ...]

    def mode(self, number: int) -> np.ndarray:
        """Mode `number`'s phase velocity at FREQUENCIES (m/s), NaN where it does not exist."""
        return _mode(self, number)


@cache
def _mode(ground: Ground, number: int) -> np.ndarray:
    velocities = np.full(FREQUENCIES.size, np.nan)
    within = (FREQUENCIES > 0.5) & (FREQUENCIES <= 110.0)
    curve = fwd_seismic_phase(
        list(ground.thicknesses), list(ground.vs), number, FREQUENCIES[within], 2.0
    )
    velocities[within] = np.asarray(curve.vs, dtype=float)
    return velocities


# The grounds, from soft soils to stiff ones: each soft over stiffer at depth (M0 a wide lobe at
# the low frequencies, thinning to its top layer's speed at the high ones); a stiffer layer within
# the soft ones (a velocity inversion); a soft layer on a stiff bed (a knee); a stiff bed deeper
# down; a stiff top layer over a soft one (M1 comes close to M0).
SOFT = Ground((2.0, 5.0, 10.0), (110.0, 200.0, 400.0))
NORMAL = Ground((3.0, 6.0, 10.0), (180.0, 320.0, 650.0))
MEDIUM = Ground((2.0, 6.0, 10.0), (220.0, 380.0, 800.0))
STIFF = Ground((3.0, 8.0, 10.0), (300.0, 500.0, 900.0))
INVERSION = Ground((2.0, 3.0, 5.0, 10.0), (170.0, 330.0, 170.0, 620.0))
KNEE = Ground((6.0, 10.0), (170.0, 700.0))
DEEP = Ground((4.0, 12.0, 10.0), (180.0, 260.0, 900.0))
STIFF_TOP = Ground((1.5, 6.0, 10.0), (380.0, 170.0, 600.0))


def ones(frequencies: np.ndarray) -> np.ndarray:
    return np.ones_like(frequencies)


def band(low: float, high: float, edge: float = 1.0) -> Amplitude:
    """1 from `low` to `high` Hz, fading over `edge` Hz on either side; 0 elsewhere."""

    def amplitude(frequencies: np.ndarray) -> np.ndarray:
        rise = np.clip((frequencies - low + edge) / edge, 0.0, 1.0)
        fall = np.clip((high + edge - frequencies) / edge, 0.0, 1.0)
        return np.minimum(rise, fall)

    return amplitude


@dataclass(frozen=True)
class Shot:
    """A synthetic record: its ground and how strongly each of its modes is excited (by number),
    its geometry, and what else it holds."""

    ground: Ground = NORMAL
    excited: tuple[tuple[int, Amplitude], ...] = ((0, ones),)
    source: float = 0.0  # m
    first: float = 6.0  # m, the first receiver
    receivers: int = 24
    spacing: float = SPACING
    noise: float = 0.08  # white, a share of the median trace's peak
    refraction: float = 0.0  # a straight arrival at 1500 m/s, spreading as 1/x
    other_source: float = 0.0  # a wave train from elsewhere, near 2 s, no moveout from the shot
    ringing: int | None = None  # a receiver ringing at 41 Hz all along, at half its peak
    noisy: tuple[int, ...] = ()  # receivers carrying noise as strong as the surface waves
    fmax: float = 100.0  # Hz, the image's top frequency
    vmax: float = 1_000.0  # m/s, the image's top velocity
    seed: int = 0

    def positions(self) -> np.ndarray:
        return self.first + self.spacing * np.arange(self.receivers)

    def offsets(self) -> np.ndarray:
        return np.abs(self.positions() - self.source)

    def acquisition(self) -> LinearAcquisition:
        return LinearAcquisition(
            source=Coordinate(x=self.source, y=0.0, z=0.0),
            receivers=tuple(Coordinate(x=float(x), y=0.0, z=0.0) for x in self.positions()),
        )

    def energy(self, number: int) -> np.ndarray:
        """How strongly mode `number` is excited at FREQUENCIES, with the source's spectrum (none
        where the ground has no such mode)."""
        exists = np.isfinite(self.ground.mode(number))
        for one, amplitude in self.excited:
            if one == number:
                return np.where(exists, amplitude(FREQUENCIES) * _source_spectrum(), 0.0)
        return np.zeros_like(FREQUENCIES)


def _source_spectrum() -> np.ndarray:
    """A broadband source: flat from 5 to 60 Hz, fading under 3 and over 80 Hz."""
    f = FREQUENCIES
    return (1 - np.exp(-((f / 4.0) ** 2))) * np.exp(-((f / 75.0) ** 4))


def traces(shot: Shot) -> np.ndarray:
    """`shot`'s traces, receivers by samples: its modes summed in the frequency domain, each
    spreading and a little damped; then what else the record holds, and its noise."""
    rng = np.random.default_rng(shot.seed)
    x = np.maximum(shot.offsets(), 0.5 * shot.spacing)[:, None]
    f = FREQUENCIES[None, :]
    source = _source_spectrum()[None, :] * np.exp(-2j * np.pi * f * 0.05)
    spectra = np.zeros((x.shape[0], FREQUENCIES.size), dtype=complex)
    for number, amplitude in shot.excited:
        velocity = shot.ground.mode(number)
        exists = np.isfinite(velocity)
        c = np.where(exists, velocity, 1e9)[None, :]
        wave = np.exp(-2j * np.pi * f * x / c) / np.sqrt(x)
        damping = np.exp(-np.pi * f * x / (80.0 * c))
        weight = np.where(exists, amplitude(FREQUENCIES), 0.0)[None, :]
        spectra += weight * source * wave * damping
    if shot.refraction:
        delay = 0.012 + x / 1_500.0
        spectra += shot.refraction * source * np.exp(-2j * np.pi * f * delay) / x
    if shot.other_source:
        spectra += shot.other_source * source * np.exp(-2j * np.pi * f * (1.95 + x / 4_000.0))
    out = np.fft.irfft(spectra, n=SAMPLES, axis=1)
    # Noise, a share of the median trace's peak: a trace by the shot does not set it.
    level = float(np.median(np.max(np.abs(out), axis=1))) or 1.0
    out = out + shot.noise * level * rng.standard_normal(out.shape)
    for receiver in shot.noisy:
        out[receiver] += level * rng.standard_normal(SAMPLES)
    if shot.ringing is not None:
        times = np.arange(SAMPLES) / SAMPLING
        peak = float(np.max(np.abs(out[shot.ringing])))
        out[shot.ringing] += 0.5 * peak * np.sin(2 * np.pi * 41.0 * times)
    return out


def stream(shot: Shot) -> Stream:
    return Stream(
        xt=traces(shot),
        ts=np.arange(SAMPLES) / SAMPLING,
        sampling_freq=SAMPLING,
        acquisition=shot.acquisition(),
    )


def image(shot: Shot) -> DispersionImage:
    """`shot`'s dispersion image, from 0 Hz and 1 m/s to the shot's ranges (PAC's preset: 100 Hz,
    1000 m/s)."""
    fs, vs, fv_map = phase_shift(
        traces(shot), SAMPLING, shot.offsets(), fmin=0.0, fmax=shot.fmax, vmin=1.0, vmax=shot.vmax
    )
    return DispersionImage(
        fv_map=fv_map, fs=fs, vs=vs, type=VelocityType.PHASE, acquisition=shot.acquisition()
    )


# The true M0 drawn: POINTS frequencies spaced evenly in log over the image's band. The image
# holds M0's energy at a point where the shot excites M0 (a twentieth of the source's peak at
# least, and half as strongly as its brightest other mode there at least) and the image's row,
# scaled as look draws it, reaches HELD within 4 % of M0's velocity (the median of five
# neighbouring points). Elsewhere, nothing to guess.
POINTS = 56
HELD = 0.4


def true_m0(shot: Shot, drawn: DispersionImage) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The ground's M0 over `drawn`'s band, under its top velocity: its frequencies (Hz), its
    velocities (m/s), and where `drawn` holds M0's energy."""
    velocity = shot.ground.mode(0)
    columns = np.searchsorted(FREQUENCIES, np.geomspace(1.5, 0.97 * shot.fmax, POINTS))
    fs, vs = FREQUENCIES[columns], velocity[columns]
    m0 = shot.energy(0)
    others = [shot.energy(number) for number, _ in shot.excited if number != 0]
    brightest = np.max(others, axis=0) if others else np.zeros_like(m0)
    excited = ((m0 >= 0.05) & (m0 >= 0.5 * brightest))[columns]
    within = np.isfinite(vs) & (vs < 0.98 * shot.vmax)
    fs, vs, excited = fs[within], vs[within], excited[within]
    fv = np.asarray(drawn.fv_map, dtype=float)
    low, high = fv.min(axis=1, keepdims=True), fv.max(axis=1, keepdims=True)
    rows = (fv - low) / (high - low + 1e-12)
    image_fs, image_vs = np.asarray(drawn.fs), np.asarray(drawn.vs)
    reached = np.array(
        [
            rows[int(np.argmin(np.abs(image_fs - f))), np.abs(image_vs - v) <= 0.04 * v].max()
            for f, v in zip(fs, vs, strict=True)
        ]
    )
    smoothed = np.array([np.median(reached[max(0, k - 2) : k + 3]) for k in range(reached.size)])
    return fs, vs, _steady(excited & (smoothed >= HELD))


def _steady(held: np.ndarray, shortest: int = 3) -> np.ndarray:
    """`held` with each run of fewer than `shortest` points, the shortest first, turned to its
    neighbours' state, so that a point or two does not flicker."""
    held = held.copy()
    while True:
        edges = np.flatnonzero(np.diff(held.astype(int))) + 1
        runs = list(zip(np.r_[0, edges], np.r_[edges, held.size], strict=True))
        short = [run for run in runs if run[1] - run[0] < shortest]
        if len(runs) < 2 or not short:
            return held
        start, end = min(short, key=lambda run: run[1] - run[0])
        held[start:end] = ~held[start:end]


@dataclass(frozen=True)
class Example:
    """A panel: its title, its shot, the lasso drawn on it (none: no lasso)."""

    title: str
    shot: Shot
    lasso: tuple[tuple[float, float], ...] | None = None


def _m1_brighter(frequencies: np.ndarray) -> np.ndarray:
    return np.clip((frequencies - 14.0) / 10.0, 0.0, 1.3)


def _weakened(frequencies: np.ndarray) -> np.ndarray:
    return 1 - 0.8 * band(30.0, 40.0)(frequencies)


def _blob(frequencies: np.ndarray) -> np.ndarray:
    return 1.4 * band(30.0, 40.0)(frequencies)


def _silenced(frequencies: np.ndarray) -> np.ndarray:
    return 1 - band(14.0, 22.0)(frequencies)


def _lobe_then_faint(frequencies: np.ndarray) -> np.ndarray:
    lobe = np.where(frequencies < 22.0, 1.0 - band(14.0, 22.0)(frequencies), 0.3)
    return np.asarray(lobe, dtype=float)


def _m1_past_the_gap(frequencies: np.ndarray) -> np.ndarray:
    return 1.4 * (frequencies >= 22.0)


def _m1_close(frequencies: np.ndarray) -> np.ndarray:
    return 1.2 * np.clip((frequencies - 18.0) / 6.0, 0.0, 1.0)


GRADES = ("Very clean", "Good", "Not good", "Worse")
# The images, a grade a row of four: grounds from soft to stiff, windows of 5 to 48 receivers 1 to
# 4 m apart, the images' bands and velocity grids PAC's preset's and others.
IMAGES = (
    Example("1. Clean", Shot(noise=0.03)),
    Example(
        "2. Clean, a long window",
        Shot(ground=SOFT, receivers=48, spacing=1.0, noise=0.03, fmax=50.0, vmax=600.0, seed=1),
    ),
    Example(
        "3. A small bump",
        Shot(
            ground=INVERSION, receivers=30, spacing=1.0, noise=0.03, fmax=80.0, vmax=800.0, seed=2
        ),
    ),
    Example(
        "4. A knee", Shot(ground=KNEE, receivers=20, spacing=2.0, noise=0.03, fmax=40.0, seed=3)
    ),
    Example(
        "5. A higher mode brighter",
        Shot(
            ground=STIFF,
            excited=((0, ones), (1, _m1_brighter)),
            receivers=32,
            fmax=80.0,
            vmax=1_200.0,
            seed=4,
        ),
    ),
    Example(
        "6. A gap, one mode",
        Shot(excited=((0, _silenced),), seed=5),
        lasso=(
            (3.0, 700.0),
            (10.0, 600.0),
            (15.0, 460.0),
            (20.0, 330.0),
            (30.0, 230.0),
            (60.0, 195.0),
            (90.0, 190.0),
            (90.0, 145.0),
            (60.0, 148.0),
            (30.0, 160.0),
            (20.0, 215.0),
            (15.0, 300.0),
            (10.0, 400.0),
            (3.0, 470.0),
        ),
    ),
    Example(
        "7. Noisy, still clear",
        Shot(ground=MEDIUM, spacing=2.0, noise=0.25, fmax=50.0, seed=6),
    ),
    Example(
        "8. Two modes close",
        Shot(
            ground=STIFF_TOP,
            excited=((0, ones), (1, _m1_close)),
            receivers=40,
            spacing=1.0,
            fmax=80.0,
            vmax=800.0,
            seed=7,
        ),
    ),
    Example(
        "9. A big bump",
        Shot(excited=((0, _weakened), (1, _blob)), receivers=32, spacing=1.0, fmax=80.0, seed=8),
    ),
    Example(
        "10. A gap, two modes",
        Shot(excited=((0, _lobe_then_faint), (1, _m1_past_the_gap)), seed=9),
    ),
    Example(
        "11. Stripes",
        Shot(
            ground=SOFT,
            spacing=1.0,
            refraction=4.0,
            noisy=(2, 7, 11, 16, 21),
            fmax=50.0,
            vmax=600.0,
            seed=10,
        ),
    ),
    Example("12. Aliases", Shot(spacing=4.0, receivers=12, seed=11)),
    Example("13. Smear", Shot(ground=MEDIUM, receivers=6, spacing=1.0, seed=12)),
    Example(
        "14. A weak ridge",
        Shot(ground=STIFF, receivers=12, spacing=2.0, noise=0.6, fmax=70.0, vmax=1_200.0, seed=13),
    ),
    Example("15. Beyond reach", Shot(ground=DEEP, receivers=8, seed=14)),
    Example(
        "16. No surface waves", Shot(excited=(), refraction=3.0, noise=0.3, vmax=2_000.0, seed=15)
    ),
)
CORRELATIONS = (
    Example("1. Clean", Shot(first=0.0, noise=0.005, seed=16)),
    Example("2. Good", Shot(ground=SOFT, first=0.0, spacing=1.0, noise=0.008, seed=17)),
    Example(
        "3. Noisy",
        Shot(ground=MEDIUM, first=0.0, receivers=16, spacing=2.0, noise=1.2, seed=18),
    ),
    Example(
        "4. Too fast for surface waves",
        Shot(first=0.0, excited=(), refraction=1.0, noise=0.0015, seed=19),
    ),
)
# The gathers: a shot before the line, its wavefield named; another source's train; a shot in
# the line's middle, the fan on both sides, a ringing receiver; a record drowned in noise. Each
# over its own ground and spread.
GATHER_TITLE = "1. A shot at 0 m"
GATHER = Shot(
    excited=((0, ones), (1, lambda f: 0.5 * ones(f))), receivers=48, refraction=0.6, seed=20
)
GATHERS = (
    (
        Shot(ground=MEDIUM, receivers=48, spacing=1.0, other_source=0.08, seed=21),
        "2. Another source's wave train",
        (38.0, 2.05, "another source", None),
    ),
    (
        Shot(ground=SOFT, source=41.25, receivers=48, ringing=40, seed=22),
        "3. A shot in the middle, a ringing trace",
        (50.0, 1.6, "a bad receiver", (66.0, 1.4)),
    ),
    (
        Shot(ground=STIFF, receivers=24, spacing=2.0, noise=1.0, seed=23),
        "4. A noisy record",
        (30.0, 1.2, "noise all along", None),
    ),
)


def make(out: Path) -> None:
    """The atlas's figures, made up anew, into `out`."""
    out.mkdir(parents=True, exist_ok=True)
    figures = {
        "gathers": _gathers(),
        "images": _images(),
        "correlations": _correlations_sheet(),
    }
    for name, figure in figures.items():
        drawn = io.BytesIO()
        figure.savefig(drawn, format="png")
        sheet = _quantized(Image.open(drawn).convert("RGB"))
        sheet.save(out / f"{name}.png", optimize=True)


def _quantized(sheet: Image.Image) -> Image.Image:
    """`sheet` in COLOURS colours, the true M0's green among them however few its pixels."""
    kept = [NO_ENERGY, NO_ENERGY_EDGE]
    palette = (sheet.quantize(colors=COLOURS - len(kept)).getpalette() or [])[
        : 3 * (COLOURS - len(kept))
    ]
    for colour in kept:
        palette.extend(ImageColor.getrgb(colour)[:3])
    target = Image.new("P", (1, 1))
    target.putpalette(palette)
    return sheet.quantize(palette=target, dither=Image.Dither.NONE)


def _gathers() -> Figure:
    """The gathers' sheet: a shot with its wavefield named, its surface waves' cone and a mute
    drawn; another source's wave train; a shot in the middle of the line with a ringing trace; a
    record drowned in noise."""
    figure = Figure(figsize=(12, 9), dpi=DPI, layout="constrained")
    grid = figure.add_gridspec(2, 3)
    top = figure.add_subplot(grid[0, :])
    gather = stream(GATHER)
    draw_stream(top, gather)
    slow, fast = 160.0, 600.0
    draw_lines(top, gather, MUTE, [slow, fast])
    for x, t, said in (
        (55.0, 55.0 / 220.0 + 0.2, "surface waves: slow, strong, dispersive"),
        (60.0, 0.035, "refractions: fast, straight"),
    ):
        _label(top, x, t, said)
    top.set_title(
        f"{GATHER_TITLE}: the surface waves' cone, {slow:.0f} to {fast:.0f} m/s, in blue; a "
        f"mute, {MUTE.vmin:g} to {MUTE.vmax:g} m/s, in red",
        fontsize=9,
    )
    for column, (shot, title, (x, t, said, to)) in enumerate(GATHERS):
        axes = figure.add_subplot(grid[1, column])
        draw_stream(axes, stream(shot))
        _label(axes, x, t, said, to)
        axes.set_title(title, fontsize=9)
    return figure


def _label(
    axes: Axes, x: float, t: float, said: str, to: tuple[float, float] | None = None
) -> None:
    """`said` at (`x` m, `t` s), an arrow to `to` when it names one trace."""
    axes.annotate(
        said,
        xy=to or (x, t),
        xytext=(x, t),
        fontsize=9,
        color="#b00020",
        ha="center",
        va="center",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2},
        arrowprops={"arrowstyle": "->", "color": "#b00020", "linewidth": 0.9} if to else None,
    )


def _images() -> Figure:
    """The images' sheet: a grade a row, very clean to worse, its four cases in it."""
    figure = Figure(figsize=(12.8, 11.2), dpi=DPI, layout="constrained")
    rows = figure.subfigures(len(GRADES), 1, squeeze=False)
    assert isinstance(rows, np.ndarray)
    for grade, row, start in zip(GRADES, rows[:, 0], range(0, len(IMAGES), 4), strict=True):
        assert isinstance(row, SubFigure)
        row.suptitle(grade, x=0.005, ha="left", fontsize=10, fontweight="bold")
        for axes, example in zip(row.subplots(1, 4), IMAGES[start : start + 4], strict=True):
            _image(axes, example)
    return figure


def _image(axes: Axes, example: Example) -> None:
    """A window's image as look draws it, the ground's true M0 its pick, its background as G2
    measures it."""
    drawn = image(example.shot)
    measures = {one.name: one.value for one in measure_image(drawn, ImageLimits()).measures}
    level = measures.get("background")
    said = f", background {level:.2f}" if isinstance(level, float) else ""
    with tempfile.TemporaryDirectory() as folder:  # no pick saved: the true M0 drawn instead
        draw_image(
            axes, drawn, Path(folder), f"{example.title}{said}", legend=False, lasso=example.lasso
        )
    fs, vs, held = true_m0(example.shot, drawn)
    for where, face, edge, size in (
        (held, "white", "#101010", 3.0),
        (~held, NO_ENERGY, NO_ENERGY_EDGE, 3.6),
    ):
        if where.any():
            axes.plot(
                fs[where],
                vs[where],
                "o",
                markersize=size,
                markerfacecolor=face,
                markeredgecolor=edge,
                markeredgewidth=0.4,
            )
    axes.title.set_fontsize(9)


def _correlations_sheet() -> Figure:
    """The correlations' sheet: virtual shot gathers, clean to too fast."""
    figure = Figure(figsize=(14, 3.2), dpi=DPI, layout="constrained")
    for index, example in enumerate(CORRELATIONS):
        axes = figure.add_subplot(1, len(CORRELATIONS), index + 1)
        draw_correlations(axes, stream(example.shot))
        axes.set_title(example.title, fontsize=9)
    return figure


def main(argv: Sequence[str] | None = None) -> None:
    """python -m paco.autonomous.atlas [<out>]."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) > 1:
        raise SystemExit(__doc__)
    make(Path(arguments[0]) if arguments else Path(str(prompts.ATLAS_FOLDER)))


if __name__ == "__main__":
    main()
