"""A sheet for each smoke line of the synthetic library, to look at before anything is built on it.

    uv run --no-sync python scripts/synthetic_sheet.py <folder>

writes one PNG per line of `smoke()` into <folder> (made if it does not exist). A sheet holds:

- a header: the line's family and kind, its geometry, its shots (how many, at receivers or between
  them), Q, the modes, the noise and the defects;
- the Vs section along the line (x against depth, Vs in colour) and its water table;
- the true mode 0 along the line, a pseudo-section of the windows' middles against frequency: mode 0
  under each window of W receivers (W = max(5, min(12, receivers // 4))), sliding by one;
- one gather: the first record that hears the line's traffic, else the first end shot's, each
  trace to its own peak, with every trace's true surface-wave window and the arrivals the shot
  holds drawn over it, and under it the same cut after the last of those arrivals, so that the
  body waves are big enough to see; a passive line has no shots, so it shows its virtual shot
  instead, the correlations of each receiver with the first (the passive tests' method: the record
  cut into segments, each whitened in the field's band, correlated and stacked, both sides added);
- the images of the first, middle and last windows as PAC builds them (`build_windows` on the
  line's run, written to a folder in ~/tmp): each the mean of its shots' phase-shift images (a
  passive line's: of its window's virtual shot), each frequency's row to its own peak, with the
  true mode 0 under the window dashed over it, and under it the mean image's peak at each frequency
  (a coherence, 0 to 1) against a shot's of noise alone, which says where it holds energy.

Body waves must show as separate arrivals, the surface waves inside their window, and the true mode
0 on each image's slowest ridge where it holds energy.
"""

import argparse
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sigpipe.algorithms.dispersion.phase_shift import phase_shift
from sigpipe.algorithms.forward.waveform.modal.passive import MODE_1_STRENGTH
from sigpipe.algorithms.forward.waveform.modal.paths import GRID
from sigpipe.algorithms.windowing.building import build_windows
from sigpipe.base.workspace import Folders
from sigpipe.dataio.profile import load_profile
from sigpipe.objects.ground import LateralChange, LineGround
from sigpipe.objects.modeling import PassiveField
from sigpipe.objects.window import Window, Windowing
from synthlines.config import LineFile
from synthlines.dataio.run import write_run
from synthlines.lines import Line, make_line

from paco.synthetic.library import drawn, library, smoke
from paco.workflow.images import SEGMENT_S, virtual_shot

FIGURE_INCHES = (19.0, 11.5)
DPI = 110
FONT_PT = 10.0
# A wiggle's peak reaches this many receiver spacings from its trace.
WIGGLE_SPACINGS = 1.0
# The gather is cut this much (and 0.05 s) after the last surface window ends; the early part of it
# this much (and 10 ms) after the last arrival.
LATE_SHARE = 1.3
EARLY_SHARE = 1.1
# An image's velocities: from this share of the slowest true mode 0 under its window to this share
# of the fastest (so that the higher modes above mode 0 show), and how many (on a log axis).
SLOWEST_SHARE = 0.7
FASTEST_SHARE = 2.0
VELOCITIES = 600
VELOCITY_TICKS = (50, 75, 100, 150, 200, 300, 400, 500, 700, 1_000, 1_500, 2_000, 3_000, 5_000)
# The frequencies the true mode 0 and the images are drawn at, in the band.
FREQUENCIES = 160
# The Vs section's columns along the line and rows down to 1.25 times its deepest interface.
SECTION_COLUMNS = 240
SECTION_ROWS = 200
SECTION_DEPTH_SHARE = 1.25
# A passive record's segments (s), and its virtual shot's lags, shown to this many times the time
# the slowest mode 0 takes to cross the line.
LAG_SHARE = 1.5
# The kinds of arrival: what their names start with, their colour and their name in the legend.
ARRIVALS = (
    ("direct_p", "tab:red", "direct P"),
    ("head_p_", "tab:orange", "head P"),
    ("head_s_", "tab:green", "head S"),
    ("reflection_", "tab:blue", "reflection"),
    ("air", "tab:purple", "air wave"),
)
WINDOW_COLOR = "deeppink"
MODE_0_COLOR = "dodgerblue"
WATER_COLOR = "tab:cyan"
# The images' windows: the first, the middle and the last, by these names.
WINDOW_NAMES = ("first", "middle", "last")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Draw a sheet for each smoke line of the synthetic library: its Vs section, "
        "its true mode 0 along it, a gather with its truth, and three windows' images with the "
        "true mode 0."
    )
    parser.add_argument("folder", type=Path, help="where the PNGs are written (made if missing)")
    folder: Path = parser.parse_args().folder.expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    scratch = Path.home() / "tmp"
    scratch.mkdir(exist_ok=True)
    everything = library()
    files = smoke()
    started = time.perf_counter()
    for number, file in enumerate(files, start=1):
        begun = time.perf_counter()
        profiles = Path(tempfile.mkdtemp(prefix="synthetic_sheet_", dir=scratch))
        try:
            sheet = draw_sheet(
                make_line(file), everything.index(file), number, len(files), profiles
            )
        finally:
            shutil.rmtree(profiles)
        ground = drawn(file)
        path = folder / f"{number:02d}_{file.mode}_{ground.family.value}_{ground.change.value}.png"
        sheet.savefig(path, dpi=DPI)
        print(f"{path} ({time.perf_counter() - begun:.1f} s)")
    print(f"{time.perf_counter() - started:.1f} s in all")


def window_length(file: LineFile) -> int:
    """The receivers of a sheet's windows: a quarter of the line's, from 5 to 12."""
    return max(5, min(12, file.receivers.count // 4))


def band_of(file: LineFile) -> tuple[float, float]:
    """The band a line holds: its wavelet's, a passive line's field's."""
    if file.mode == "passive":
        field = file.field or PassiveField()
        return (field.min_frequency, field.max_frequency)
    return (file.source.wavelet.min_frequency, file.source.wavelet.max_frequency)


def draw_sheet(line: Line, library_index: int, number: int, of: int, scratch: Path) -> Figure:
    """The sheet of `line`, the `number`th of `of` smoke lines and the `library_index`th of the
    library; its run is written under `scratch`, for its windows."""
    file = line.file
    fig = Figure(figsize=FIGURE_INCHES, dpi=DPI)
    rows = fig.add_gridspec(
        2, 1, height_ratios=(1, 1.5), left=0.04, right=0.97, top=0.87, bottom=0.055, hspace=0.3
    )
    top = rows[0].subgridspec(1, 2, wspace=0.2)
    bottom = rows[1].subgridspec(1, 4, width_ratios=(1.2, 1, 1, 1), wspace=0.3)
    band = band_of(file)
    low, high = max(band[0], float(GRID[0])), min(band[1], float(GRID[-1]))
    frequencies = np.linspace(low, high, FREQUENCIES)
    w = window_length(file)
    windows = chosen_windows(line, w, scratch)

    draw_section(fig, fig.add_subplot(top[0]), line)
    draw_mode_0_section(fig, fig.add_subplot(top[1]), line, w, frequencies, windows)
    first_x, last_x = float(line.receiver_positions[0]), float(line.receiver_positions[-1])
    record = gathered(line)
    if file.mode != "passive":
        gather_grid = bottom[0].subgridspec(2, 1, height_ratios=(5, 3), hspace=0.14)
        full_ax = fig.add_subplot(gather_grid[0])
        early_ax = fig.add_subplot(gather_grid[1], sharex=full_ax)
        draw_shot_gather(full_ax, early_ax, line, record)
    else:
        mode_0 = line.truth.mode_0_under(first_x, last_x, frequencies)
        sampling_frequency = file.record.sampling_frequency
        draw_virtual_shot(
            fig.add_subplot(bottom[0]),
            virtual_shot(
                line.records[record].amplitudes, sampling_frequency, band, SEGMENT_S, "linear"
            ),
            line.receiver_positions - first_x,
            file,
            min(SEGMENT_S, LAG_SHARE * (last_x - first_x) / float(np.nanmin(mode_0))),
        )
    slots = [bottom[i] for i in range(1, 4)]
    for slot, window, name in zip(slots, windows, WINDOW_NAMES, strict=True):
        image_grid = slot.subgridspec(2, 1, height_ratios=(6, 1), hspace=0.08)
        image_ax = fig.add_subplot(image_grid[0])
        peak_ax = fig.add_subplot(image_grid[1], sharex=image_ax)
        draw_window_image(image_ax, peak_ax, line, window, name, (low, high), frequencies)
    for ax in fig.axes:
        ax.tick_params(labelsize=FONT_PT - 1)
    title = f"Smoke line {number} of {of} (library line {library_index})"
    headline, *details = describe(line, title)
    fig.text(0.01, 0.988, headline, fontsize=FONT_PT + 3, weight="bold", va="top")
    fig.text(0.01, 0.958, "\n".join(details), fontsize=FONT_PT, va="top", linespacing=1.55)
    return fig


def chosen_windows(line: Line, w: int, scratch: Path) -> list[Window]:
    """The first, middle and last windows of `w` receivers that PAC builds on the line's profile,
    written under `scratch` (its records' names are the line's)."""
    write_run(line, scratch / "input" / "line")
    folders = Folders(input_dir=scratch / "input", output_dir=scratch / "output", workers=1)
    windows = build_windows(load_profile("line", folders), Windowing(length=w))
    if not windows:
        raise ValueError(f"No window of {w} receivers has a shot on {line.file}")
    return [windows[0], windows[len(windows) // 2], windows[-1]]


def gathered(line: Line) -> str:
    """The record a sheet draws: the first that hears the line's traffic, or else the first (the
    first end shot's, or the passive line's only one)."""
    return min(line.truth.traffic, default=next(iter(line.records)))


def describe(line: Line, name: str) -> list[str]:
    """What the line holds, as lines of text: the first `name` and its ground, then its geometry,
    its content, its noise and defects."""
    file, source_positions = line.file, line.truth.source_positions
    content_of, noise_of, wavelet = file.source.content, file.noise, file.source.wavelet
    ground, truth_ground = drawn(file), line.truth.ground
    assert isinstance(truth_ground, LineGround)  # a library line's ground is drawn along it
    where = {
        LateralChange.NONE: "no lateral change",
        LateralChange.VARYING: "varying along the line",
        LateralChange.FAULT: f"varying, a fault at x = {truth_ground.change_start:.0f} m",
        LateralChange.CHANNEL: (
            f"varying, a channel from x = {truth_ground.change_start:.0f} to "
            f"{truth_ground.change_end:.0f} m"
        ),
    }[ground.change]
    table = ground.water_table_depth
    water = "dry" if table is None else f"water table {table:g} m down"
    headline = f"{name}: {file.mode}, {ground.family.value} ground, {where}, {water}"
    geometry = (
        f"{file.receivers.count} receivers every {file.receivers.spacing:g} m "
        f"({line.receiver_positions[-1]:g} m), {file.record.sampling_frequency:g} Hz, "
        f"{file.record.duration:g} s"
    )
    if file.mode != "passive":
        placed = "between receivers" if file.shots.between else "at receivers"
        every = "" if file.shots.every is None else f", every {file.shots.every} receivers"
        geometry += (
            f"; {len(source_positions)} shots {placed}{every}, from x = "
            f"{min(source_positions.values()):g} to {max(source_positions.values()):g} m "
            f"(the gather's: x = {source_positions[gathered(line)]:g} m); windows of "
            f"{window_length(file)} receivers"
        )
        content = (
            f"Q {content_of.quality_factor:g}; modes {modes(file)}; wavelet "
            f"{wavelet.min_frequency:g} to {wavelet.max_frequency:g} Hz; "
            f"direct P {strength(content_of.direct_p_wave)}, head waves "
            f"{strength(content_of.head_waves)}, reflections "
            f"{strength(content_of.reflections)}, air wave {strength(content_of.air_wave)}"
        )
    else:
        field = file.field or PassiveField()
        geometry += (
            f"; virtual shot: {SEGMENT_S:g} s segments whitened in {field.min_frequency:g} to "
            f"{field.max_frequency:g} Hz, each receiver correlated with the first, stacked, both "
            "sides added"
        )
        geometry += f"; windows of {window_length(file)} receivers"
        content = (
            f"Q {content_of.quality_factor:g}; mode 0 and mode 1 ({MODE_1_STRENGTH:g} of mode "
            "0's at every source); "
            f"{field.source_count} noise sources "
            f"{field.min_distance:g} to {field.max_distance:g} m away, over "
            f"{field.azimuth_spread_degrees:g} degrees around {field.azimuth_degrees:g} (0: beyond "
            "the end of the line)"
        )
    low, high = noise_of.min_frequency, noise_of.max_frequency
    noise = f"noise {noise_of.snr_db:g} dB under the signal, " + (
        "white" if low is None or high is None else f"in {low:g} to {high:g} Hz"
    )
    heard = ", ".join(sorted(line.truth.traffic))
    traffic = (
        "no traffic"
        if noise_of.traffic_strength == 0
        else f"traffic {noise_of.traffic_strength:g} (heard in {heard})"
    )
    bad = (
        ", ".join(
            f"{kind} at x = {line.receiver_positions[receiver]:g} m"
            for kind, receiver in noise_of.bad_traces
        )
        or "none"
    )
    defects = (
        f"{noise}; {noise_of.burst_count} bursts, {noise_of.spike_count} spikes; {traffic}; "
        f"bad traces: {bad}; trigger error {trigger(file)}"
    )
    return [headline, geometry, content, defects]


def modes(file: LineFile) -> str:
    """The modes a shot excites, each with its strength and band (mode 0's is all of the grid's)."""
    return ", ".join(
        f"M{excited.mode}"
        if excited.mode == 0
        else (
            f"M{excited.mode} {excited.strength:g} in {excited.min_frequency:g} to "
            f"{excited.max_frequency:g} Hz"
        )
        for excited in file.source.content.mode_excitations
    )


def strength(level: float) -> str:
    return "none" if level == 0 else f"{level:g}"


def trigger(file: LineFile) -> str:
    least, most = file.noise.min_trigger_error, file.noise.max_trigger_error
    if most == 0:
        return "none"
    if least == most:
        return f"{least * 1e3:g} ms (constant)"
    return f"{least * 1e3:g} to {most * 1e3:g} ms (varying)"


def draw_section(fig: Figure, ax: Axes, line: Line) -> None:
    """Vs along the line, x against depth (to 1.25 times its deepest interface), and its water
    table."""
    positions = np.linspace(0.0, float(line.receiver_positions[-1]), SECTION_COLUMNS)
    grounds = [line.truth.column_at(float(position)) for position in positions]
    bottom = SECTION_DEPTH_SHARE * max(sum(ground.thicknesses[:-1].tolist()) for ground in grounds)
    depths = np.linspace(0.0, bottom, SECTION_ROWS)
    shear_velocities = np.empty((depths.size, positions.size))
    for column, ground in enumerate(grounds):
        layer = np.searchsorted(np.cumsum(ground.thicknesses[:-1]), depths, side="right")
        shear_velocities[:, column] = ground.shear_velocities[layer]
    mesh = ax.pcolormesh(positions, depths, shear_velocities, cmap="viridis_r", shading="nearest")
    fig.colorbar(mesh, ax=ax, pad=0.01, fraction=0.035).set_label("Vs [m/s]", fontsize=FONT_PT)
    water = drawn(line.file).water_table_depth
    if water is not None:
        ax.axhline(water, color=WATER_COLOR, linestyle="--", linewidth=1.3)
        ax.text(
            0.99,
            water,
            "water table",
            color=WATER_COLOR,
            fontsize=FONT_PT - 1,
            ha="right",
            va="bottom",
            transform=ax.get_yaxis_transform(),
        )
    ax.set_ylim(bottom, 0)
    ax.set_xlabel("x [m]", fontsize=FONT_PT)
    ax.set_ylabel("Depth [m]", fontsize=FONT_PT)
    ax.set_title("Vs along the line", fontsize=FONT_PT + 1)


def draw_mode_0_section(
    fig: Figure,
    ax: Axes,
    line: Line,
    w: int,
    frequencies: np.ndarray,
    windows: list[Window],
) -> None:
    """The true mode 0 under each window of `w` receivers sliding by one, its middle against
    frequency, and the middles of the windows imaged."""
    x = line.receiver_positions
    middles = (x[: x.size - w + 1] + x[w - 1 :]) / 2
    mode_0 = np.array(
        [
            line.truth.mode_0_under(float(x[i]), float(x[i + w - 1]), frequencies)
            for i in range(x.size - w + 1)
        ]
    )
    mesh = ax.pcolormesh(middles, frequencies, mode_0.T, cmap="viridis_r", shading="nearest")
    fig.colorbar(mesh, ax=ax, pad=0.01, fraction=0.035).set_label(
        "true mode 0 [m/s]", fontsize=FONT_PT
    )
    for window, name in zip(windows, WINDOW_NAMES, strict=True):
        ax.axvline(window.xmid, color="white", linestyle=":", linewidth=1.2)
        ax.text(
            window.xmid,
            0.98,
            name,
            color="white",
            fontsize=FONT_PT - 2,
            ha="center",
            va="top",
            transform=ax.get_xaxis_transform(),
            bbox={"facecolor": "black", "alpha": 0.55, "edgecolor": "none", "pad": 1.5},
        )
    ax.set_xlim(float(x[0]), float(x[-1]))
    ax.set_xlabel(f"Middle of the window of {w} receivers [m]", fontsize=FONT_PT)
    ax.set_ylabel("Frequency [Hz]", fontsize=FONT_PT)
    ax.set_title("True mode 0 along the line", fontsize=FONT_PT + 1)


def draw_shot_gather(full_ax: Axes, early_ax: Axes, line: Line, record: str) -> None:
    """The traces of `record` with each trace's true surface-wave window and the arrivals the shot
    holds: the gather cut a little after its last window ends, and again after its last arrival."""
    truth, x = line.truth, line.receiver_positions
    duration, sampling_frequency = line.file.record.duration, line.file.record.sampling_frequency
    spacing = line.file.receivers.spacing
    window = truth.surface_window(record)
    arrivals: list[tuple[str, str, np.ndarray]] = []  # (legend name, colour, onsets)
    for name, onset in truth.arrivals(record).items():  # the arrivals the record holds
        _, color, label = next(kind for kind in ARRIVALS if name.startswith(kind[0]))
        if np.isfinite(onset).any():  # a head wave past no receiver's critical distance is not
            arrivals.append((label, color, onset))
    full_end = min(duration, LATE_SHARE * float(np.nanmax(window[:, 1])) + 0.05)
    last = max((float(np.nanmax(onset)) for _, _, onset in arrivals), default=full_end)
    early_end = min(full_end, EARLY_SHARE * last + 0.01)
    for ax, end in ((full_ax, full_end), (early_ax, early_end)):
        t = np.arange(round(end * sampling_frequency)) / sampling_frequency
        wiggles(ax, x, t, line.records[record].amplitudes[:, : t.size])
        legend = ax is full_ax
        for edge, name in enumerate(("surface-wave window", None)):
            ax.plot(
                x,
                window[:, edge],
                color=WINDOW_COLOR,
                linestyle="--",
                linewidth=1.3,
                label=name if legend else None,
            )
        shown: set[str] = set()
        for label, color, onset in arrivals:
            ax.plot(
                x,
                onset,
                color=color,
                linewidth=0.8,
                alpha=0.8,
                marker="o",
                markersize=1.8,
                markeredgewidth=0,
                label=label if legend and label not in shown else None,
            )
            shown.add(label)
        ax.set_ylim(end, 0)
        ax.set_ylabel("Time [s]", fontsize=FONT_PT)
    full_ax.set_xlim(x[0] - 1.5 * spacing, x[-1] + 1.5 * spacing)
    full_ax.tick_params(labelbottom=False)
    full_ax.set_title(
        f"Shot gather, each trace to its own peak (the record lasts {duration:g} s)",
        fontsize=FONT_PT + 1,
    )
    full_ax.legend(fontsize=FONT_PT - 2, loc="lower right", framealpha=0.9)
    early_ax.set_title(
        "The same to the last arrival, each trace to its own peak there", fontsize=FONT_PT
    )
    early_ax.set_xlabel(
        f"Receiver x [m] (the shot at x = {truth.source_positions[record]:g} m, "
        f"{truth.shot_time(record) * 1e3:.1f} ms into the record)",
        fontsize=FONT_PT,
    )


def draw_virtual_shot(
    ax: Axes, correlations: np.ndarray, offsets: np.ndarray, file: LineFile, lag_s: float
) -> None:
    """The correlations of every receiver with the first, to the lag `lag_s`."""
    lags = np.arange(correlations.shape[1]) / file.record.sampling_frequency
    shown = lags <= lag_s
    wiggles(ax, offsets, lags[shown], correlations[:, shown])
    ax.set_ylim(lag_s, 0)
    spacing = file.receivers.spacing
    ax.set_xlim(offsets[0] - 1.5 * spacing, offsets[-1] + 1.5 * spacing)
    ax.set_xlabel("Distance from the first receiver [m]", fontsize=FONT_PT)
    ax.set_ylabel("Lag [s]", fontsize=FONT_PT)
    ax.set_title(
        "Virtual shot at the first receiver, each trace to its own peak", fontsize=FONT_PT + 1
    )


def wiggles(ax: Axes, x: np.ndarray, t: np.ndarray, traces: np.ndarray) -> None:
    """`traces` (receivers, times) as wiggles at `x`, each to its own peak, its positive part
    filled."""
    spacing = float(np.median(np.diff(x)))
    peaks = np.abs(traces).max(axis=1)
    for xi, trace, peak in zip(x, traces, peaks, strict=True):
        curve = xi + WIGGLE_SPACINGS * spacing * trace / (peak if peak > 0 else 1.0)
        ax.plot(curve, t, color="black", linewidth=0.5)
        ax.fill_betweenx(t, xi, curve, where=curve > xi, color="black", linewidth=0)


def draw_window_image(
    ax: Axes,
    peak_ax: Axes,
    line: Line,
    window: Window,
    name: str,
    band: tuple[float, float],
    frequencies: np.ndarray,
) -> None:
    """The mean of the phase-shift images of `window`'s shots over `band` (a passive line's: of its
    window's virtual shot), each frequency to its own peak, with the true mode 0 under the window
    over it, and under it the mean image's peak at each frequency."""
    passive = line.file.mode == "passive"
    sampling_frequency = line.file.record.sampling_frequency
    receivers = np.array(window.receiver_indices)
    x = line.receiver_positions[receivers]
    mode_0 = line.truth.mode_0_under(float(x[0]), float(x[-1]), frequencies)
    images: list[np.ndarray] = []
    fs = vs = np.empty(0)
    traces = 0
    for name, acquisition in zip(window.records, window.acquisitions, strict=True):
        xt = line.records[name].amplitudes[receivers]
        if not passive:
            offsets = np.abs(x - acquisition.source.x)
        else:
            xt = virtual_shot(xt, sampling_frequency, band, SEGMENT_S, "linear")
            offsets = x - x[0]
        keep = offsets > 0  # a trace at the source (offset 0) holds no wave to shift
        traces = int(keep.sum())
        fs, vs, image = phase_shift(
            xt[keep],
            sampling_frequency,
            offsets[keep],
            fmin=band[0],
            fmax=band[1],
            vmin=SLOWEST_SHARE * float(np.nanmin(mode_0)),
            vmax=FASTEST_SHARE * float(np.nanmax(mode_0)),
            nv=VELOCITIES,
        )
        images.append(image)
    image = np.mean(images, axis=0)
    rows = image - image.min(axis=1, keepdims=True)
    rows /= image.max(axis=1, keepdims=True) - image.min(axis=1, keepdims=True) + 1e-12
    ax.pcolormesh(fs, vs, rows.T, cmap="gist_stern_r", shading="auto", vmin=0.0, vmax=1.0)
    ax.plot(
        frequencies, mode_0, color=MODE_0_COLOR, linestyle="--", linewidth=1.2, label="true mode 0"
    )
    ax.set_yscale("log")
    ticks = [v for v in VELOCITY_TICKS if vs[0] <= v <= vs[-1]]
    ax.set_yticks(ticks, [f"{v}" for v in ticks])
    ax.minorticks_off()
    ax.set_ylim(vs[0], vs[-1])
    ax.set_xlim(fs[0], fs[-1])
    ax.set_ylabel("Phase velocity [m/s], log scale", fontsize=FONT_PT)
    shots = "virtual shot" if passive else f"{len(images)} shots"
    ax.set_title(f"The {name} window, x = {x[0]:g} to {x[-1]:g} m ({shots})", fontsize=FONT_PT + 1)
    ax.legend(fontsize=FONT_PT - 2, loc="upper right", framealpha=0.9)
    ax.tick_params(labelbottom=False)
    peak_ax.plot(fs, image.max(axis=1), color="black", linewidth=1.0, label="peak")
    peak_ax.axhline(
        2 / np.sqrt(max(traces, 1)), color="gray", linestyle=":", linewidth=1.2, label="noise"
    )
    peak_ax.set_ylim(0.0, 1.0)
    peak_ax.set_yticks((0.0, 0.5, 1.0))
    peak_ax.set_xlabel("Frequency [Hz]", fontsize=FONT_PT)
    peak_ax.legend(fontsize=FONT_PT - 3, loc="upper right", ncols=2, framealpha=0.9)
    peak_ax.grid(True, linestyle=":", linewidth=0.6)


if __name__ == "__main__":
    main()
