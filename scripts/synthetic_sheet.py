"""A sheet for each smoke profile of the synthetic library, or for each library profile modeled, to
look at before anything is built on it.

    uv run --no-sync python scripts/synthetic_sheet.py <folder> [--workers W] [--modeled FOLDER]

models each profile of `smoke()` (SPECFEM2D, minutes a profile on W cores; sigpipe caches its runs)
in a scratch folder under ~/tmp, removed once its sheet is drawn, and writes one PNG per profile
into <folder> (made if it does not exist); with --modeled, it models nothing and draws each library
profile modeled in FOLDER instead (modeled_profiles: its library_NNN/records, as PAC's data/modeling
holds them). A sheet holds:

- a header: the profile's family and kind, its geometry, its shots (how many, at receivers or
  between them), Q, SPECFEM2D's geometry and source, the noise and the defects;
- the Vs section along the profile (x against depth, Vs in colour);
- the true mode 0 along the profile, a pseudo-section of the windows' middles against frequency:
  mode 0 under each window of W receivers (W = max(5, min(12, receivers // 4))), sliding by one;
- one gather: the first end shot's record, each trace to its own peak, to a little after the
  slowest true mode 0 has crossed the profile from the shot;
- the images of the first, middle and last windows as PAC builds them (`build_windows` on the
  profile): each the mean of its shots' phase-shift images, each frequency's row to its own
  peak, with the true mode 0 under the window dashed over it, and under it the mean image's peak at
  each frequency (a coherence, 0 to 1) against a shot's of noise alone, which says where it holds
  energy.

The true mode 0 must lie on each image's slowest ridge where it holds energy.
"""

import argparse
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sigpipe.algorithms.acquisition.windowing import build_windows
from sigpipe.algorithms.dispersion.imaging.phase_shift import phase_shift
from sigpipe.applications.profile.modeling import ChangingGround, DrawnShot
from sigpipe.figures.style import INCHES_PER_M
from sigpipe.objects.acquisition.window import Window, Windowing
from sigpipe.objects.grounds.ground import LateralChange

from paco.synthetic.families import GRID_FREQUENCIES_HZ
from paco.synthetic.library import (
    ProfileSpec,
    describe,
    library,
    sheet_window_receiver_count,
    smoke,
)
from paco.synthetic.profiles import (
    SyntheticProfile,
    model_synthetic_profile,
    read_synthetic_profile,
    source_band_hz,
)

# A library profile modeled, as its folder is named (library_NNN; its clean twin library_NNN_clean).
MODELED_PROFILE = re.compile(r"library_(\d+)")
FIGURE_SIZE_M = (0.48, 0.29)
DPI = 110
FONT_SIZE = 10.0
# A wiggle's peak reaches this many receiver spacings from its trace.
WIGGLE_SPACINGS = 1.0
# The gather is cut this many times (and 0.05 s) after the slowest true mode 0 has crossed the
# profile.
LATE_FACTOR = 1.3
# An image's velocities: from this many times the slowest true mode 0 under its window to this many
# times the fastest (so that the higher modes above mode 0 show), and how many (on a log axis).
SLOWEST_FACTOR = 0.7
FASTEST_FACTOR = 2.0
VELOCITY_COUNT = 600
VELOCITY_TICKS_M_PER_S = (
    50, 75, 100, 150, 200, 300, 400, 500, 700, 1_000, 1_500, 2_000, 3_000, 5_000
)  # fmt: skip
# How many frequencies the true mode 0 and the images are drawn at, in the band.
FREQUENCY_COUNT = 160
# The Vs section's columns along the profile and rows down to 1.25 times its deepest interface.
SECTION_COLUMNS = 240
SECTION_ROWS = 200
SECTION_DEPTH_FACTOR = 1.25
MODE_0_COLOR = "dodgerblue"
# The images' windows: the first, the middle and the last, by these names.
WINDOW_NAMES = ("first", "middle", "last")
# Two trigger errors (s) this close are one: far over the floats' rounding, far under the 0.1 ms
# the library draws them to.
TRIGGER_MARGIN_S = 1e-6


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Draw a sheet for each smoke profile of the synthetic library: its Vs section, "
        "its true mode 0 along it, a gather, and three windows' images with the true mode 0."
    )
    parser.add_argument("folder", type=Path, help="where the PNGs are written (made if missing)")
    parser.add_argument("--workers", type=int, default=os.process_cpu_count() or 1)
    parser.add_argument(
        "--modeled",
        type=Path,
        help="draw the library profiles modeled in this folder, modeling nothing",
    )
    args = parser.parse_args()
    folder: Path = args.folder.expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    everything = library()
    if args.modeled is not None:
        modeled = modeled_profiles(args.modeled.expanduser())
        for number, (index, records) in enumerate(modeled, start=1):
            title = f"Profile {number} of {len(modeled)} modeled with SPECFEM2D (library profile {index})"
            path = folder / f"library_{index:03d}.png"
            draw_sheet(read_synthetic_profile(records), everything[index], title).savefig(
                path, dpi=DPI
            )
            print(path)
        return
    scratch = Path.home() / "tmp"
    scratch.mkdir(exist_ok=True)
    specs = smoke()
    started_s = time.perf_counter()
    for number, spec in enumerate(specs, start=1):
        begun_s = time.perf_counter()
        profiles = Path(tempfile.mkdtemp(prefix="synthetic_sheet_", dir=scratch))
        try:
            model_synthetic_profile(describe(spec), profiles / "profile", args.workers)
            profile = read_synthetic_profile(profiles / "profile")
            title = (
                f"Smoke profile {number} of {len(specs)} (library profile {everything.index(spec)})"
            )
            sheet = draw_sheet(profile, spec, title)
        finally:
            shutil.rmtree(profiles)
        path = folder / f"{number:02d}_{spec.family.value}_{spec.change.value}.png"
        sheet.savefig(path, dpi=DPI)
        print(f"{path} ({time.perf_counter() - begun_s:.1f} s)")
    print(f"{time.perf_counter() - started_s:.1f} s in all")


def modeled_profiles(folder: Path) -> list[tuple[int, Path]]:
    """The library profiles modeled in `folder`, by their index in the library: each one's index and
    its records' folder (library_NNN/records); their clean twins and other folders left out."""
    modeled = []
    for path in folder.iterdir():
        named = MODELED_PROFILE.fullmatch(path.name)
        if named is not None and (path / "records").is_dir():
            modeled.append((int(named[1]), path / "records"))
    return sorted(modeled)


def draw_sheet(profile: SyntheticProfile, spec: ProfileSpec, title: str) -> Figure:
    """The sheet of `profile`, modeled as `spec` says, under `title`."""
    fig = Figure(
        figsize=(FIGURE_SIZE_M[0] * INCHES_PER_M, FIGURE_SIZE_M[1] * INCHES_PER_M), dpi=DPI
    )
    rows = fig.add_gridspec(
        2, 1, height_ratios=(1, 1.5), left=0.04, right=0.97, top=0.87, bottom=0.055, hspace=0.3
    )
    top = rows[0].subgridspec(1, 2, wspace=0.2)
    bottom = rows[1].subgridspec(1, 4, width_ratios=(1.2, 1, 1, 1), wspace=0.3)
    band_hz = source_band_hz(profile.description)
    low_hz, high_hz = (
        max(band_hz[0], float(GRID_FREQUENCIES_HZ[0])),
        min(band_hz[1], float(GRID_FREQUENCIES_HZ[-1])),
    )
    frequencies_hz = np.linspace(low_hz, high_hz, FREQUENCY_COUNT)
    window_receiver_count = sheet_window_receiver_count(spec.receiver_count)
    windows = chosen_windows(profile, window_receiver_count)

    draw_section(fig, fig.add_subplot(top[0]), profile)
    draw_mode_0_section(
        fig, fig.add_subplot(top[1]), profile, window_receiver_count, frequencies_hz, windows
    )
    draw_shot_gather(fig.add_subplot(bottom[0]), profile, profile.drew.shots[0], frequencies_hz)
    slots = [bottom[i] for i in range(1, 4)]
    for slot, window, name in zip(slots, windows, WINDOW_NAMES, strict=True):
        image_grid = slot.subgridspec(2, 1, height_ratios=(6, 1), hspace=0.08)
        image_ax = fig.add_subplot(image_grid[0])
        peak_ax = fig.add_subplot(image_grid[1], sharex=image_ax)
        draw_window_image(
            image_ax, peak_ax, profile, window, name, (low_hz, high_hz), frequencies_hz
        )
    for ax in fig.axes:
        ax.tick_params(labelsize=FONT_SIZE - 1)
    headline, *details = describe_profile(profile, spec, title, window_receiver_count)
    fig.text(0.01, 0.988, headline, fontsize=FONT_SIZE + 3, weight="bold", va="top")
    fig.text(0.01, 0.958, "\n".join(details), fontsize=FONT_SIZE, va="top", linespacing=1.55)
    return fig


def chosen_windows(profile: SyntheticProfile, window_receiver_count: int) -> list[Window]:
    """The first, middle and last windows of `window_receiver_count` receivers that PAC builds on
    the profile."""
    windows = build_windows(profile.profile, Windowing(receiver_count=window_receiver_count))
    if not windows:
        raise ValueError(
            f"No window of {window_receiver_count} receivers has a shot on the profile"
        )
    return [windows[0], windows[len(windows) // 2], windows[-1]]


def describe_profile(
    profile: SyntheticProfile, spec: ProfileSpec, name: str, window_receiver_count: int
) -> list[str]:
    """What the profile holds, as lines of text: the first `name` and its ground, then its geometry,
    its content, its noise and defects."""
    description, noise, shots = profile.description, profile.description.noise, profile.drew.shots
    ground = description.ground
    assert isinstance(ground, ChangingGround)  # a library profile's ground is drawn along it
    where = {
        LateralChange.NONE: "no lateral change",
        LateralChange.VARYING: "varying along the profile",
        LateralChange.FAULT: f"varying, a fault at x = {ground.ground.change_start_m:.0f} m",
        LateralChange.CHANNEL: (
            f"varying, a channel from x = {ground.ground.change_start_m:.0f} to "
            f"{ground.ground.change_end_m:.0f} m"
        ),
    }[spec.change]
    headline = f"{name}: {spec.family.value} ground, {where}"
    placed = "between receivers" if spec.shots.between else "at receivers"
    geometry = (
        f"{spec.receiver_count} receivers every {spec.spacing_m:g} m "
        f"({profile.receiver_positions_m[-1]:g} m), {description.record.sampling_frequency_hz:g} Hz, "
        f"{description.record.duration_s:g} s; {len(shots)} shots {placed}, every "
        f"{spec.shots.every} receivers, from x = {min(s.position_m for s in shots):g} to "
        f"{max(s.position_m for s in shots):g} m (the gather's: x = {shots[0].position_m:g} m); "
        f"windows of {window_receiver_count} receivers"
    )
    low_band_hz, high_band_hz = source_band_hz(description)
    content = (
        f"Q {description.quality_factor:g}; SPECFEM2D {description.specfem2d.geometry}, "
        f"{description.specfem2d.source_type} source; wavelet {low_band_hz:g} to {high_band_hz:g} Hz"
    )
    low_hz, high_hz = noise.min_frequency_hz, noise.max_frequency_hz
    noise_band = (
        "white" if low_hz is None or high_hz is None else f"in {low_hz:g} to {high_hz:g} Hz"
    )
    bad = (
        ", ".join(
            f"{kind} at x = {profile.receiver_positions_m[receiver]:g} m"
            for kind, receiver in noise.bad_traces
        )
        or "none"
    )
    defects = (
        f"noise {noise.snr_db:g} dB under the signal, {noise_band}; {noise.burst_count} bursts, "
        f"{noise.spike_count} spikes; bad traces: {bad}; trigger error {trigger(spec)}"
    )
    return [headline, geometry, content, defects]


def trigger(spec: ProfileSpec) -> str:
    least_s, most_s = spec.noise.min_trigger_error_s, spec.noise.max_trigger_error_s
    if most_s <= 0:
        return "none"
    if most_s - least_s <= TRIGGER_MARGIN_S:
        return f"{least_s * 1e3:g} ms (constant)"
    return f"{least_s * 1e3:g} to {most_s * 1e3:g} ms (varying)"


def draw_section(fig: Figure, ax: Axes, profile: SyntheticProfile) -> None:
    """Vs along the profile, x against depth (to 1.25 times its deepest interface)."""
    positions_m = np.linspace(0.0, float(profile.receiver_positions_m[-1]), SECTION_COLUMNS)
    grounds = [profile.truth.column_at(float(position_m)) for position_m in positions_m]
    bottom_m = SECTION_DEPTH_FACTOR * max(
        sum(ground.thicknesses_m[:-1].tolist()) for ground in grounds
    )
    depths_m = np.linspace(0.0, bottom_m, SECTION_ROWS)
    shear_velocities_m_per_s = np.empty((depths_m.size, positions_m.size))
    for column, ground in enumerate(grounds):
        layer = np.searchsorted(np.cumsum(ground.thicknesses_m[:-1]), depths_m, side="right")
        shear_velocities_m_per_s[:, column] = ground.shear_velocities_m_per_s[layer]
    mesh = ax.pcolormesh(
        positions_m, depths_m, shear_velocities_m_per_s, cmap="viridis_r", shading="nearest"
    )
    fig.colorbar(mesh, ax=ax, pad=0.01, fraction=0.035).set_label("Vs [m/s]", fontsize=FONT_SIZE)
    ax.set_ylim(bottom_m, 0)
    ax.set_xlabel("x [m]", fontsize=FONT_SIZE)
    ax.set_ylabel("Depth [m]", fontsize=FONT_SIZE)
    ax.set_title("Vs along the profile", fontsize=FONT_SIZE + 1)


def draw_mode_0_section(
    fig: Figure,
    ax: Axes,
    profile: SyntheticProfile,
    window_receiver_count: int,
    frequencies_hz: np.ndarray,
    windows: list[Window],
) -> None:
    """The true mode 0 under each window of `window_receiver_count` receivers sliding by one, its
    middle against frequency, and the middles of the windows imaged."""
    x_m = profile.receiver_positions_m
    last = window_receiver_count - 1
    middles_m = (x_m[: x_m.size - last] + x_m[last:]) / 2
    mode_0_m_per_s = np.array(
        [
            profile.truth.mode_under(0, float(x_m[i]), float(x_m[i + last]), frequencies_hz)
            for i in range(x_m.size - last)
        ]
    )
    mesh = ax.pcolormesh(
        middles_m, frequencies_hz, mode_0_m_per_s.T, cmap="viridis_r", shading="nearest"
    )
    fig.colorbar(mesh, ax=ax, pad=0.01, fraction=0.035).set_label(
        "true mode 0 [m/s]", fontsize=FONT_SIZE
    )
    for window, name in zip(windows, WINDOW_NAMES, strict=True):
        ax.axvline(window.xmid_m, color="white", linestyle=":", linewidth=1.2)
        ax.text(
            window.xmid_m,
            0.98,
            name,
            color="white",
            fontsize=FONT_SIZE - 2,
            ha="center",
            va="top",
            transform=ax.get_xaxis_transform(),
            bbox={"facecolor": "black", "alpha": 0.55, "edgecolor": "none", "pad": 1.5},
        )
    ax.set_xlim(float(x_m[0]), float(x_m[-1]))
    ax.set_xlabel(
        f"Middle of the window of {window_receiver_count} receivers [m]", fontsize=FONT_SIZE
    )
    ax.set_ylabel("Frequency [Hz]", fontsize=FONT_SIZE)
    ax.set_title("True mode 0 along the profile", fontsize=FONT_SIZE + 1)


def draw_shot_gather(
    ax: Axes, profile: SyntheticProfile, shot: DrawnShot, frequencies_hz: np.ndarray
) -> None:
    """The traces of `shot`'s record, each to its own peak, to a little after the slowest true
    mode 0 has crossed the profile from the shot to its farthest receiver."""
    x_m = profile.receiver_positions_m
    stream = profile.records[shot.record]
    slowest_m_per_s = float(
        np.nanmin(profile.truth.mode_under(0, float(x_m[0]), float(x_m[-1]), frequencies_hz))
    )
    farthest_m = float(np.abs(x_m - shot.position_m).max())
    end_s = min(
        profile.description.record.duration_s,
        shot.time_s + LATE_FACTOR * farthest_m / slowest_m_per_s + 0.05,
    )
    samples = round(end_s * stream.sampling_frequency_hz)
    wiggles(ax, x_m, stream.times_s[:samples], stream.amplitudes[:, :samples])
    ax.set_ylim(end_s, 0)
    spacing_m = float(np.median(np.diff(x_m)))
    ax.set_xlim(x_m[0] - 1.5 * spacing_m, x_m[-1] + 1.5 * spacing_m)
    ax.set_xlabel(
        f"Receiver x [m] (the shot at x = {shot.position_m:g} m, {shot.time_s * 1e3:.1f} ms into "
        "the record)",
        fontsize=FONT_SIZE,
    )
    ax.set_ylabel("Time [s]", fontsize=FONT_SIZE)
    ax.set_title("Shot gather, each trace to its own peak", fontsize=FONT_SIZE + 1)


def wiggles(ax: Axes, x_m: np.ndarray, times_s: np.ndarray, traces: np.ndarray) -> None:
    """`traces` (receivers, times) as wiggles at `x_m`, each to its own peak, its positive part
    filled."""
    spacing_m = float(np.median(np.diff(x_m)))
    peaks = np.abs(traces).max(axis=1)
    for trace_x_m, trace, peak in zip(x_m, traces, peaks, strict=True):
        curve = trace_x_m + WIGGLE_SPACINGS * spacing_m * trace / (peak if peak > 0 else 1.0)
        ax.plot(curve, times_s, color="black", linewidth=0.5)
        ax.fill_betweenx(
            times_s, trace_x_m, curve, where=curve > trace_x_m, color="black", linewidth=0
        )


def draw_window_image(
    ax: Axes,
    peak_ax: Axes,
    profile: SyntheticProfile,
    window: Window,
    name: str,
    band_hz: tuple[float, float],
    frequencies_hz: np.ndarray,
) -> None:
    """The mean of the phase-shift images of `window`'s shots over `band_hz`, each frequency to its
    own peak, with the true mode 0 under the window over it, and under it the mean image's peak at
    each frequency."""
    sampling_frequency_hz = profile.description.record.sampling_frequency_hz
    receivers = np.array(window.receiver_indices)
    x_m = profile.receiver_positions_m[receivers]
    mode_0_m_per_s = profile.truth.mode_under(0, float(x_m[0]), float(x_m[-1]), frequencies_hz)
    images: list[np.ndarray] = []
    image_frequencies_hz = image_velocities_m_per_s = np.empty(0)
    traces = 0
    for record, acquisition in zip(window.records, window.acquisitions, strict=True):
        offsets_m = np.abs(x_m - acquisition.source.x_m)
        keep = offsets_m > 0  # a trace at the source (offset 0) holds no wave to shift
        traces = int(keep.sum())
        image_frequencies_hz, image_velocities_m_per_s, image = phase_shift(
            profile.records[record].amplitudes[receivers][keep],
            sampling_frequency_hz,
            offsets_m[keep],
            min_frequency_hz=band_hz[0],
            max_frequency_hz=band_hz[1],
            min_velocity_m_per_s=SLOWEST_FACTOR * float(np.nanmin(mode_0_m_per_s)),
            max_velocity_m_per_s=FASTEST_FACTOR * float(np.nanmax(mode_0_m_per_s)),
            velocity_count=VELOCITY_COUNT,
        )
        images.append(image)
    image = np.mean(images, axis=0)
    rows = image - image.min(axis=1, keepdims=True)
    rows /= image.max(axis=1, keepdims=True) - image.min(axis=1, keepdims=True) + 1e-12
    ax.pcolormesh(
        image_frequencies_hz,
        image_velocities_m_per_s,
        rows.T,
        cmap="gist_stern_r",
        shading="auto",
        vmin=0.0,
        vmax=1.0,
    )
    ax.plot(
        frequencies_hz,
        mode_0_m_per_s,
        color=MODE_0_COLOR,
        linestyle="--",
        linewidth=1.2,
        label="true mode 0",
    )
    ax.set_yscale("log")
    ticks_m_per_s = [
        tick
        for tick in VELOCITY_TICKS_M_PER_S
        if image_velocities_m_per_s[0] <= tick <= image_velocities_m_per_s[-1]
    ]
    ax.set_yticks(ticks_m_per_s, [f"{tick}" for tick in ticks_m_per_s])
    ax.minorticks_off()
    ax.set_ylim(image_velocities_m_per_s[0], image_velocities_m_per_s[-1])
    ax.set_xlim(image_frequencies_hz[0], image_frequencies_hz[-1])
    ax.set_ylabel("Phase velocity [m/s], log scale", fontsize=FONT_SIZE)
    ax.set_title(
        f"The {name} window, x = {x_m[0]:g} to {x_m[-1]:g} m ({len(images)} shots)",
        fontsize=FONT_SIZE + 1,
    )
    ax.legend(fontsize=FONT_SIZE - 2, loc="upper right", framealpha=0.9)
    ax.tick_params(labelbottom=False)
    peak_ax.plot(
        image_frequencies_hz, image.max(axis=1), color="black", linewidth=1.0, label="peak"
    )
    peak_ax.axhline(
        2 / np.sqrt(max(traces, 1)), color="gray", linestyle=":", linewidth=1.2, label="noise"
    )
    peak_ax.set_ylim(0.0, 1.0)
    peak_ax.set_yticks((0.0, 0.5, 1.0))
    peak_ax.set_xlabel("Frequency [Hz]", fontsize=FONT_SIZE)
    peak_ax.legend(fontsize=FONT_SIZE - 3, loc="upper right", ncols=2, framealpha=0.9)
    peak_ax.grid(True, linestyle=":", linewidth=0.6)


if __name__ == "__main__":
    main()
