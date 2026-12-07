import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from sigpipe.algorithms.presets import (
    ActivePreset,
    PassivePreset,
    make_preset,
    resolve_preset,
    stage_kwargs,
    transformer_kwargs,
)
from sigpipe.algorithms.windowing import build_windows
from sigpipe.base.transformer import Pipeline, Transformer
from sigpipe.dataio.stream.loading import read_seismic_header
from sigpipe.objects.acquisition import LinearAcquisition
from sigpipe.objects.profile import Profile, Record
from sigpipe.objects.window import Window
from sigpipe.transformers import (
    ActiveShotCorrelation,
    Apodize,
    Correlate,
    Detrend,
    Dispersion,
    Filter,
    Load,
    Mute,
    Normalize,
    Pad,
    Plot,
    Save,
    Selection,
    Shift,
    Slice,
    Stack,
    Whiten,
)
from sigpipe.transformers.composites import (
    IMAGINGS,
    PREPROCESSED,
    ActiveImaging,
    PassiveActiveImaging,
    PassiveImaging,
    RecordPreprocessing,
    record_folder,
    window_imaging,
)

# The steps of PAC's adapters/active.py and adapters/passive.py, cut at the window (the
# preprocessing works on whole records, the rest on the window's receivers), without PAC's
# Pad(sample_count=1_000, taper_sample_count=25) before the phase shift: a frequency step finer
# than 1/T only interpolates.
PREPROCESSING_CHAIN = {
    # The trigger correction (trigger_time = 0 by default) is PACo's, for shots only; a passive
    # line has no muting: its Mute passes the record through.
    # Each ends with its figure (sigpipe's gather, as PAC draws it).
    "active": ["Load", "Shift", "Detrend", "Detrend", "Mute", "Filter", "Save", "Plot"],
    "passive-active": ["Load", "Shift", "Detrend", "Detrend", "Mute", "Filter", "Save", "Plot"],
    "passive": ["Load", "Detrend", "Detrend", "Mute", "Filter", "Save", "Plot"],
}  # fmt: skip
ACTIVE_CHAIN = ["Load", "Dispersion", "Stack", "Plot", "Save"]
# The segments' selection and the stacked correlations each followed by their figure, the
# correlations by their spectra too.
PASSIVE_CHAIN = [
    "Load", "Slice", "Selection", "PlotSelection", "Whiten", "Normalize", "Apodize",
    "Correlate", "Stack", "Save", "Plot", "PlotSpectra", "Dispersion", "Plot", "Save",
]  # fmt: skip
# PAC's adapters/passive_active.py: the shots correlated as preprocessed (their surface waves
# alone when the muting keeps them).
PASSIVE_ACTIVE_CHAIN = [
    "Load", "Apodize", "ActiveShotCorrelation", "Stack", "Save", "Plot", "PlotSpectra",
    "Dispersion", "Plot", "Save",
]  # fmt: skip

# Every tunable stage switched on, with values moved away from the defaults.
ACTIVE_ON = {
    "muting": {"method": "mute", "max_velocity": 800},
    "filtering": {"method": "iir"},
    "dispersion": {
        "min_frequency": 5,
        "max_frequency": 60,
        "min_velocity": 50,
        "max_velocity": 500,
        "velocity_count": 200,
    },
}
PASSIVE_ON = {
    "filtering": {"method": "iir", "min_frequency": 5},
    "slicing": {"segment_duration": 0.2, "segment_step": 0.1},
    "selection": {"method": "fk", "threshold": 0.0},
    "whitening": {"method": "onebit_apod"},
    "normalization": {"method": "onebit"},
    "stacking": {"method": "phase_weighted", "coherence_power": 3},
    "dispersion": {"max_frequency": 60},
}

BOTH_MODES = pytest.mark.parametrize(
    ("profile", "name"), [("active_test_profile", "active"), ("passive_test_profile", "passive")]
)
# Windows of 24 receivers, as in test_runs.py: see test_default_windows_agree_within_rounding
# for the default of 5.
SMALL_WINDOWS = {"windowing": {"length": 24, "step": 24}}
DEMO_CASES = pytest.mark.parametrize(
    ("profile", "name", "overrides"),
    [
        pytest.param("active_test_profile", "active", SMALL_WINDOWS, id="active-defaults"),
        pytest.param(
            "active_test_profile", "active", {**SMALL_WINDOWS, **ACTIVE_ON}, id="active-stages-on"
        ),
        pytest.param("passive_test_profile", "passive", SMALL_WINDOWS, id="passive-defaults"),
        pytest.param(
            "passive_test_profile",
            "passive",
            {**SMALL_WINDOWS, **PASSIVE_ON},
            id="passive-stages-on",
        ),
        pytest.param(
            "passive_test_profile",
            "passive",
            {
                **SMALL_WINDOWS,
                "whitening": {"method": "onebit"},
                "stacking": {"method": "root"},
            },
            id="passive-other-methods",
        ),
    ],
)


@dataclass(frozen=True)
class Built:
    """A profile's first window and its pipelines, writing under one folder."""

    profile: Profile
    input_dir: Path  # its records' files in its folder under it
    preset: ActivePreset | PassivePreset
    window: Window
    preprocessing: Pipeline  # of the window's first record
    image: Pipeline  # of the window
    records_folder: Path  # <folder>/records, the preprocessed records
    window_folder: Path  # <folder>/window, the image


def _record(profile: Profile, name: str) -> Record:
    (record,) = [record for record in profile.records if record.name == name]
    return record


def _build(
    profile: Profile, input_dir: Path, name: str, overrides: dict[str, Any], folder: Path
) -> Built:
    preset = resolve_preset(make_preset(name, overrides), profile)
    window = build_windows(profile, preset.windowing)[0]
    records_folder = folder / "records"
    record = _record(profile, window.records[0])
    preprocessing = RecordPreprocessing(
        preset=preset,
        record=record,
        profile=profile,
        input_dir=input_dir,
        output_folder=record_folder(records_folder, record.name),
    ).pipeline()
    image = window_imaging(
        preset, window, records_folder, folder / "window", wave_type="rayleigh"
    ).pipeline()
    return Built(
        profile, input_dir, preset, window, preprocessing, image, records_folder, folder / "window"
    )


def _run(built: Built) -> None:
    """Preprocess the window's records, then compute its image."""
    for name in built.window.records:
        record = _record(built.profile, name)
        folder = record_folder(built.records_folder, name)
        folder.mkdir(parents=True)
        RecordPreprocessing(
            preset=built.preset,
            record=record,
            profile=built.profile,
            input_dir=built.input_dir,
            output_folder=folder,
        ).transform()
    built.window_folder.mkdir()
    built.image.run(show_log=False)


def _only[T: Transformer[Any, Any]](pipeline: Pipeline, kind: type[T]) -> T:
    """The single step of `pipeline` of type `kind`."""
    (step,) = [step for step in pipeline.steps if isinstance(step, kind)]
    return step


def _single_pipeline(
    preset: ActivePreset | PassivePreset, window: Window, input_folder: Path, output_folder: Path
) -> Pipeline:
    """PAC's single pipeline per window, from the raw records with the window's receivers, minus
    the padding: what the two-stage path must match bit for bit. A shot's time origin moved by
    the trigger with the muting on, each record's own from its file when none is given (the
    test profile's all say 20 ms)."""
    paths = [input_folder / name for name in window.records]
    load = Load(
        file_paths=paths,
        data_type="seismic",
        params={"acquisitions": window.acquisitions, "receivers_to_load": window.receiver_indices},
    )
    if "trigger" in type(preset).model_fields:
        on = stage_kwargs(preset, "muting")["method"] == "mute"
        trigger_time = stage_kwargs(preset, "trigger")["trigger_time"]
        triggers = {read_seismic_header(path).trigger_time or 0.0 for path in paths}
        (own,) = triggers
        shift = (trigger_time if trigger_time is not None else own) if on else 0.0
        load = load >> Shift(params={"trigger_time": shift})
    fields = type(preset).model_fields
    head = (
        load
        >> Detrend(method="constant")
        >> Detrend(method="linear")
        >> (
            Mute(**transformer_kwargs(preset, "muting"))
            if "muting" in fields
            else Mute(method="none")
        )
        >> Filter(**transformer_kwargs(preset, "filtering"))
    )
    if isinstance(preset, ActivePreset):
        return (
            head
            >> Dispersion(
                method="phase",
                **transformer_kwargs(preset, "dispersion", wave_type="rayleigh"),
            )
            >> Stack(method="linear")
            >> Plot(folder_path=output_folder, params={"normalize": True})
            >> Save(folder_path=output_folder)
        )
    return (
        head
        >> Slice(**transformer_kwargs(preset, "slicing"))
        >> Selection(**transformer_kwargs(preset, "selection", flip_negatives=True))
        >> Whiten(**transformer_kwargs(preset, "whitening"))
        >> Normalize(**transformer_kwargs(preset, "normalization"))
        >> Apodize(method="hanning", params={"taper_fraction": 0.1})
        >> Correlate(method="cross", params={"virtual_source_index": 0, "part": "causal"})
        >> Stack(**transformer_kwargs(preset, "stacking"))
        >> Save(folder_path=output_folder)
        >> Dispersion(
            method="phase",
            **transformer_kwargs(preset, "dispersion", wave_type="rayleigh"),
        )
        >> Plot(folder_path=output_folder, params={"normalize": True})
        >> Save(folder_path=output_folder)
    )


def _datasets(path: Path) -> dict[str, np.ndarray]:
    with h5py.File(path, "r") as file:
        return {str(name): np.asarray(file[name]) for name in file}


# ---------------------------------------------------------------- structure, as in PAC


@pytest.mark.parametrize(
    ("profile", "name", "chain"),
    [
        ("active_test_profile", "active", ACTIVE_CHAIN),
        ("passive_test_profile", "passive", PASSIVE_CHAIN),
        ("active_test_profile", "passive-active", PASSIVE_ACTIVE_CHAIN),
    ],
)
def test_steps_are_pacs(
    profiles: dict[str, Profile],
    demo_input_dir: Path,
    tmp_path: Path,
    profile: str,
    name: str,
    chain: list[str],
) -> None:
    built = _build(profiles[profile], demo_input_dir, name, {}, tmp_path)

    assert [step.name for step in built.preprocessing.steps] == PREPROCESSING_CHAIN[name]
    assert [step.name for step in built.image.steps] == chain


def test_each_preset_mode_has_its_imaging() -> None:
    expected = {
        "active": ActiveImaging,
        "passive": PassiveImaging,
        "passive-active": PassiveActiveImaging,
    }

    assert expected == IMAGINGS


def test_pacs_fixed_steps_of_the_passive_active_pipeline(
    profiles: dict[str, Profile], demo_input_dir: Path, tmp_path: Path
) -> None:
    built = _build(profiles["active_test_profile"], demo_input_dir, "passive-active", {}, tmp_path)

    assert vars(_only(built.image, Apodize)) == {
        "method": "hanning",
        "params": {"taper_fraction": 0.1},
    }
    assert _only(built.image, ActiveShotCorrelation).method == "cross"
    assert vars(_only(built.image, Stack)) == {
        "method": "phase_weighted",
        "params": {"coherence_power": 2},
    }
    # No mute of its own before correlating: the preprocessing's muting cuts.
    assert not any(isinstance(step, Mute) for step in built.image.steps)


@BOTH_MODES
def test_preprocessing_loads_the_whole_record(
    profiles: dict[str, Profile], demo_input_dir: Path, tmp_path: Path, profile: str, name: str
) -> None:
    built = _build(profiles[profile], demo_input_dir, name, {}, tmp_path)
    record = _record(built.profile, built.window.records[0])
    load = _only(built.preprocessing, Load)

    assert load.file_paths == [built.input_dir / built.profile.name / record.name]
    assert load.data_type == "seismic"
    (acquisition,) = load.params["acquisitions"]  # pyright: ignore[reportGeneralTypeIssues]
    assert isinstance(acquisition, LinearAcquisition)
    assert acquisition.receivers == built.profile.receivers
    # A passive record has no source: the first receiver stands in, as in build_windows.
    assert acquisition.source == (record.source or built.profile.receivers[0])


@BOTH_MODES
def test_the_image_pipeline_reads_the_preprocessed_records(
    profiles: dict[str, Profile], demo_input_dir: Path, tmp_path: Path, profile: str, name: str
) -> None:
    built = _build(profiles[profile], demo_input_dir, name, {}, tmp_path)
    load = _only(built.image, Load)

    assert load.file_paths == [
        record_folder(built.records_folder, record_name) / PREPROCESSED
        for record_name in built.window.records
    ]
    assert load.data_type == "stream"
    # The window's receivers, as Load's receivers_to_load takes them from the raw records.
    assert load.params == {
        "acquisitions": built.window.acquisitions,
        "receivers_to_load": built.window.receiver_indices,
    }


@BOTH_MODES
def test_figures_and_results_go_to_their_folders(
    profiles: dict[str, Profile], demo_input_dir: Path, tmp_path: Path, profile: str, name: str
) -> None:
    built = _build(profiles[profile], demo_input_dir, name, {}, tmp_path)

    def folders(pipeline: Pipeline) -> set[Path]:
        return {step.folder_path for step in pipeline.steps if isinstance(step, Plot | Save)}

    record = _record(built.profile, built.window.records[0])
    assert folders(built.preprocessing) == {record_folder(built.records_folder, record.name)}
    assert folders(built.image) == {built.window_folder}
    # The stacked correlations plotted (a passive window), then the dispersion image, normalized.
    plots = [step for step in built.image.steps if isinstance(step, Plot)]
    images = [{"normalize": True}]
    assert [plot.params for plot in plots] == (images if name == "active" else [{}, *images])


@BOTH_MODES
def test_pacs_fixed_steps(
    profiles: dict[str, Profile], demo_input_dir: Path, tmp_path: Path, profile: str, name: str
) -> None:
    built = _build(profiles[profile], demo_input_dir, name, {}, tmp_path)
    detrends = [vars(step) for step in built.preprocessing.steps if isinstance(step, Detrend)]

    assert detrends == [{"method": "constant", "params": {}}, {"method": "linear", "params": {}}]
    # No padding before the phase shift: a frequency step finer than 1/T only interpolates.
    assert not [step for step in built.image.steps if isinstance(step, Pad)]
    assert _only(built.image, Dispersion).method == "phase"


def test_pacs_fixed_steps_of_the_active_pipeline(
    profiles: dict[str, Profile], demo_input_dir: Path, tmp_path: Path
) -> None:
    built = _build(profiles["active_test_profile"], demo_input_dir, "active", {}, tmp_path)

    # One dispersion image per shot, stacked linearly.
    assert vars(_only(built.image, Stack)) == {"method": "linear", "params": {}}


def test_pacs_fixed_steps_of_the_passive_pipeline(
    profiles: dict[str, Profile], demo_input_dir: Path, tmp_path: Path
) -> None:
    built = _build(profiles["passive_test_profile"], demo_input_dir, "passive", {}, tmp_path)

    assert vars(_only(built.image, Apodize)) == {
        "method": "hanning",
        "params": {"taper_fraction": 0.1},
    }
    assert vars(_only(built.image, Correlate)) == {
        "method": "cross",
        "params": {"virtual_source_index": 0, "part": "causal"},
    }
    # The fk selection always on, at 0.2 by default, its kept segments flipped to run one way.
    selection = _only(built.image, Selection)
    assert selection.method == "fk"
    assert selection.params == {
        "threshold": 0.2,
        "min_velocity": None,
        "max_velocity": None,
        "flip_negatives": True,
    }


# ---------------------------------------------------------------- preset values


def test_active_preset_values_reach_the_transformers(
    profiles: dict[str, Profile], demo_input_dir: Path, tmp_path: Path
) -> None:
    built = _build(profiles["active_test_profile"], demo_input_dir, "active", ACTIVE_ON, tmp_path)

    assert vars(_only(built.preprocessing, Mute)) == {
        "method": "mute",
        # The bounds left out stay out (none); the pulse, one sample at 2000 Hz.
        "params": {
            "min_time": None,
            "max_time": None,
            "min_velocity": None,
            "max_velocity": 800.0,
            "pulse_duration": 0.0005,
            "taper_sample_count": 0,
        },
    }
    assert vars(_only(built.preprocessing, Filter)) == {
        "method": "iir",
        "params": {"min_frequency": 0.0, "max_frequency": 950.0, "order": 4},
    }
    # The wave the line is of too, the pipeline's to set (PAC's lines: Rayleigh waves).
    assert vars(_only(built.image, Dispersion)) == {
        "method": "phase",
        "params": {
            "min_frequency": 5.0,
            "max_frequency": 60.0,
            "min_velocity": 50.0,
            "max_velocity": 500.0,
            "velocity_count": 200,
            "wave_type": "rayleigh",
        },
    }


def test_passive_preset_values_reach_the_transformers(
    profiles: dict[str, Profile], demo_input_dir: Path, tmp_path: Path
) -> None:
    built = _build(
        profiles["passive_test_profile"], demo_input_dir, "passive", PASSIVE_ON, tmp_path
    )

    # No muting on a passive line: the record passed through.
    assert vars(_only(built.preprocessing, Mute)) == {"method": "none", "params": {}}
    assert vars(_only(built.preprocessing, Filter)) == {
        "method": "iir",
        "params": {"min_frequency": 5.0, "max_frequency": 237.5, "order": 4},
    }
    assert vars(_only(built.image, Slice)) == {
        "method": "slice",
        "params": {"segment_duration": 0.2, "segment_step": 0.1},
    }
    assert vars(_only(built.image, Selection)) == {
        "method": "fk",
        "params": {
            "threshold": 0.0,
            "min_velocity": None,
            "max_velocity": None,
            "flip_negatives": True,
        },
    }
    assert vars(_only(built.image, Whiten)) == {
        "method": "onebit_apod",
        "params": {"min_frequency": 0.0, "max_frequency": 250.0, "taper_bandwidth": 5.0},
    }
    assert vars(_only(built.image, Normalize)) == {"method": "onebit", "params": {}}
    assert vars(_only(built.image, Stack)) == {
        "method": "phase_weighted",
        "params": {"coherence_power": 3},
    }
    assert vars(_only(built.image, Dispersion)) == {
        "method": "phase",
        "params": {
            "min_frequency": 0.0,
            "max_frequency": 60.0,
            "min_velocity": 1.0,
            "max_velocity": 1_000.0,
            "velocity_count": 1_000,
            "wave_type": "rayleigh",
        },
    }


@pytest.mark.parametrize(
    ("profile", "name", "overrides", "missing"),
    [
        ("active_test_profile", "active", {"muting": {"method": "mute"}}, "muting.pulse_duration"),
        (
            "passive_test_profile",
            "passive",
            {"filtering": {"method": "iir"}},
            "filtering.max_frequency",
        ),
        (
            "passive_test_profile",
            "passive",
            {"whitening": {"method": "onebit_apod"}},
            "whitening.max_frequency",
        ),
    ],
)
def test_an_unresolved_preset_is_refused(
    profiles: dict[str, Profile],
    demo_input_dir: Path,
    tmp_path: Path,
    profile: str,
    name: str,
    overrides: dict[str, Any],
    missing: str,
) -> None:
    preset = make_preset(name, overrides)
    window = build_windows(profiles[profile], preset.windowing)[0]
    record = _record(profiles[profile], window.records[0])

    with pytest.raises(ValueError, match=rf"{re.escape(missing)} is not set: resolve the preset"):
        RecordPreprocessing(
            preset=preset,
            record=record,
            profile=profiles[profile],
            input_dir=demo_input_dir,
            output_folder=tmp_path,
        ).pipeline()
        window_imaging(preset, window, tmp_path, tmp_path, wave_type="rayleigh").pipeline()


# ---------------------------------------------------------------- real runs on a test window


EXPECTED_FILES = {
    # The stacked dispersion image, plotted and saved.
    "active": {"DispersionImage_0000.png", "DispersionImage_0000.hdf5"},
    # The stacked correlation saved and plotted, its spectra drawn and saved, then its
    # dispersion image (with the fk selection on, the segments' figure too: `_expected`).
    "passive": {
        "Stream_0000.hdf5",
        "Stream_0000.png",
        "Spectrum_0000.png",
        "Spectrum_0000.npz",
        "DispersionImage_0000.png",
        "DispersionImage_0000.hdf5",
    },
}


def _expected(name: str) -> set[str]:
    """The files a window of mode `name` gets: a passive window's fk selection, always on, adds
    its figure and its data."""
    return EXPECTED_FILES[name] | (
        {"Selection_0000.png", "Selection_0000.json"} if name == "passive" else set()
    )


@DEMO_CASES
def test_the_split_runs_and_gives_the_single_pipelines_results(
    profiles: dict[str, Profile],
    demo_input_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile: str,
    name: str,
    overrides: dict[str, Any],
) -> None:
    # sigpipe's Pipeline.run creates a logs/ folder in the working directory.
    monkeypatch.chdir(tmp_path)
    built = _build(profiles[profile], demo_input_dir, name, overrides, tmp_path / "split")
    _run(built)
    reference = tmp_path / "reference"
    reference.mkdir()
    folder = built.input_dir / built.profile.name
    _single_pipeline(built.preset, built.window, folder, reference).run(show_log=False)

    assert {path.name for path in built.window_folder.iterdir()} == _expected(name)
    for record_name in built.window.records:
        folder = record_folder(built.records_folder, record_name)
        assert {path.name for path in folder.iterdir()} == {"Stream_0000.hdf5", "Stream_0000.png"}
    # The pipeline works in float32 from the loader on, and the stream files keep it: bit for bit
    # on 12 cores. On 4 (CI's runners) the passive correlations round some values differently
    # in the last float32 bit, at most 1.3e-7 of the largest, as LAPACK's batches do below. With
    # PACo's passive defaults (2 s segments whitened and normalized one-bit, some 60 a record
    # stacked) those roundings add up to 1.8e-4 of the largest on 4 cores.
    share = 1e-3 if name == "passive" else 1e-6
    for file in EXPECTED_FILES[name]:
        if file.endswith(".hdf5"):
            split, single = _datasets(built.window_folder / file), _datasets(reference / file)
            assert split.keys() == single.keys()
            for key in single:
                assert split[key].dtype == single[key].dtype, key
                if single[key].dtype.kind == "f":
                    largest = float(np.max(np.abs(single[key]), initial=0.0))
                    np.testing.assert_allclose(
                        split[key], single[key], rtol=0, atol=share * largest, err_msg=key
                    )
                else:
                    assert np.array_equal(split[key], single[key]), key


def test_default_windows_agree_within_rounding(
    profiles: dict[str, Profile],
    demo_input_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """scipy's linear detrend solves all traces at once, and LAPACK rounds a 5-trace batch
    differently from the 96-trace record (the last float32 bit; multiples of 4 traces come out
    the same). With the default windows of 5 receivers, the images agree to 1e-6, except at
    0 Hz: a sum of the signs of near-zero DC terms after detrending, which flips with that bit."""
    monkeypatch.chdir(tmp_path)
    built = _build(
        profiles["active_test_profile"], demo_input_dir, "active", {}, tmp_path / "split"
    )
    _run(built)
    reference = tmp_path / "reference"
    reference.mkdir()
    folder = built.input_dir / built.profile.name
    _single_pipeline(built.preset, built.window, folder, reference).run(show_log=False)

    split = _datasets(built.window_folder / "DispersionImage_0000.hdf5")
    single = _datasets(reference / "DispersionImage_0000.hdf5")
    assert len(built.window.receiver_indices) == 5
    assert np.array_equal(split["frequencies"], single["frequencies"])
    assert np.array_equal(split["velocities"], single["velocities"])
    assert np.allclose(split["energies"][1:], single["energies"][1:], rtol=1e-5, atol=1e-6)
