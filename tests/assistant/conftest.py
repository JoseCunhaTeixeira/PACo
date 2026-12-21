"""The assistant's test profiles: the stored ones (tests/stored_profiles) as `modeled_profiles`
copies them, read once a session; the noisy one computed with its rows kept, then a copy of it with
one window inverted."""

import shutil
from pathlib import Path

import pytest
from assistant_profiles import KEPT_LENGTH, SHORT_SAMPLING, WORKERS, Profiles
from sigpipe.applications.profile.inversion import invert_profile
from sigpipe.applications.profile.manifest import MANIFEST_FILE, RunManifest
from sigpipe.applications.profile.picking import load_curves
from sigpipe.applications.profile.processing import ProcessingMode
from sigpipe.io.profile_folder import read_profile

from paco.assistant.finishing import compute_profile
from paco.assistant.inversion import MODES
from paco.assistant.session import AssistantSession, give, keep, save, settings_of, start
from paco.assistant.settings import PRIOR
from paco.assistant.steps import profile_facts, rows
from paco.synthetic.truth import load_truth


@pytest.fixture(scope="session")
def profiles(modeled_profiles: dict[str, Path]) -> Profiles:
    """The stored profile (noisy: "active"; "active_clean" its clean twin), its truth, its Profile
    as sigpipe reads it and its folder."""
    return {
        name: (load_truth(folder), read_profile(folder), folder)
        for name, folder in modeled_profiles.items()
    }


@pytest.fixture(scope="session")
def computed(
    profiles: Profiles, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, AssistantSession]:
    """The stored profile computed once with its rows kept (the window length of KEPT_LENGTH, then
    each step's first, the standard mute), in a processing folder of its own: the folder and the
    session. Read only: a test changing it copies it first."""
    _, profile, profile_folder = profiles["active"]
    processing_folder = tmp_path_factory.mktemp("computed") / "processing"
    facts = profile_facts(profile, profile_folder, ProcessingMode.ACTIVE)
    session = start("profile", ProcessingMode.ACTIVE, processing_folder)
    (length,) = [row for row in rows("window_length", facts, {}) if row.label == KEPT_LENGTH]
    session = keep(session, length, "user")
    session = keep(session, rows("shots_used", facts, settings_of(session))[0], "user")
    session = keep(session, rows("mute", facts, settings_of(session))[1], "user")  # the standard
    session = keep(session, rows("image_stacking", facts, settings_of(session))[0], "user")
    session = give(
        session,
        {
            "sampling.iteration_count": SHORT_SAMPLING.iteration_count,
            "sampling.chain_count": SHORT_SAMPLING.chain_count,
        },
    )
    session = compute_profile(session, profile, profile_folder, processing_folder, workers=WORKERS)
    save(session, processing_folder)
    return processing_folder, session


@pytest.fixture(scope="session")
def inverted(
    computed: tuple[Path, AssistantSession], tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, str]:
    """The computed profile's run copied, its first window holding mode 0 inverted with the
    assistant's prior and SHORT_SAMPLING: the run's folder and the window's. Read only."""
    processing_folder, session = computed
    assert session.run is not None
    copied = tmp_path_factory.mktemp("inverted") / "processing"
    shutil.copytree(processing_folder, copied)
    run_folder = copied / session.profile / session.run
    manifest = RunManifest.load(run_folder / MANIFEST_FILE)
    unit = next(
        window.folder
        for window in sorted(manifest.windows, key=lambda window: window.xmid_m)
        if window.status == "succeeded"
        and any(curve.mode == 0 for curve in load_curves(run_folder / window.folder))
    )
    (outcome,) = invert_profile(run_folder, [unit], PRIOR, SHORT_SAMPLING, MODES, workers=WORKERS)
    assert outcome.duration_s is not None
    return run_folder, unit
