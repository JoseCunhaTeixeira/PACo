import shutil
from collections.abc import Iterator
from pathlib import Path

import matplotlib
import pytest
from local_profiles import ACTIVE, PASSIVE, link_active, link_passive, present
from sigpipe.applications.profile.modeling import read_profile_files
from sigpipe.running.workers import one_thread_each
from stored_profiles import STORED

from paco.llm.settings import ModelSettings
from paco.settings import Settings, get_settings
from paco.synthetic.truth import TRUTH_FILE, profile_truth

# Pipelines save figures to files: use the non-GUI backend, as PAC's API does.
matplotlib.use("Agg")
# One thread in each process the tests start: pytest-xdist's workers, one on every core, start
# after this file loads.
one_thread_each()

# The test profiles PACo's tests read (local_profiles): the active one with 7 of its shots, 24 m
# apart from the profile's first to its last, each window stacking a few; the passive one with its
# first 2 records of noise.
TEST_PROFILES = (ACTIVE, PASSIVE)
SHOTS = ("101.dat", "117.dat", "133.dat", "149.dat", "165.dat", "181.dat", "197.dat")
NOISE_RECORDS = 2


@pytest.fixture(autouse=True)
def no_env_file(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The settings from the environment alone, never from a `.env` in the folder the tests run
    from: a developer's own (their model, its context) would make the tests pass where CI, which
    has none, fails."""
    for settings in (Settings, ModelSettings):
        monkeypatch.setitem(settings.model_config, "env_file", None)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(scope="session")
def test_records_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The test profiles, linked from the local data folder into a folder of their own: profiles the
    user adds to that folder stay out of the tests."""
    present(*TEST_PROFILES)
    root = tmp_path_factory.mktemp("records")
    link_active(root, SHOTS)
    link_passive(root, NOISE_RECORDS)
    return root


@pytest.fixture(scope="session")
def modeled_profiles(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """The stored profiles (tests/profiles: "active", and "active_clean" its clean twin), each
    copied into a folder of its own with its truth, which its description gives (`profile_truth`):
    the folders the tests read, the stored ones holding sigpipe's files alone."""
    root = tmp_path_factory.mktemp("profiles")
    folders: dict[str, Path] = {}
    for name, stored in STORED.items():
        folders[name] = root / name
        shutil.copytree(stored, folders[name])
        description, _ = read_profile_files(folders[name])
        profile_truth(description).save(folders[name] / TRUTH_FILE)
    return folders
