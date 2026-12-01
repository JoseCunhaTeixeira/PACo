"""The bounded agent (qc.bounded): the line's flagged windows grouped into stretches, each imaged
again with other window lengths in a scratch folder, a candidate kept only when the referee
finds it better and, with a model, when the model chooses it blind; every candidate, answer and
decision recorded, an answer taken again for the same candidates."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from openai.types.chat import ChatCompletionFunctionToolParam, ChatCompletionMessageParam
from sigpipe.masw.runs import RunManifest
from test_qc_composite import _write_line  # pyright: ignore[reportPrivateUsage]

from paco.llm.protocol import Filled, Reply
from paco.qc import bounded
from paco.qc.bounded import (
    AGENT,
    AGENT_FILE,
    BoundedRules,
    Chooser,
    Measures,
    Stretch,
    prices_of,
    referee,
    stretches_of,
)
from paco.qc.config import QCConfig
from paco.qc.curves import pick_line
from paco.qc.line import process_line
from paco.qc.log import read_attempts
from paco.settings import Settings

ORDER = [f"xmid_{x:.2f}" for x in range(20)]


def test_flagged_windows_are_grouped_into_stretches() -> None:
    flags = {ORDER[2]: ["G3 retry"], ORDER[3]: ["open"], ORDER[5]: ["far"], ORDER[8]: ["far"]}
    found = stretches_of(ORDER, flags, frozen=[], rules=BoundedRules(gap=1))
    # 2, 3 and 5 one stretch (one quiet window between), 8 another; the most flagged first.
    assert [one.units for one in found] == [tuple(ORDER[2:6]), (ORDER[8],)]
    # A person's work breaks a stretch: it is never worked on.
    split = stretches_of(ORDER, flags, frozen=[ORDER[4]], rules=BoundedRules(gap=1))
    assert [one.units for one in split] == [tuple(ORDER[2:4]), (ORDER[5],), (ORDER[8],)]
    # A long stretch split evenly, at most `longest` windows each.
    every = {unit: ["far"] for unit in ORDER}
    long = stretches_of(ORDER, every, frozen=[], rules=BoundedRules(longest=8))
    assert [len(one.units) for one in long] == [7, 7, 6]
    assert sorted(unit for one in long for unit in one.units) == sorted(ORDER)


def test_the_referee_keeps_only_a_candidate_better_and_no_worse() -> None:
    rules = BoundedRules()
    gates: dict[str, Any] = {
        "g2": {"a": "pass"},
        "g3": {"a": "pass"},
        "g4": {"a": "pass", "b": "pass"},
    }
    now = Measures(edges={"left": 0.2, "right": 0.03}, along=0.15, fmin=8.0, depth=60.0,
                   flags=4, **gates)  # fmt: skip
    closer = replace(now, edges={"left": 0.05, "right": 0.06}, along=0.04, depth=58.0)
    assert referee(now, closer, rules) == (True, "M0 closer to its neighbours (12.7 % to 5.0 %)")
    # An edge may move within what a neighbour may lie apart (jump), never past it.
    assert not referee(now, replace(closer, edges={"left": 0.05, "right": 0.15}), rules)[0]
    # Fewer problems with M0 as close as before: kept too.
    fixed = replace(now, flags=1, along=0.16)
    assert referee(now, fixed, rules)[1].startswith("fewer problems (4 to 1)")
    # A gate worse, a band or depth lost, more problems: kept as it was.
    assert referee(now, replace(closer, g3={"a": "retry"}), rules) == (False, "G3 worse")
    worse_g4 = replace(closer, g4={"a": "pass", "b": "retry"})
    assert referee(now, worse_g4, rules) == (False, "G4 worse")
    assert referee(now, replace(closer, depth=30.0), rules)[1].startswith("M0's depth shrank")
    assert referee(now, replace(closer, fmin=12.0), rules)[1].startswith("M0's band shrank")
    assert referee(now, replace(closer, flags=5), rules) == (False, "more problems (4 to 5)")
    # Fewer problems never bought with M0 farther from its neighbours.
    farther = replace(now, flags=1, edges={"left": 0.2, "right": 0.09}, along=0.3)
    assert referee(now, farther, rules)[1].startswith("fewer problems, but M0 farther")
    assert not referee(now, replace(now, edges={"left": 0.2}), rules)[0]  # an edge not compared


def test_the_menu_is_the_ladders_nearest_lengths_and_none_for_a_composite(
    tmp_path: Path,
) -> None:
    ladder = (5, 7, 9, 11, 13, 15, 17, 21, 25, 33, 41, 47)

    def manifest(length: int, receivers: int) -> RunManifest:
        return cast(RunManifest, SimpleNamespace(
            preset=SimpleNamespace(masw=SimpleNamespace(length=length)),
            profile=SimpleNamespace(n_receivers=receivers)))  # fmt: skip

    stretch = Stretch(units=(ORDER[2], ORDER[3]), reasons={})
    for unit in stretch.units:
        (tmp_path / unit).mkdir()
    # One shorter, the next longer, within half the line's receivers.
    assert bounded.menu(tmp_path, manifest(7, 96), stretch, BoundedRules(), ladder) == [5, 9, 11]
    assert bounded.menu(tmp_path, manifest(15, 96), stretch, BoundedRules(), ladder) == [13, 17, 21]
    assert bounded.menu(tmp_path, manifest(15, 34), stretch, BoundedRules(), ladder) == [13, 17]
    # A composite's stretch: each frequency has its own window, never one length for all.
    (tmp_path / ORDER[3] / bounded.COMPOSITE).write_text("{}", encoding="utf-8")
    assert bounded.menu(tmp_path, manifest(33, 96), stretch, BoundedRules(), ladder) == []


class _Choosing:
    """A model that chooses row `best` of every strip, M0 from 12 Hz at xmid 2."""

    def __init__(self, best: str) -> None:
        self.best = best
        self.calls = 0

    async def __call__(
        self,
        messages: list[ChatCompletionMessageParam],
        tools: list[ChatCompletionFunctionToolParam],
    ) -> Reply:
        raise NotImplementedError

    async def fill(
        self, messages: list[ChatCompletionMessageParam], schema: dict[str, Any]
    ) -> Filled:
        del messages, schema
        self.calls += 1
        form = {"why": "M0 rises from its lobe on every image.", "best": self.best,
                "low_ends": [{"xmid": 2.0, "m0_from_hz": 12.0}]}  # fmt: skip
        return Filled(content=json.dumps(form), prompt_tokens=2000, completion_tokens=200)


def _row(length: int) -> dict[str, Any]:
    fs = np.linspace(5.0, 50.0, 20)
    m0 = (fs, 200.0 + length * fs**-0.5, 30.0)
    return {"length": length, "units": ORDER[2:4], "m0": {ORDER[2]: m0, ORDER[3]: m0}}


def _no_strip(*args: object) -> bytes:
    del args
    return b"png"


def test_the_model_chooses_blind_and_its_answer_is_taken_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(bounded, "_strip", _no_strip)
    model = _Choosing("B")
    chooser = Chooser(chat=lambda: model, model="claude-sonnet-5-5", facts="a line",
                      prices=prices_of("anthropic", "claude-sonnet-5-5"), dollars=0.5)  # fmt: skip
    stretch = Stretch(units=tuple(ORDER[2:4]), reasons={})
    finalists = [_row(11), _row(13)]
    answers: dict[str, Any] = {}
    spent: dict[str, Any] = {"calls": 0, "dollars": 0.0, "prompt_tokens": 0, "completion_tokens": 0}
    choose = bounded._choose  # pyright: ignore[reportPrivateUsage]

    columns, units = ORDER[1:5], ORDER[2:4]
    chosen, low_ends, said = choose(chooser, Path(), columns, units, stretch, finalists, answers,
                                    spent)  # fmt: skip

    # The rows unlabelled, in an order of the stretch's own: B is whichever version it holds.
    assert sorted(map(str, said["rows"].values())) == ["11", "13", "as it is"]
    holds = said["rows"]["B"]
    assert (chosen is None) == (holds == "as it is")
    if chosen is not None:
        assert chosen["length"] == holds
        assert low_ends == {ORDER[2]: 12.0}  # the model's low end, by xmid
    assert spent["calls"] == 1 and spent["dollars"] == pytest.approx(0.006)
    # The same candidates again: the answer kept, the model not asked, nothing paid.
    again = choose(chooser, Path(), columns, units, stretch, finalists, answers, spent)
    assert again[2]["rows"] == said["rows"] and again[2]["replayed"]
    assert model.calls == 1 and spent["calls"] == 1


def test_a_model_on_the_users_server_costs_nothing() -> None:
    assert prices_of("server", "Qwen/Qwen3-14B-FP8") == (0.0, 0.0)
    assert prices_of("openai", "a-model") == bounded.UNKNOWN_PRICE


@pytest.mark.slow
def test_a_flagged_stretch_is_tried_and_every_candidate_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_line(tmp_path / "input", "line")
    settings = Settings(input_dir=tmp_path / "input", output_dir=tmp_path / "output", workers=1)
    run_id = process_line(
        "line", {"mode": "active", "masw": {"length": 9}}, settings, QCConfig()
    ).run_id
    pick_line(run_id, settings)
    run_folder = settings.output_dir / "line" / run_id
    flagged = {f"xmid_{x:.2f}" for x in (18.0, 19.0, 20.0)}

    def flags(run: Path, order: list[str], attempts: object, rules: object) -> dict[str, list[str]]:
        del run, attempts, rules
        return {
            unit: (["M0 20 % from both neighbours"] if unit in flagged else []) for unit in order
        }

    monkeypatch.setattr(bounded, "window_flags", flags)
    done = bounded.improve_line(run_id, settings, QCConfig())

    (stretch,) = done
    assert stretch["units"] == sorted(flagged, key=lambda unit: float(unit[5:]))
    assert [one["length"] for one in stretch["candidates"]] == [7, 11, 13]
    assert all("why" in one for one in stretch["candidates"])
    assert "why" in stretch
    record = json.loads((run_folder / AGENT_FILE).read_text(encoding="utf-8"))
    assert record["stretches"] == done
    # A candidate kept is in the windows' attempts, the agent's; else the run is as it was.
    agents = [a for a in read_attempts(run_folder) if a.triggered_by == AGENT]
    assert (stretch["kept"] is None) == (not agents)
    assert not (run_folder / bounded.SCRATCH).exists()


def test_an_m0_its_window_resolves_none_of_is_compared_with_nothing() -> None:
    fs = np.linspace(1.0, 5.0, 20)
    past = (fs, np.full(fs.size, 300.0), 20.0)  # every wavelength past the window's 20 m reach
    within = (fs, np.full(fs.size, 30.0), 20.0)
    apart = bounded._apart  # pyright: ignore[reportPrivateUsage]
    assert apart(past, within) is None and apart(within, past) is None
    assert apart(within, within) == 0.0
