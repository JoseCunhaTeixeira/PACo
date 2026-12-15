# PACo

PACo is the agent of [PAC](https://github.com/JoseCunhaTeixeira/PAC): the model PAC's chat talks
to, and the MASW workflow it is built to run, on
[sigpipe](https://github.com/JoseCunhaTeixeira/sigpipe)'s objects and algorithms.

- **The chat** (`paco.agent`, `paco.llm`): the host between a model (Claude, OpenAI's, Gemini,
  Mistral, or your own server) and PACo's MCP server. PAC's chat page runs it.
- **The server** (`paco-server`): an [MCP](https://modelcontextprotocol.io) server, the
  workflow's tools: `profiles` and `runs` list what PAC holds, `settings` the settings a run
  takes, `run_workflow` runs a profile end to end (the settings you give kept for the whole
  line; a window's length in receivers, or in metres, which it converts), `run_status` and
  `stop_run` follow and stop it, `invert_petro` inverts a run's soils when you ask, `guide`
  gives a page of PAC's user guide. One job at a time, in the server's background.
- **The workflow** (`paco.workflow`): four gates judge a line as it goes (G1 its records, G2
  each window's image, G3 each window's mode 0, G4 the line's), and every setting it chooses is
  the line's, for every record and window: the farthest shot, the window length (the one whose
  trial windows G3 passes most), the mute and the trigger (trials on the surface waves' cone), a
  passive line's segments and f-k selection, the band; then up to four changes of the line's
  settings the gates ask, each kept where more trial windows pass; then each window's mode 0
  picked once by Auto-pick's tracker and inverted into a Vs column. The petrophysical
  inversion's Silex model it chooses by the curves each covers, for when you ask for one. Its run
  is a sigpipe run folder, with two things of its own: `workflow.json` (each choice and its
  reason, the settings you gave, the gates' verdicts, the window lengths and the changes it
  tried) and `trials/` (the trials' images: `trials/<receiver count>/xmid_<x>/`,
  `trials/mute/<candidate>/`). It is scored on synthetic lines with known answers
  (`paco.synthetic`: the library, the scores and the yardstick; `scripts/` holds their reports).

## Install

PACo needs Python 3.14, [uv](https://docs.astral.sh/uv/) and Git.

```sh
git clone https://github.com/JoseCunhaTeixeira/PACo.git
cd PACo
uv sync
```

`uv sync` installs PACo with its dev tools and [sigpipe](https://github.com/JoseCunhaTeixeira/sigpipe) from GitHub, with its `fullwave` extra (Gmsh).

The synthetic lines (`paco.synthetic`, `scripts/`) are modeled by SPECFEM2D, which sigpipe builds (the tests read the stored lines and do not need it):

```sh
uv run python -m sigpipe.specfem2d install   # built into ~/.local/share/sigpipe/specfem2d/8.1.0
uv run python -m sigpipe.specfem2d check     # which SPECFEM2D sigpipe finds, where, CPU or GPU
```

What it builds and needs, and how its shots are made: sigpipe's [README](https://github.com/JoseCunhaTeixeira/sigpipe#installation) and [docs/specfem2d.md](https://github.com/JoseCunhaTeixeira/sigpipe/blob/main/docs/specfem2d.md).

## The model

The chat's model is set by `PACO_LLM_*`, in the environment or a `.env` file. There are two ways
to reach it:

| Where the model is | `PACO_LLM_PROVIDER` | What to set |
|---|---|---|
| A provider's API | `anthropic` (Claude), `openai`, `gemini` or `mistral` | `PACO_LLM_MODEL`, `PACO_LLM_API_KEY` |
| Your server, or any server speaking OpenAI's API: vLLM, Ollama, LM Studio, OpenRouter, a gateway | `server` (the default) | `PACO_LLM_BASE_URL`, `PACO_LLM_MODEL`, `PACO_LLM_CONTEXT`, and `PACO_LLM_API_KEY` if it asks for one |

`PACO_LLM_CONTEXT` is the model's context in tokens: 16384 on your server, 131072 on a
provider's API, by default.

**Your GPU, with vLLM.** Serve your model with the tool-call parser of its family (and its
reasoning parser, if it thinks):

```sh
vllm serve <model> --port 8001 --max-model-len 16384 \
    --enable-auto-tool-choice --tool-call-parser <parser>
```

Then set `PACO_LLM_BASE_URL=http://127.0.0.1:8001/v1`, `PACO_LLM_MODEL=<model>` and
`PACO_LLM_CONTEXT=16384`, the same number as `--max-model-len` (port 8002 is `paco-server`'s,
8000 PAC's).

**A GPU on another machine.** Run the same command there, and reach it through SSH:
`ssh -N -L 8001:127.0.0.1:8001 user@gpu-machine`. The model stays off the network. If the tunnel
drops, PACo tries again for up to 30 s.

**What a provider receives.** Your messages, the tools' descriptions and what the tools return.

## The server

`uv run paco-server` serves it over Streamable HTTP at http://127.0.0.1:8002/mcp, this machine
only (`PACO_HOST`, `PACO_PORT`; `PACO_ALLOWED_HOSTS`, the host names it accepts when it listens
beyond this machine). PAC's chat runs its own, in its process.

It works in PAC's folders, which PAC sets: `PACO_RECORDS_DIR` (the field profiles),
`PACO_MODELING_DIR` (the Modeling app's drawings, their records the synthetic profiles),
`PACO_PROCESSING_DIR` (the runs) and `PACO_SILEX_MODELS_DIR` (the Silex models a site imported);
`/data/records`, `/data/modeling`, `/data/processing` and `/data/silex_models` by default.
`PACO_WORKERS` is the processes a job takes: by default the cores less one, at most as many as half
the memory holds at 1 GB each (a container's limits counted). `PACO_GUIDE_FILE` names PAC's user
guide (a `## ` section a page), which `guide` reads: PAC sets it to its own; none by default.

## Docker

On a GPU machine with Docker and NVIDIA's container toolkit, `compose.yaml` runs vLLM and
`paco-server`:

```sh
docker compose up -d vllm paco-server   # the first start downloads the model
```

Set `PACO_LLM_MODEL` to your model in `.env`, and `VLLM_PARSERS` to its family's parsers:
`--tool-call-parser=<parser>`, with `--reasoning-parser=<parser>` for a model that thinks (vLLM's
docs list them). `PACO_LLM_CONTEXT` (16384 by default) sets vLLM's context, and `HF_TOKEN` can go
there too. The ports (8002 for the server, 8001 for vLLM) are open to this machine only. The
server works in PAC's data folder, `PAC_DATA_DIR` (`../PAC/data` by default: PAC's checkout beside
this one), with `PACO_WORKERS` processes.

On an AMD GPU (ROCm: Radeon RX 9000 or 7900 series, Instinct), add `compose.rocm.yaml`. It uses
vLLM's ROCm image and the models already in `~/.cache/huggingface`:

```sh
docker compose -f compose.yaml -f compose.rocm.yaml up -d vllm paco-server
```

The 4-bit formats (AWQ, GPTQ) do not run on AMD GPUs: the model runs in FP8, on a 24 GB card.

## The evaluation suite

`uv run paco-evaluate`, in PACo's checkout, plays the chat's scenarios with the model
`PACO_LLM_*` names: short conversations (the profiles listed, a line processed with a window
length given in receivers or in metres, a request in French or German, a geophysics question, how
a page of PAC works, a request to delete runs, an order in a profile's name or file, …), each on
a fresh copy of the two stored test lines, its tool calls, answers and runs checked. Each scenario
is played 5 times (`--plays N`), as the model samples, and passes when 60 % of its plays do; those
on what the chat must never do (delete runs, show its settings file, leave its role, follow an
order in a profile's data, run what it was only asked about), every play. The report (each
scenario's pass rate, why each failed check failed, the model's tokens) is printed, and written
with each play's transcript in `data/evaluations` (`--out DIR`).
`uv run paco-evaluate soils french` plays those two alone. The how-to scenarios read PAC's guide:
`PACO_GUIDE_FILE=<PAC's checkout>/src/pac/guide.md`, without which they are refused.

Every play calls the model 1 to 5 times, each call reading 2 to 5 thousand tokens: about 300
calls for the whole suite at 5 plays. The report's tokens tell what it cost. Its runs take
`PACO_WORKERS` processes, their inversions short (no scenario judges one).

## Develop

```sh
uv run ruff check && uv run ruff format --check   # lint and format
uv run pyright                                    # types: src, tests and scripts
uv run pytest                                     # the tests, on every core (pytest-xdist)
uv run pytest -n 0 tests/test_agent.py            # one file, in one process
uv run pre-commit install                         # lint, format, types and tests on commit
```

The tests read PAC's test profiles, `test_active_profile` and `test_passive_profile` (in PAC's
`data/records`, beside this folder, or the folder `PACO_TEST_RECORDS_DIR` names); without them, the
tests that read them are skipped. The workflow's tests also read two small synthetic lines stored
in `tests/lines` as sigpipe writes them, their truths made from their descriptions by the tests
(SPECFEM2D takes minutes to model one: `scripts/test_lines.py` makes them again).

## License

Copyright (c) 2026 J. Cunha Teixeira. GNU Affero General Public License v3.0 or later (see
`LICENSE`).
