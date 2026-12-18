"""The prompts the model reads, in files: the agent's role, and the server's instructions (what
its tools make together). Their version, logged with every turn, is a hash of their text;
`tests/test_prompts.py` pins it, so that every change to a prompt is a reviewed one."""

from functools import cache
from hashlib import sha256
from importlib.resources import files

# Every prompt, by file name (without .md).
NAMES = ("role", "instructions")
# The pages of PAC the role sends the user to, by app, as PAC's menu names them: PAC's tests check
# they are its menu's, every page but its home and the agent's own.
PAC_PAGES: dict[str, tuple[str, ...]] = {
    "Processing": (
        "AI agent",
        "Active",
        "Passive",
        "Passive-active",
        "Dispersion picking",
        "Seismic inversion",
        "Petrophysical inversion",
        "Visualization",
    ),
    "Modeling": ("Drawing", "Visualization"),
}


@cache
def prompt(name: str) -> str:
    """The prompt `name` as the model reads it: the file's paragraphs and list items, each on
    one line (the file wraps them)."""
    text = (files(__package__) / f"{name}.md").read_text(encoding="utf-8")
    blocks = [block for block in text.split("\n\n") if block.strip()]
    return "\n\n".join(_unwrapped(block) for block in blocks)


def _unwrapped(block: str) -> str:
    """A paragraph on one line, or a list with each item on one line."""
    lines: list[str] = []
    for line in block.strip().splitlines():
        if line.startswith("- ") or not lines:
            lines.append(line.strip())
        else:
            lines[-1] += " " + line.strip()
    return "\n".join(lines)


@cache
def version() -> str:
    """The prompts' version: the first hex digits of a hash of every prompt as the model reads
    it."""
    texts = [prompt(name) for name in NAMES]
    digest = sha256("\0".join(texts).encode()).hexdigest()
    return f"prompts-{digest[:8]}"
