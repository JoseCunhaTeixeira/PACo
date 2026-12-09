"""PACo is homogeneous, as sigpipe is: one kind of data class, sigpipe's Model (no dataclass, no
other pydantic BaseModel, no NamedTuple). A class holding a live object, not data, is a stated
exception: its docstring says why."""

import ast
from pathlib import Path

import paco

SOURCE = Path(paco.__file__).parent
# The classes that hold live objects, by module and name: a stop's event, renewed for each answer.
LIVE = {"stopping.py:Signal"}


def _other_kinds(path: Path) -> list[str]:
    module = path.relative_to(SOURCE).as_posix()
    found: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.ClassDef) or f"{module}:{node.name}" in LIVE:
            continue
        decorators = {ast.unparse(one).split("(")[0] for one in node.decorator_list}
        bases = {ast.unparse(one) for one in node.bases}
        if decorators & {"dataclass", "dataclasses.dataclass"}:
            found.append(f"{node.lineno} {node.name}, a dataclass")
        if bases & {"BaseModel", "pydantic.BaseModel"}:
            found.append(f"{node.lineno} {node.name}, a BaseModel")
        if bases & {"NamedTuple", "typing.NamedTuple"}:
            found.append(f"{node.lineno} {node.name}, a NamedTuple")
    return [f"{module}:{one}" for one in found]


def test_one_kind_of_data_class() -> None:
    found = [one for path in sorted(SOURCE.rglob("*.py")) for one in _other_kinds(path)]
    assert found == []
