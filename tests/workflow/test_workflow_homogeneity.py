"""paco.workflow is homogeneous, as sigpipe and synthlines are: one kind of data class, sigpipe's
Model (no dataclass, no other pydantic BaseModel, no NamedTuple)."""

import ast
from pathlib import Path

import paco.workflow

SOURCE = Path(paco.workflow.__file__).parent


def _other_kinds(path: Path) -> list[str]:
    found: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module in {"dataclasses", "pydantic"}:
            found += [
                f"{node.lineno} {one.name}"
                for one in node.names
                if one.name in {"dataclass", "BaseModel"}
            ]
        elif isinstance(node, ast.ClassDef):
            bases = {ast.unparse(one) for one in node.bases}
            if bases & {"NamedTuple", "typing.NamedTuple"}:
                found.append(f"{node.lineno} {node.name}, a NamedTuple")
    return [f"{path.relative_to(SOURCE)}:{one}" for one in found]


def test_one_kind_of_data_class() -> None:
    found = [one for path in sorted(SOURCE.rglob("*.py")) for one in _other_kinds(path)]
    assert found == []
