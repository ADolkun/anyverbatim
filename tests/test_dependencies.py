import ast
import re
import sys
import tomllib
from collections.abc import Iterable
from itertools import chain
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
# Both engine libraries require the MLX release they run on, so it is left to them.
INDIRECT = {"mlx"}


def loaded_by_name(source: str) -> set[str]:
    """Return the top-level packages that `source` passes to `import_module` as a literal."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and node.args):
            continue
        func, first = node.func, node.args[0]
        called = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else None
        if called == "import_module" and isinstance(first, ast.Constant) and isinstance(first.value, str):
            names.add(first.value.split(".")[0])
    return names


def import_names(requirements: Iterable[str]) -> set[str]:
    """Return the import name of each requirement, taken to be its distribution name with underscores."""
    return {re.split(r"[^A-Za-z0-9._-]", line, maxsplit=1)[0].lower().replace("-", "_") for line in requirements}


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ('importlib.import_module("scipy")', {"scipy"}),
        ('importlib.import_module("scipy.signal").resample_poly', {"scipy"}),
        ('import_module("numpy")', {"numpy"}),
        (
            'def f():\n    return cast("X", importlib.import_module(\n        "mlx_whisper.audio"\n    ))',
            {"mlx_whisper"},
        ),
        ("importlib.import_module(name)", set[str]()),
        ("text = 'importlib.import_module(\"scipy\")'", set[str]()),
        ('# importlib.import_module("scipy")', set[str]()),
        ('other.load("scipy")', set[str]()),
    ],
)
def test_reads_the_literal_name_of_each_load(source: str, expected: set[str]) -> None:
    assert loaded_by_name(source) == expected


@pytest.mark.parametrize(
    ("requirement", "expected"),
    [
        ("scipy", "scipy"),
        ("numpy>=2.5", "numpy"),
        ("huggingface-hub>=2.4", "huggingface_hub"),
        ("mlx-audio[stt]==0.6.9", "mlx_audio"),
        ("yt-dlp[default,curl-cffi]>=2026.12.6", "yt_dlp"),
        ("PyYAML >= 6 ; sys_platform == 'darwin'", "pyyaml"),
        ("thing @ https://example.com/thing.whl", "thing"),
    ],
)
def test_reads_the_import_name_of_each_requirement(requirement: str, expected: str) -> None:
    assert import_names([requirement]) == {expected}


def test_every_library_loaded_by_name_is_declared() -> None:
    """Deptry reads import statements only, so it cannot see what `importlib.import_module` loads.

    Which extra declares a library is not checked, only that the core or some extra does.
    """
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    declared = import_names([*project["dependencies"], *chain.from_iterable(project["optional-dependencies"].values())])
    loaded = set[str]().union(
        *(loaded_by_name(path.read_text(encoding="utf-8")) for path in (ROOT / "src").rglob("*.py"))
    )

    assert "mlx_audio" in loaded
    assert loaded - declared - sys.stdlib_module_names - INDIRECT - {"anyverbatim"} == set()
