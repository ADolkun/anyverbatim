import re
import sys
import tomllib
from itertools import chain
from pathlib import Path

ROOT = Path(__file__).parents[1]
# Both engine libraries require the MLX release they run on, so it is left to them.
INDIRECT = {"mlx"}


def test_every_library_loaded_by_name_is_declared() -> None:
    """Deptry reads import statements only, so it cannot see what `importlib.import_module` loads."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    requirements = [*project["dependencies"], *chain.from_iterable(project["optional-dependencies"].values())]
    declared = {re.split(r"[^A-Za-z0-9._-]", line, maxsplit=1)[0].replace("-", "_") for line in requirements}
    loaded = {
        name
        for source in (ROOT / "src").rglob("*.py")
        for name in re.findall(r'import_module\(\s*"(\w+)', source.read_text(encoding="utf-8"))
    }

    assert "mlx_audio" in loaded
    assert loaded - declared - sys.stdlib_module_names - INDIRECT - {"anyverbatim"} == set()
