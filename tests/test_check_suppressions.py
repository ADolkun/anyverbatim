import subprocess
from pathlib import Path

import check_suppressions
import pytest


@pytest.mark.parametrize(
    "source",
    [
        "x = 1  # pyrefly: ignore\n",
        "x = 1  #pyrefly:ignore\n",
        "x = 1  ## pyrefly:  ignore\n",
        "x = 1  # why  # pyrefly: ignore\n",
        "x = 1  # pyrefly: ignore because\n",
        "x = 1  # pyrefly: ignore, then more\n",
        "x = 1  # pyrefly: ignore[]\n",
        "x = 1  # pyrefly: ignore-errors\n",
        "x = 1  # pyrefly: ignore-errors[bad-return]\n",
        "# pyrefly: ignore\nx = 1\n",
        "# pyrefly: ignore-errors\nx = 1\n",
        "def f() -> None:\n    x = 1  # pyrefly: ignore\n",
        "values = [\n    1,  # pyrefly: ignore\n]\n",
    ],
)
def test_flags_a_suppression_without_a_kind(source: str) -> None:
    assert list(check_suppressions.blanket_suppressions(source.encode()))


@pytest.mark.parametrize(
    "source",
    [
        "x = 1  # pyrefly: ignore[bad-return]\n",
        "x = 1  # pyrefly: ignore [bad-return]\n",
        "x = 1  # pyrefly: ignore[bad-return, unused-ignore]  # why\n",
        "# pyrefly: ignore[untyped-import]\nimport x\n",
        'x = "# pyrefly: ignore"\n',
        'x = """\n# pyrefly: ignore\n"""\n',
        "x = 1  # a pyrefly: ignore that Pyrefly does not read\n",
        "x = 1  # pyrefly : ignore\n",
        "x = 1  # PYREFLY: IGNORE\n",
        "x = 1  #: pyrefly: ignore\n",
    ],
)
def test_passes_named_kinds_and_text_that_suppresses_nothing(source: str) -> None:
    assert not list(check_suppressions.blanket_suppressions(source.encode()))


def test_main_reports_the_line_and_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "module.py"
    path.write_text("x = 1\ny = 2  # pyrefly: ignore\n", encoding="utf-8")

    assert check_suppressions.main([str(path)]) == 1
    assert f"{path}:2: ignore on the line, by kind" in capsys.readouterr().out


def test_all_tracked_scans_what_git_tracks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "bad.py").write_text("x = 1  # pyrefly: ignore\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    assert check_suppressions.main(["--all-tracked"]) == 0
    subprocess.run(["git", "add", "bad.py"], check=True)
    assert check_suppressions.main(["--all-tracked"]) == 1


def test_needs_something_to_scan() -> None:
    with pytest.raises(SystemExit):
        check_suppressions.main([])
