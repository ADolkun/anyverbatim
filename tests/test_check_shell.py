import subprocess
from pathlib import Path

import check_shell
import pytest

CLEAN = '#!/bin/sh\necho "$1"\n'
# One fault for each tool, so that neither can stand in for the other.
FAULTS = {"shellcheck": "#!/bin/sh\necho $1\n", "shfmt": '#!/bin/sh\nif true; then\necho "$1"\nfi\n'}


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True)
    return tmp_path


def write(path: str, text: str, *, tracked: bool) -> None:
    file = Path(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text, encoding="utf-8")
    if tracked:
        subprocess.run(["git", "add", "--force", "--", path], check=True)


@pytest.mark.parametrize("tracked", [True, False], ids=["tracked", "untracked"])
@pytest.mark.parametrize("name", ["tools/planted.sh", "tools/planted"])
@pytest.mark.parametrize("fault", FAULTS)
def test_a_fault_fails_and_names_the_file(
    repo: Path, capfd: pytest.CaptureFixture[str], fault: str, name: str, *, tracked: bool
) -> None:
    write("clean.sh", CLEAN, tracked=True)
    write(name, FAULTS[fault], tracked=tracked)

    assert check_shell.main() == 1
    assert name in capfd.readouterr().out


def test_clean_scripts_pass(repo: Path) -> None:
    write("one.sh", CLEAN, tracked=True)
    write("two", CLEAN, tracked=False)

    assert sorted(check_shell.shell_files()) == ["one.sh", "two"]
    assert check_shell.main() == 0


def test_a_repository_without_scripts_passes(repo: Path) -> None:
    write("notes.txt", "echo $1\n", tracked=True)

    assert check_shell.main() == 0


@pytest.mark.parametrize(
    "line",
    ["#!/bin/sh", "#!/bin/bash -e", "#! /bin/dash", "#!/usr/bin/env bash", "#!/usr/bin/env -S sh -e", "#!/bin/sh\r"],
)
def test_a_script_is_known_by_its_first_line(repo: Path, line: str) -> None:
    write("hook", f"{line}\n", tracked=False)

    assert check_shell.shell_files() == ["hook"]


@pytest.mark.parametrize("line", ["#!/usr/bin/env python3", "#!/bin/zsh", "#!/usr/bin/fish", "echo '#!/bin/sh'", ""])
def test_another_first_line_is_no_shell_script(repo: Path, line: str) -> None:
    write("hook", f"{line}\n", tracked=False)

    assert check_shell.shell_files() == []


def test_what_is_not_a_script_of_ours_is_left_out(repo: Path) -> None:
    Path(".gitignore").write_text("ignored.sh\n", encoding="utf-8")
    write("ignored.sh", FAULTS["shellcheck"], tracked=False)
    write("deleted.sh", FAULTS["shellcheck"], tracked=True)
    Path("deleted.sh").unlink()
    write("target.bash", CLEAN, tracked=True)
    Path("link.sh").symlink_to("target.bash")
    for generated in check_shell.GENERATED:
        write(generated, FAULTS["shellcheck"], tracked=True)

    assert check_shell.shell_files() == ["target.bash"]


def test_neither_an_rc_file_nor_the_environment_switches_a_rule_off(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Path(".shellcheckrc").write_text("disable=SC2086\n", encoding="utf-8")
    monkeypatch.setenv("SHELLCHECK_OPTS", "--exclude=SC2086")
    write("planted.sh", FAULTS["shellcheck"], tracked=False)

    assert check_shell.main() == 1
