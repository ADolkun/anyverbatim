import re
import subprocess
import sys
from pathlib import Path

import check_private
import pytest

SCRIPT = Path(check_private.__file__)


@pytest.mark.parametrize(
    "line",
    [
        "path = '/Users/jane/projects/x'",
        "cd /home/bob/work",
        "# Netscape HTTP Cookie File",
        "SAPISID=abc123",
        ".youtube.com\tTRUE\t/\tTRUE\t0\t__Secure-3PSID\tabc",
        "LOGIN_INFO\tvalue",
        "curl -b __Secure-1PSID=xyz",
    ],
)
def test_flags_private_lines(line: str) -> None:
    assert check_private.match_line(line) is not None


@pytest.mark.parametrize(
    "line",
    [
        "/Users/Shared/cache",
        "/Users/you/project",
        "/Users/example/project",
        "/home/user/.config",
        "see ~/.local/share/anyverbatim/eval",
        "The SAPISID cookie is never logged",
        "MY_SSID=1",
        "ordinary prose",
    ],
)
def test_allows_generic_lines(line: str) -> None:
    assert check_private.match_line(line) is None


def test_names_matched_pattern() -> None:
    assert check_private.match_line("/Users/jane/x") == "home-path"
    assert check_private.match_line("# Netscape HTTP Cookie File") == "netscape-cookie-header"


def test_extra_patterns_apply() -> None:
    extra = check_private.parse_patterns("# comment\n\nsecret-title\n")
    assert extra[0][0] == "local-pattern-1"
    assert check_private.match_line("a secret-title here", extra) == "local-pattern-1"
    assert check_private.match_line("a secret-title here") is None


def test_parse_patterns_skips_comments_and_blanks() -> None:
    parsed = check_private.parse_patterns("# c\n\n  \nfoo\nbar\n")
    assert [pattern.pattern for _, pattern in parsed] == ["foo", "bar"]


def test_scan_text_reports_line_numbers() -> None:
    hits = list(check_private.scan_text("f.txt", "ok\n/home/bob/x\nok\n"))
    assert [(path, number, name) for path, number, name, _ in hits] == [("f.txt", 2, "home-path")]


def test_parse_added_lines_tracks_new_line_numbers() -> None:
    diff = (
        "diff --git a/a.txt b/a.txt\n"
        "--- a/a.txt\n"
        "+++ b/a.txt\n"
        "@@ -1,0 +5,2 @@\n"
        "+first\n"
        "+second\n"
        "@@ -9 +12 @@\n"
        "-old\n"
        "+new\n"
        "diff --git a/gone.txt b/gone.txt\n"
        "--- a/gone.txt\n"
        "+++ /dev/null\n"
        "@@ -1 +0,0 @@\n"
        "-removed"
    )
    assert list(check_private.parse_added_lines(diff)) == [
        ("a.txt", 5, "first"),
        ("a.txt", 6, "second"),
        ("a.txt", 12, "new"),
    ]


def run_script(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=cwd, capture_output=True, text=True, check=False)


def test_cli_paths_mode_exit_codes_and_output(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    dirty = tmp_path / "dirty.txt"
    dirty.write_text("ok\n/Users/jane/" + "x" * 200 + "\n")
    clean = tmp_path / "clean.txt"
    clean.write_text("nothing here\n")
    binary = tmp_path / "blob.bin"
    binary.write_bytes(b"\0/Users/jane/x")

    bad = run_script(str(dirty), cwd=tmp_path)
    assert bad.returncode == 1
    first = bad.stdout.splitlines()[0]
    assert re.match(rf"{re.escape(str(dirty))}:2: matched home-path: ", first)
    assert len(first.split("matched home-path: ", 1)[1]) <= check_private.MAX_SHOWN

    assert run_script(str(clean), cwd=tmp_path).returncode == 0
    refused = run_script(str(binary), cwd=tmp_path)
    assert refused.returncode == 1
    assert "matched binary-file" in refused.stdout


def test_cli_reads_local_patterns_file(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".git" / "info").mkdir(exist_ok=True)
    (tmp_path / ".git" / "info" / "private-patterns").write_text("# c\nneedle-\\d+\n")
    target = tmp_path / "f.txt"
    target.write_text("has needle-42 inside\n")
    result = run_script(str(target), cwd=tmp_path)
    assert result.returncode == 1
    assert "matched local-pattern-1" in result.stdout


@pytest.mark.parametrize("mode", ["--staged", "--all-tracked"])
@pytest.mark.parametrize(
    ("name", "data", "refusal"),
    [
        ("clip.m4a", b"\0\0ftypM4A", "media-file"),
        ("clip.WAV", b"RIFF", "media-file"),
        ("photo.png", b"\x89PNG", "media-file"),
        ("blob.dat", b"a\0b", "binary-file"),
        ("latin1.txt", b"caf\xe9", "binary-file"),
        ("notes.vtt", "WEBVTT\n你好\n".encode(), None),
        ("empty.py", b"", None),
    ],
)
def test_a_media_or_binary_file_is_refused_whole(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str,
    name: str,
    data: bytes,
    refusal: str | None,
) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / name).write_bytes(data)
    subprocess.run(["git", "-C", str(tmp_path), "add", "-f", name], check=True)
    monkeypatch.chdir(tmp_path)
    assert check_private.main([mode]) == (refusal is not None)
    assert capsys.readouterr().out == ("" if refusal is None else f"{name}:0: matched {refusal}: \n")


def test_a_listed_binary_is_let_through(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "icon.png").write_bytes(b"\x89PNG")
    monkeypatch.setitem(check_private.ALLOWED_BINARIES, "icon.png", "the README's icon")
    monkeypatch.chdir(tmp_path)
    assert check_private.main(["icon.png"]) == 0


@pytest.mark.parametrize("mode", ["--staged", "--all-tracked"])
@pytest.mark.parametrize(
    ("path", "line", "found"),
    [
        ("evals/results/a.md", "see https://www.youtube.com/watch?v=x", "video-address"),
        ("evals/results/a.md", "youtu.be/x", "video-address"),
        ("evals/results/a.md", "youtube-nocookie.com/embed/x", "video-address"),
        ("evals/results/a.json", '{"id": "Abc1-Def_gH"}', "video-id"),
        ("evals/results/a.md", "clip `aB3defGhIjk` won", "video-id"),
        ("evals/results/a.md", "clip aBcDefGhIjK won", "video-id"),
        ("evals/results/a.md", "yt-aB3defGhIjk and", "video-id"),
        ("evals/results/a.md", "_aB3defGhIjk_", "video-id"),
        ("evals/results/a.md", "https://i.ytimg.com/vi/x/hq.jpg", "video-address"),
        ("evals/results/a.md", "https://www.youtube.com/?v=x", "video-address"),
        ("evals/results/a.md", "Transcripts and ConfigError", None),
        ("evals/results/a.md", "AbCdEfGhIjK", "video-id"),
        ("evals/results/a.md", "AbcdE-fgHiJ", "video-id"),
        ("evals/results/a.md", "see asr-aB3defGhIjk", "video-id"),
        ("evals/results/a.md", "go?to=watch%3Fv%3DaB3defGhIjk", "video-id"),
        ("evals/results/a.json", r'{"note": "clip\naB3defGhIjk"}', "video-id"),
        ("evals/results/a.md", "https%3A%2F%2Fyoutu.be%2Fx", "video-address"),
        ("evals/results/a.md", "https://i.ytimg.com/vi/aBcDefGhIjK/hq.jpg", "video-address"),
        ("evals/results/a.md", "asr-2026-11-13 before-2026 --no-diarize Judge-human", None),
        ("evals/results/a.md", "R8008_M8013 and LLMResponse, l-qwen35-9b, community-1, zh-01", None),
        ("evals/results/a.md", "Abc123Def456 is twelve long", None),
        ("docs/a.md", "clip `aB3defGhIjk` at youtu.be/x", None),
    ],
)
def test_eval_results_name_no_video(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str,
    path: str,
    line: str,
    found: str | None,
) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    target = tmp_path / path
    target.parent.mkdir(parents=True)
    target.write_text(line + "\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", path], check=True)
    monkeypatch.chdir(tmp_path)
    assert check_private.main([mode]) == (found is not None)
    out = capsys.readouterr().out
    assert found is None or f"{path}:1: matched {found}: " in out
    assert ("add it to ID_SHAPED" in out) == (found is not None)


@pytest.mark.parametrize("mode", ["--staged", "--all-tracked"])
@pytest.mark.parametrize("name", ["aB3defGhIjk", "asr-aB3defGhIjk", "AbCdEfGhIjK"])
def test_eval_result_file_names_name_no_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], mode: str, name: str
) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    target = tmp_path / f"evals/results/{name}.md"
    target.parent.mkdir(parents=True)
    target.write_text("clean\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "evals"], check=True)
    monkeypatch.chdir(tmp_path)
    assert check_private.main([mode]) == 1
    assert f"evals/results/{name}.md:0: matched video-id" in capsys.readouterr().out
