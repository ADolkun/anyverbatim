"""Block personal data from entering a public repository.

Scans added lines (``--staged``), tracked files (``--all-tracked``) or explicit
paths, and refuses media and binary files whole. Extra regexes come from the local, never-committed
``<git-common-dir>/info/private-patterns`` (shared by all worktrees) file.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from urllib.parse import unquote

MAX_SHOWN = 80

ALLOWED_HOME_USERS = frozenset({"Shared", "you", "example", "user", "username", "name"})

_HOME_PATH = re.compile(r"(?:/Users|/home)/([A-Za-z0-9._-]+)/")
_COOKIE_NAMES = r"(?:SAPISID|APISID|HSID|SSID|SID|__Secure-[13]PSID|__Secure-[13]PAPISID|LOGIN_INFO)"

BUILTIN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("netscape-cookie-header", re.compile(r"# Netscape HTTP Cookie File")),
    ("session-cookie", re.compile(rf"(?<![A-Za-z0-9_-]){_COOKIE_NAMES}(?:=|\t)")),
)

_HOME_PATH_NAME = "home-path"

# The only media or binary files the repository may hold, each with why.
ALLOWED_BINARIES: dict[str, str] = {}

_MEDIA_SUFFIXES = frozenset(
    ".aac .aif .aiff .amr .avi .bmp .caf .flac .gif .heic .jpeg .jpg .m4a .m4b .mkv .mov .mp3 .mp4 .ogg .opus .pdf "
    ".png .tif .tiff .wav .webm .webp .wma".split()
)

# Eval results name files by generic label only (evals/results/README.md), so no address or id belongs there.
_RESULTS = "evals/results/"
_VIDEO_ADDRESS = re.compile(
    r"(?i)(?:youtu\.be/|ytimg\.com/vi(?:_webp)?/"
    r"|youtube(?:-nocookie)?\.com/(?:watch|shorts|live|embed|vi?/|\S*[?&]v=))"
)
# A bare id is any eleven characters of an id's alphabet that are not plain words and numbers, so results may hold
# only those and what ID_SHAPED lists. The lookahead finds every window, a prefixed one included (asr-<id>).
_ID_WINDOW = re.compile(r"(?<![A-Za-z0-9])(?=([A-Za-z0-9_-]{11})(?![A-Za-z0-9]))")
_PLAIN = re.compile(r"[-_]*(?:[A-Z]?[a-z]+|\d+)(?:[-_]+(?:[A-Z]?[a-z]+|\d+))*[-_]*|[-_\d]+")
# A pasted redirect link or raw JSON glues a letter or digit to the front of an id.
_ESCAPE = re.compile(r"\\[ntr]")
# Tokens of an id's shape that are no video id, each with what it is.
ID_SHAPED: dict[str, str] = {
    "ANYVERBATIM": "the environment variable prefix",
    "ConfigError": "an exception class",
    "EVAL_CLIENT": "part of an environment variable",
    "LLMResponse": "a type of the public API",
    "R8001_M8004": "an AliMeeting meeting",
    "R8008_M8013": "an AliMeeting meeting",
    "R8009_M8019": "an AliMeeting meeting",
    "R8009_M8020": "an AliMeeting meeting",
    "l-qwen35-9b": "a local model's label",
}
_VIDEO_HINT = (
    "A video's address or id never goes into this public repository: name the file by a generic label. Only for a "
    "token that is no video id, or a public test video the repository already names on purpose, add it to ID_SHAPED "
    "in scripts/check_private.py with what it is."
)

# These files must spell out the patterns they test, so they would flag themselves.
SELF_EXEMPT = frozenset({"scripts/check_private.py", "tests/test_check_private.py"})


def match_line(line: str, extra: Sequence[tuple[str, re.Pattern[str]]] = ()) -> str | None:
    """Return the name of the first pattern the line matches, or None."""
    for found in _HOME_PATH.finditer(line):
        if found.group(1) not in ALLOWED_HOME_USERS:
            return _HOME_PATH_NAME
    for name, pattern in (*BUILTIN_PATTERNS, *extra):
        if pattern.search(line):
            return name
    return None


def scan_text(
    path: str, text: str, extra: Sequence[tuple[str, re.Pattern[str]]] = ()
) -> Iterator[tuple[str, int, str, str]]:
    """Yield (path, line number, pattern name, line) for every matching line."""
    for number, line in enumerate(text.splitlines(), start=1):
        name = _match(path, line, extra)
        if name is not None:
            yield path, number, name, line


def _match(path: str, line: str, extra: Sequence[tuple[str, re.Pattern[str]]]) -> str | None:
    """Name what a line of `path` holds that may not be there."""
    name = match_line(line, extra)
    if name is not None or not path.startswith(_RESULTS):
        return name
    readings = (line, _ESCAPE.sub(" ", unquote(line)))
    if any(_VIDEO_ADDRESS.search(text) for text in readings):
        return "video-address"
    tokens = (token for text in readings for token in _ID_WINDOW.findall(text))
    unlisted = any(token not in ID_SHAPED and not _PLAIN.fullmatch(token) for token in tokens)
    return "video-id" if unlisted else None


def _refusal(path: str, data: bytes) -> str | None:
    """Name why the whole file may not be tracked, or None for text."""
    if path in ALLOWED_BINARIES:
        return None
    if Path(path).suffix.lower() in _MEDIA_SUFFIXES:
        return "media-file"
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return "binary-file"
    return "binary-file" if b"\0" in data else None


def parse_patterns(text: str) -> list[tuple[str, re.Pattern[str]]]:
    """Parse a patterns file: one regex per line, ``#`` comments and blanks ignored."""
    patterns: list[tuple[str, re.Pattern[str]]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        patterns.append((f"local-pattern-{len(patterns) + 1}", re.compile(line)))
    return patterns


def parse_added_lines(diff: str) -> Iterator[tuple[str, int, str]]:
    """Yield (path, new line number, text) for each added line of a ``-U0`` diff."""
    path = ""
    number = 0
    for line in diff.splitlines():
        if line.startswith("+++ "):
            path = line[6:] if line.startswith("+++ b/") else ""
        elif line.startswith("@@"):
            hunk = re.search(r"\+(\d+)", line)
            number = int(hunk.group(1)) if hunk else 0
        elif line.startswith("+") and path:
            yield path, number, line[1:]
            number += 1


def _git(*args: str) -> bytes:
    return subprocess.run(["git", *args], check=True, capture_output=True).stdout  # noqa: S607  # git is resolved from PATH


def load_local_patterns() -> list[tuple[str, re.Pattern[str]]]:
    git_dir = Path(_git("rev-parse", "--git-common-dir").decode().strip())
    patterns_file = git_dir / "info" / "private-patterns"
    if not patterns_file.is_file():
        return []
    return parse_patterns(patterns_file.read_text(encoding="utf-8"))


def _scan_paths(
    paths: Iterable[Path], extra: Sequence[tuple[str, re.Pattern[str]]]
) -> Iterator[tuple[str, int, str, str]]:
    for path in paths:
        if not path.is_file():
            continue
        data = path.read_bytes()
        named = _match(path.as_posix(), path.as_posix(), ())
        if named is not None:
            yield str(path), 0, named, ""
        refused = _refusal(str(path), data)
        if refused is not None:
            yield str(path), 0, refused, ""
        elif b"\0" not in data:
            yield from scan_text(str(path), data.decode("utf-8", errors="replace"), extra)


def _scan_staged(extra: Sequence[tuple[str, re.Pattern[str]]]) -> Iterator[tuple[str, int, str, str]]:
    diff = _git("diff", "--cached", "-U0", "--no-color", "--no-ext-diff").decode("utf-8", errors="replace")
    for path, number, text in parse_added_lines(diff):
        if path in SELF_EXEMPT:
            continue
        name = _match(path, text, extra)
        if name is not None:
            yield path, number, name, text
    # A binary file adds no lines to the diff, so the staged blobs are read whole.
    for path in _git("diff", "--cached", "--name-only", "-z", "--diff-filter=ACMR").decode().split("\0"):
        if not path:
            continue
        named = _match(path, path, ())
        if named is not None:
            yield path, 0, named, ""
        refused = _refusal(path, _git("show", f":{path}"))
        if refused is not None:
            yield path, 0, refused, ""


def _tracked_files() -> list[Path]:
    names = _git("ls-files", "-z").decode().split("\0")
    return [Path(name) for name in names if name and name not in SELF_EXEMPT]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--staged", action="store_true", help="scan added lines of the staged diff")
    mode.add_argument("--all-tracked", action="store_true", help="scan every tracked text file")
    parser.add_argument("paths", nargs="*", type=Path, help="files to scan")
    args = parser.parse_args(argv)
    if not (args.staged or args.all_tracked or args.paths):
        parser.error("choose --staged, --all-tracked or file paths")

    extra = load_local_patterns()
    if args.staged:
        hits = _scan_staged(extra)
    elif args.all_tracked:
        hits = _scan_paths(_tracked_files(), extra)
    else:
        hits = _scan_paths(args.paths, extra)

    found = video = False
    for path, number, name, line in hits:
        found = True
        video = video or name.startswith("video-")
        shown = line.strip()[:MAX_SHOWN]
        print(f"{path}:{number}: matched {name}: {shown}")
    if video:
        print(_VIDEO_HINT)
    if found:
        print("Private data detected; remove it before committing.", file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
