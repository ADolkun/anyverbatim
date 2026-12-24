"""Refuse a Pyrefly suppression comment that names no error kind, and any file-wide `ignore-errors`.

Pyrefly reads a bare one, or one followed by words, as covering every error on the line or, at the top of a file, the
whole file. Neither Pyrefly nor Ruff reports it.
"""

from __future__ import annotations

import argparse
import io
import re
import subprocess
import sys
import tokenize
from collections.abc import Iterator, Sequence
from pathlib import Path

_KIND = r"[a-z0-9-]+"
# Pyrefly honours a space before the bracket, so this does too.
_BLANKET = re.compile(rf"#\s*pyrefly:\s*ignore(?!\s*\[\s*{_KIND}(?:\s*,\s*{_KIND})*\s*\])")


def blanket_suppressions(source: bytes) -> Iterator[tuple[int, str]]:
    """Yield (line number, comment) for each comment that suppresses without naming a kind."""
    for token in tokenize.tokenize(io.BytesIO(source).readline):
        if token.type == tokenize.COMMENT and _BLANKET.search(token.string):
            yield token.start[0], token.string


def _tracked_files() -> list[Path]:
    listed = subprocess.run(["git", "ls-files", "-z", "*.py", "*.pyi"], check=True, capture_output=True)  # noqa: S607  # git is resolved from PATH
    return [path for name in listed.stdout.decode().split("\0") if name and (path := Path(name)).is_file()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-tracked", action="store_true", help="scan every tracked Python file")
    parser.add_argument("paths", nargs="*", type=Path, help="files to scan")
    args = parser.parse_args(argv)
    if args.all_tracked == bool(args.paths):
        parser.error("choose --all-tracked or file paths")

    found = False
    for path in _tracked_files() if args.all_tracked else args.paths:
        for number, comment in blanket_suppressions(path.read_bytes()):
            found = True
            print(f"{path}:{number}: ignore on the line, by kind, as in `pyrefly: ignore[kind]`: {comment}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
