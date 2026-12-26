"""Run shellcheck and shfmt on the shell scripts git does not ignore, found by suffix or first line."""

import os
import re
import subprocess
import sys
import sysconfig
from pathlib import Path

SHEBANG = re.compile(rb"#!.*[/ ](ba|da)?sh([ \t\r\n]|$)")
# `stack-intel init` writes it, as one-line commands that neither tool passes, and replaces it on an upgrade only
# while it is byte for byte as a release wrote it.
GENERATED = frozenset({".lefthook/pre-push/stack-intel-doc-check"})
# A .shellcheckrc above the checkout or in the home folder, or SHELLCHECK_OPTS, could switch rules off.
TOOLS = (("shellcheck", "--norc"), ("shfmt", "-d", "-i", "2", "-ci"))


def is_shell(path: Path) -> bool:
    # A link is skipped: what it points to is checked under its own name. A deleted file is still listed.
    if path.is_symlink() or not path.is_file():
        return False
    if path.suffix in {".sh", ".bash"}:
        return True
    with path.open("rb") as file:
        return SHEBANG.match(file.readline(200)) is not None


def shell_files() -> list[str]:
    command = ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--deduplicate"]
    listed = subprocess.run(command, capture_output=True, check=True).stdout.decode(errors="surrogateescape")
    return [name for name in listed.split("\0") if name and name not in GENERATED and is_shell(Path(name))]


def main() -> int:
    files = shell_files()
    if not files:
        return 0
    # The locked tools beside this interpreter: a bare name could find another release on PATH.
    scripts = Path(sysconfig.get_path("scripts"))
    env = {name: value for name, value in os.environ.items() if name != "SHELLCHECK_OPTS"}
    codes = [
        subprocess.run([scripts / tool, *options, "--", *files], env=env, check=False).returncode
        for tool, *options in TOOLS
    ]
    return int(any(codes))


if __name__ == "__main__":
    sys.exit(main())
