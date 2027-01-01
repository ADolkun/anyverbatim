# AGENTS.md — anyverbatim
Lean contract for coding agents. Keep it short; link to docs for detail.

## Purpose
`anyverbatim` turns YouTube videos and the user's own recordings (audio and video files, iPhone Voice Memos) into verified, timestamped transcripts for LLM context. It uses the user's own browser login for Premium and members-only videos, runs ASR locally on Apple Silicon (MLX), and focuses on Mandarin and English. v1 is transcript-only. It is published publicly and consumed as a library by other applications.

## Principles
- **Accuracy over speed.** Never trade transcript quality for runtime.
- **Fail loud.** Never silently fall back to a weaker path or to an anonymous session; raise a clear, actionable error.
- **Local-first.** ASR runs locally. Cookies never leave the machine and are never logged or printed.
- **Resume-safe and idempotent.** Reuse verified artifacts and write them atomically (temp file plus replace).

## Privacy (public repo)
- Never commit personal data, absolute home paths, cookies, transcripts, or the IDs or titles of members-only videos.
- Eval data lives outside the repo at `ANYVERBATIM_EVAL_DIR` (default `~/.local/share/anyverbatim/eval`).
- Run `make install-hooks` once per clone; it installs the lefthook hooks from `lefthook.yml`. The pre-commit hook and `make privacy-check` run `scripts/check_private.py`, which also reads extra local patterns from the untracked `.git/info/private-patterns`.
- Use obviously fake fixtures and placeholder paths.

## Toolchain
- Use `uv`; run everything as `uv run ...`. Do not assume a bare `python`.
- Python 3.14. Ruff checks every rule (each opt-out in `pyproject.toml` says why) and formats; pyrefly runs strict on source and tests, and its warnings fail too. Pytest runs in strict mode with warnings as errors.
- Shell scripts, those found by their first line too, pass shellcheck and `shfmt -i 2 -ci` (`scripts/check_shell.py`).
- Fix a finding rather than silence it.
- Keep `timeout` and `gtimeout` out of the repository's scripts: macOS before 27.2 has neither.
- Source lives in `src/anyverbatim/`; the public API must stay typed (`py.typed`).

## Verification
`make check` must pass before a task is done: the `check` group in `lefthook.yml`, which the pre-push hook also runs, then pytest in parallel with a 96% coverage floor. CI runs it on Linux (arm64) behind one required check, `CI gate`. A test that needs macOS carries `@pytest.mark.macos`: our pull requests do not run it on GitHub, so `check` runs those on a Mac, at every push and at landing. Keep them safe to run beside another run, and quick. main and Dependabot's pull requests run the whole suite on a GitHub Mac, with the 96% floor. When GitHub has no Mac for one of these runs, `.github/workflows/rerun-missing-mac.yml` starts the job again, up to twenty attempts: leave that red commit to it, and cancel the run to end the attempts. After the twentieth attempt, or when the re-run workflow itself failed, it needs `gh run rerun <run> --failed`. Every line, old ones included, also passes the shared strict rules (`uv run --locked python .standards/new_lines.py`); never edit `.standards/`. A ruff or pyrefly opt-out goes in `pyproject.toml`, with its reason above it, and the strict run takes it from there (size limits apart, which still hold for new lines); `.standards.toml` `[[off]]` is for what that file cannot say. (That run judges size limits on new lines only; `ruff check` holds them everywhere.) Rules of this repo's own are ast-grep rules in `lint/`, each with its tests. Run the narrowest checks while iterating.

## Conventions
- Conventional commits. No AI attribution and no `Co-Authored-By` trailers.
- Comments explain why, never what.
- The public API is `anyverbatim.__all__` plus `anyverbatim.errors|contract|config` ([docs/library.md](docs/library.md)); `tests/test_public_api.py` pins it, so change it deliberately and list a break in the docs.
- Tests are offline: stub yt-dlp, network, and models. Use temporary directories. A test that connects or looks up a name beyond loopback fails and names the host, from a child process too if it honours the proxy variables (limits: `tests/no_network.py`).
- Tests run in random order, and the output names the seed. `uv run --locked pytest --randomly-seed=N`, without `-n`, repeats that order in one process. A failure from a `-n` run may depend on which tests shared a worker: if it does not repeat, run the failing test alone.

## Shared checkouts
Several agents may share one checkout. Never run `git reset`, `git stash`, `git checkout --`, `git restore`, or `git clean`; they silently destroy other agents' uncommitted work. Read an earlier version with `git show <rev>:<path>`. Edits in files outside your assignment belong to someone else: leave them and scope your checks to your own files.

<!-- stack-intel:begin agents -->

## Which tool answers what

- Which classes implement a Python Protocol, and the near misses: stack-intel `protocol_implementers`.
- Whether docs and agent files still match the code: `uvx -p 3.14 'stack-intel[locked]@latest' doc-check`.
- What a change touches in docs and agent files: `uvx -p 3.14 'stack-intel[locked]@latest' doc-impact`.
- Definitions, references and callers of a Python name in repository files: stack-intel `symbol_resolve`, `symbol_refs`. Rename impact, types of expressions, errors while editing, every other language and installed packages: LSP.
- LSP needs the Claude Code code-intelligence plugins for Python; confirm a no-references answer with `rg`.
- If uv finds no solution for `stack-intel[locked]`, use `uvx -p 3.14 stack-intel@latest`.
- A known identifier or literal: `rg` with a path.

<!-- stack-intel:end agents -->
