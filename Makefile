.PHONY: lint format format-check typecheck test privacy-check package-check check install-hooks live-smoke

# The check commands live in lefthook.yml's `check` group; the check targets only call it. One --job per call: lefthook
# fails on an unknown name only when nothing else matches.
# Unset so that a variable left in the shell cannot drop a job, or the whole group, and still exit 0.
CHECK := env -u LEFTHOOK -u LEFTHOOK_EXCLUDE -u LEFTHOOK_CONFIG uv run --locked lefthook run check

lint:
	$(CHECK) --job ruff-check
	$(CHECK) --job repo-rules
	$(CHECK) --job shell
	$(CHECK) --job zizmor

format:
	uv run --locked ruff format .

format-check:
	$(CHECK) --job ruff-format

typecheck:
	$(CHECK) --job pyrefly

# Only the command line sets it (CI's Linux job does), never a variable left in the shell.
PYTEST_ARGS :=

test:
	uv run --locked pytest -n auto --cov $(PYTEST_ARGS)

privacy-check:
	$(CHECK) --job private

package-check:
	$(CHECK) --job package

check:
	$(CHECK)
	$(MAKE) test

# Opt-in, networked, never in `check` or CI; prints to the terminal only.
live-smoke:
	uv run --locked python -P scripts/live_smoke.py

# --force: lefthook is the only installer, and without it a leftover pre-commit.old stops the install. It would also
# write into a core.hooksPath folder, which other repositories may share.
install-hooks:
	@! git config core.hooksPath >/dev/null || { echo 'core.hooksPath is set; unset it, then run this again' >&2; exit 1; }
	uv run --locked lefthook install --force
