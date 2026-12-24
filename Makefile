.PHONY: lint format format-check typecheck test privacy-check package-check check install-hooks live-smoke

# The commands live in lefthook.yml's `check` group; these targets only call it. One --job per call: lefthook
# fails on an unknown name only when nothing else matches.
CHECK := uv run --locked lefthook run check

lint:
	$(CHECK) --job ruff-check
	$(CHECK) --job zizmor

format:
	uv run --locked ruff format .

format-check:
	$(CHECK) --job ruff-format

typecheck:
	$(CHECK) --job pyrefly

test:
	uv run --locked pytest -n auto --cov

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

# --force: lefthook is the only installer, and without it a leftover pre-commit.old stops the install.
install-hooks:
	uv run --locked lefthook install --force
