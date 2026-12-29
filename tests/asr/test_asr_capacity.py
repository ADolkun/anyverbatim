"""Whether the Cohere engine can run, with a stubbed Hugging Face Hub and disk."""

import importlib
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest

from anyverbatim.asr import capacity, registry

# The autouse fixture replaces the attribute for every test; this is the function itself.
WHY_NOT = capacity.why_not
ENOUGH = capacity.MEMORY_BYTES


class TransferError(Exception):
    pass


@dataclass
class Hub:
    cached: bool = False
    error: Exception | None = None
    downloads: list[str] = field(default_factory=list[str])

    def try_to_load_from_cache(self, repo_id: str, filename: str, *, revision: str) -> str | None:
        return f"/cache/{repo_id}/{revision}/{filename}" if self.cached else None

    def snapshot_download(self, repo_id: str, *, revision: str) -> str:
        if self.error is not None:
            raise self.error
        self.downloads.append(f"{repo_id}@{revision}")
        return "/cache"


def free_space(monkeypatch: pytest.MonkeyPatch, free: int) -> None:
    def usage(path: Path) -> SimpleNamespace:
        assert path.exists()
        return SimpleNamespace(free=free)

    monkeypatch.setattr(shutil, "disk_usage", usage)


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Hub:
    fake = Hub()
    constants = SimpleNamespace(HF_HUB_CACHE=str(tmp_path / "not" / "yet" / "there"))
    transport = SimpleNamespace(HTTPError=TransferError)
    modules = {"huggingface_hub": fake, "huggingface_hub.constants": constants, "httpx2": transport}
    monkeypatch.setattr(importlib, "import_module", modules.__getitem__)
    free_space(monkeypatch, capacity.DISK_BYTES)
    return fake


def why_not(cap: int | None = ENOUGH) -> str | None:
    return WHY_NOT(registry.get("c-lid"), cap)


def test_a_cached_model_needs_no_download_and_no_room(hub: Hub, monkeypatch: pytest.MonkeyPatch) -> None:
    hub.cached = True
    free_space(monkeypatch, 0)

    assert why_not() is None
    assert not hub.downloads


def test_a_missing_model_is_downloaded_before_the_decode(hub: Hub) -> None:
    spec = registry.get("c-lid").spec

    assert why_not() is None
    assert hub.downloads == [f"{spec.repo}@{spec.revision}"]


def test_a_full_disk_is_named_and_nothing_is_downloaded(hub: Hub, monkeypatch: pytest.MonkeyPatch) -> None:
    free_space(monkeypatch, capacity.DISK_BYTES - 1)

    reason = why_not()

    assert reason is not None
    assert "4 GiB free" in reason
    assert not hub.downloads


@pytest.mark.parametrize("error", [ConnectionError, RuntimeError, TransferError])
def test_a_failed_download_is_a_reason_not_a_crash(hub: Hub, error: type[Exception]) -> None:
    hub.error = error("broke off")

    reason = why_not()

    assert reason is not None
    assert f"could not be downloaded ({error.__name__})" in reason


def test_too_small_a_memory_cap_is_named_before_anything_is_looked_up(hub: Hub) -> None:
    reason = why_not(ENOUGH - 1)

    assert reason is not None
    assert "memory_cap_gib" in reason
    assert not hub.downloads


def test_the_default_cap_is_this_macs(hub: Hub, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(capacity.mlx_worker, "default_memory_cap_bytes", lambda: ENOUGH // 2)

    assert why_not(None) is not None
    assert not hub.downloads
