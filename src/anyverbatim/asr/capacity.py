"""Whether this Mac can run the Cohere engine, which needs 2.6 GB of disk and more memory than Whisper alone."""

import importlib
import logging
import shutil
from pathlib import Path
from typing import Protocol, cast

from anyverbatim import mlx_worker
from anyverbatim.asr.protocol import EngineDef

log = logging.getLogger(__name__)

_GIB = 1024**3
# The worker holds Cohere and Whisper together.
MEMORY_BYTES = 10 * _GIB
# The model plus room to write it.
DISK_BYTES = 4 * _GIB
_WEIGHTS = "model.safetensors"


class _Hub(Protocol):
    def try_to_load_from_cache(self, repo_id: str, filename: str, *, revision: str) -> object: ...

    def snapshot_download(self, repo_id: str, *, revision: str) -> str: ...


class _Constants(Protocol):
    HF_HUB_CACHE: str


class _Transport(Protocol):
    HTTPError: type[Exception]


def why_not(definition: EngineDef, memory_cap_bytes: int | None) -> str | None:
    """Return why `definition` cannot run here, or None once its model is in the Hugging Face cache.

    A missing model is downloaded now, so that a Mac with no network or no room is found before the decode starts.
    """
    cap = memory_cap_bytes or mlx_worker.default_memory_cap_bytes()
    if cap < MEMORY_BYTES:
        return (
            f"it needs {MEMORY_BYTES // _GIB} GiB for the speech worker and the cap is {cap / _GIB:.1f} GiB "
            "([asr] memory_cap_gib)"
        )
    spec = definition.spec
    hub = cast("_Hub", importlib.import_module("huggingface_hub"))
    if isinstance(hub.try_to_load_from_cache(spec.repo, _WEIGHTS, revision=spec.revision), str):
        return None
    cache = Path(cast("_Constants", importlib.import_module("huggingface_hub.constants")).HF_HUB_CACHE)
    volume = next(path for path in (cache, *cache.parents) if path.exists())
    free = shutil.disk_usage(volume).free
    if free < DISK_BYTES:
        return f"its model needs {DISK_BYTES // _GIB} GiB free in {cache} and there are {free / _GIB:.1f}"
    log.warning("downloading %s once (2.6 GB)", spec.repo)
    transport = cast("_Transport", importlib.import_module("httpx2"))
    try:
        hub.snapshot_download(spec.repo, revision=spec.revision)
    # A broken transfer raises httpx2's errors over HTTP and RuntimeError from the Xet client.
    except (OSError, RuntimeError, transport.HTTPError) as exc:
        return f"its model {spec.repo} could not be downloaded ({type(exc).__name__})"
    return None
