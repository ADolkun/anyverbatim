import importlib
from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol, cast

from anyverbatim.asr.audio import SAMPLE_RATE, Audio
from anyverbatim.asr.chunks import DEFAULT_VAD_PARAMS, SILERO_REPO, SILERO_REVISION, Region, VadParams
from anyverbatim.errors import DependencyError

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

__all__ = ["DEFAULT_VAD_PARAMS", "SILERO_REPO", "SILERO_REVISION", "VadParams", "load_detector", "speech_regions"]


class _SileroModel(Protocol):
    def get_speech_timestamps(self, audio: object, **kwargs: object) -> list[dict[str, float]]: ...


def load_detector(params: VadParams = DEFAULT_VAD_PARAMS) -> Callable[[NDArray[np.float32]], list[Region]]:
    """Load the voice detector once and return what finds the speech in 16 kHz samples.

    Regions are in seconds, already padded by `params.speech_pad_ms`.
    """
    try:
        vad = importlib.import_module("mlx_audio.vad")
    except ImportError as exc:
        raise DependencyError("install anyverbatim[asr]") from exc
    model = cast("_SileroModel", vad.load(SILERO_REPO, revision=SILERO_REVISION))

    def detect(samples: NDArray[np.float32]) -> list[Region]:
        stamps = model.get_speech_timestamps(
            samples,
            sample_rate=SAMPLE_RATE,
            threshold=params.threshold,
            min_speech_duration_ms=params.min_speech_ms,
            min_silence_duration_ms=params.min_silence_ms,
            speech_pad_ms=params.speech_pad_ms,
            return_seconds=True,
        )
        return [Region(float(stamp["start"]), float(stamp["end"])) for stamp in stamps]

    return detect


def speech_regions(audio: Audio, params: VadParams = DEFAULT_VAD_PARAMS) -> list[Region]:
    """Speech regions of `audio` in seconds, as `load_detector` finds them."""
    return load_detector(params)(audio.slice())
