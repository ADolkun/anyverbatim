"""Deterministic stand-in engine, named by dotted path (`fake_engine.create`) so the worker imports it lazily."""

import wave
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from anyverbatim.asr.protocol import AsrContext, EngineDef, EngineSpec, RawChunk
from anyverbatim.contract.models import Word

RATE = 16_000


def write_silence(path: Path, seconds: float) -> Path:
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(RATE)
        writer.writeframes(b"\x00\x00" * round(seconds * RATE))
    return path


def definition(max_chunk_s: float | None = 30.0, **variant: JsonValue) -> EngineDef:
    spec = EngineSpec("fake", "fake", "example/fake", "0" * 40, max_chunk_s, False, False, True, RATE)
    return EngineDef(spec, "fake_engine.create", {"language": "pass", **variant})


class FakeEngine:
    def __init__(self, variant: Mapping[str, JsonValue]) -> None:
        self.variant = variant
        self.calls = 0

    def _log(self, line: str) -> None:
        target = self.variant.get("calls_log")
        if isinstance(target, str):
            with Path(target).open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    def load(self) -> None:
        self._log("load")

    def transcribe(self, audio: NDArray[np.float32], *, language: str | None, context: AsrContext | None) -> RawChunk:
        samples = len(audio)
        self._log(f"transcribe {samples}")
        self.calls += 1
        if self.variant.get("fail_on_call") == self.calls:
            raise RuntimeError("fake decoder exploded")
        cap = bool(self.variant.get("hit_cap"))
        return RawChunk(
            text=f"{language or 'auto'}:{context.system_prompt if context else ''}:{samples}",
            language=language,
            generated_tokens=64 if cap else 5,
            max_tokens=64,
            confidence=0.9,
            words=(Word(text="a", start=0.0, end=0.5), Word(text="b", start=0.5, end=1.0, conf=0.8)),
        )

    def detect_language(self, audio: NDArray[np.float32]) -> Mapping[str, float]:
        self._log(f"detect {len(audio)}")
        heard = self.variant.get("heard")
        if not isinstance(heard, dict):
            return {"en": 1.0, "zh": 0.0}
        return {code: float(p) for code, p in heard.items() if isinstance(p, float)}

    def reread(self, audio: NDArray[np.float32]) -> str | None:
        self._log(f"reread {len(audio)}")
        text = self.variant.get("reread")
        return text if isinstance(text, str) else None


def create(spec: EngineSpec, variant: Mapping[str, JsonValue]) -> FakeEngine:
    return FakeEngine(variant)
