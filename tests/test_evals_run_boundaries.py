import json
import struct
from collections.abc import Sequence
from pathlib import Path

import pytest
from click.testing import CliRunner

from anyverbatim.asr.models import ChunkHypothesis
from anyverbatim.contract.models import Word
from anyverbatim.diarize.protocol import Diarization
from anyverbatim.text.punctuate import PunctuationResult
from evals import run_boundaries
from evals.recordings_corpus import Item, Reference
from evals.recordings_data import RefUtterance

FRAME_S = 0.01
# Whisper stamped 一 inside the question before it.
WORDS = (
    Word(text="多少", start=0.5, end=1.2),
    Word(text="一", start=1.2, end=1.6),
    Word(text="千", start=1.85, end=2.4),
    Word(text="页", start=2.4, end=2.8),
)
REFERENCE = (RefUtterance(0.5, 1.6, "A", "多少"), RefUtterance(1.8, 3.2, "B", "一千页"))


def diarization() -> Diarization:
    frames = 400
    values = [0.0] * (frames * 2)
    for channel, start, end in ((0, 0.0, 1.8), (1, 2.0, 4.0)):
        for frame in range(round(start / FRAME_S), round(end / FRAME_S)):
            values[frame * 2 + channel] = 0.9
    data = struct.pack(f"<{len(values)}e", *values)
    return Diarization(turns=(), threshold=0.5, frame_s=FRAME_S, frames=frames, channels=2, probs=data)


@pytest.fixture(autouse=True)
def stored(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    item = Item("alimeeting", "m1", tmp_path / "audio.wav", 4.0, "zh", Reference("", REFERENCE))
    row = ChunkHypothesis(
        hypothesis="w-runs-lid", file="m1", chunk=0, start=0.0, end=3.0, text="多少一千页", language="zh", words=WORDS
    )

    def rows(_layout: object, _hypothesis: str, items: Sequence[Item]) -> dict[str, list[ChunkHypothesis]]:
        return {i.id: [row] for i in items}

    def stored_diarization(_folder: Path, _file: str, _diarizer: str) -> Diarization:
        return diarization()

    def punctuated(texts: Sequence[str], **_kwargs: object) -> PunctuationResult:
        marked = tuple({"多少一": "多少？一"}.get(text, text) for text in texts)
        return PunctuationResult(texts=marked, edits=((),) * len(marked), failed=(), usage=())

    monkeypatch.setenv("ANYVERBATIM_EVAL_DIR", str(tmp_path))

    def items(_corpus: str, _only: Sequence[str]) -> list[Item]:
        return [item]

    monkeypatch.setattr(run_boundaries, "load_items", items)
    monkeypatch.setattr(run_boundaries, "finished_rows", rows)
    monkeypatch.setattr(run_boundaries, "load_diarization", stored_diarization)
    monkeypatch.setattr(run_boundaries, "punctuate", punctuated)


def test_each_rule_is_added_in_turn_and_counted_per_corpus_and_over_all() -> None:
    result = CliRunner().invoke(run_boundaries.main, ["--corpus", "alimeeting"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert list(report) == [
        f"{corpus} {name}" for name in ("stamped", "lag", "lag+carry") for corpus in ("alimeeting", "all")
    ]
    assert report["all stamped"] == report["alimeeting stamped"]
    # 一 is wrong until the carry rule: the later reading alone leaves it, since the asker still speaks over it.
    assert [report[f"all {name}"]["boundary"] for name in ("stamped", "lag", "lag+carry")] == ["1/2", "1/2", "0/2"]


def test_with_a_punctuator_the_carry_rule_is_measured_on_punctuated_sentences() -> None:
    counts = run_boundaries.measure(("alimeeting",), "sonnet")
    assert counts["all lag"]["boundary"] == (1, 2)
    assert counts["all lag+carry"]["boundary"] == (0, 2)
