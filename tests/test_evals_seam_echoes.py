import json
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from recordings_fixture import make_meeting, spoken

from anyverbatim.asr.models import ChunkHypothesis
from anyverbatim.errors import ConfigError
from evals import seam_echoes
from evals.manifest import EVAL_DIR_ENV
from evals.recordings_corpus import asr_layout
from evals.recordings_data import RefUtterance
from evals.seam_echoes import duplicates, key, tail_echoes
from evals.store import Layout, write_rows

type Pieces = list[tuple[str, float, float]]

HOUR = 3600.0

WHOLE: Pieces = [
    (" Please", 0.0, 0.5),
    (" check", 0.5, 1.0),
    (" the", 1.0, 1.2),
    (" report.", 1.2, 1.9),
    (" report,", 1.9, 2.0),
    (" very", 3.0, 3.3),
    (" very", 3.5, 3.8),
    (" something.", 5.0, 5.6),
    (" thing.", 5.6, 5.8),
    (" another.", 7.0, 7.5),
    (" apple", 7.5, 7.7),
    (" mall.", 9.0, 9.4),
    (" call", 9.4, 9.9),
    (" cat.", 11.0, 11.3),
    (" at", 11.3, 11.4),
    (" run.", 12.0, 12.3),
    (" fun", 12.3, 12.5),
    (" go.", 14.0, 14.3),
    (" go", 14.6, 14.8),
]
CHUNKED: Pieces = [
    (" Please", 0.0, 0.5),
    (" check", 0.5, 1.0),
    (" the", 1.0, 1.2),
    (" report.", 1.2, 2.0),
    (" very", 3.0, 3.3),
    (" very", 3.5, 3.8),
    (" great", 20.0, 20.4),
    (" great", 20.5, 20.9),
]
ZH_DUPLICATES: Pieces = [("聊", 0.0, 0.2), ("聊。", 0.2, 0.3), (" ok.", 1.0, 1.3), (" ok", 1.3, 1.4)]

YOUTUBE_BEFORE: Pieces = [
    (" Right.", 1.0, 1.4),
    (" right,", 1.4, 1.5),
    (" lost", 20.0, 20.3),
    (" lost", 20.4, 20.7),
    (" kept", 30.0, 30.3),
    (" kept", 30.4, 30.7),
]
YOUTUBE_AFTER: Pieces = [(" Right?", 1.0, 1.5), (" kept", 30.0, 30.3), (" kept", 30.4, 30.7), (" lost", 40.0, 40.3)]
CAPTIONS: Pieces = [("Right,", 1.0, 1.4), ("kept", 30.0, 30.3), ("kept", 30.4, 30.7)]

AMI_BEFORE: Pieces = [
    (" We", 0.0, 0.4),
    (" really", 0.4, 0.9),
    (" really", 0.9, 1.4),
    (" tried", 1.4, 1.8),
    (" it.", 1.8, 2.0),
    (" thing", 10.0, 10.4),
    (" thing", 10.4, 10.8),
]
AMI_AFTER: Pieces = [
    (" We", 0.0, 0.4),
    (" really", 0.4, 1.4),
    (" tried", 1.4, 1.8),
    (" it.", 1.8, 2.0),
    (" thing", 10.0, 10.8),
]
AMI_LINES = (RefUtterance(0, 4, "A", "we really really tried it"), RefUtterance(10, 12, "B", "the other thing"))


def row(hypothesis: str, file: str, pieces: Pieces, seconds: float, language: str | None = "en") -> ChunkHypothesis:
    return spoken(hypothesis, file, pieces, language=language).model_copy(update={"end": seconds})


def find(result: dict[str, Any], **labels: object) -> dict[str, Any]:
    (found,) = (g for g in result["groups"] if all(g[k] == v for k, v in labels.items()))
    return found


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv(EVAL_DIR_ENV, str(tmp_path / "eval"))
    youtube = Layout(tmp_path / "eval")
    write_rows(
        youtube, "w-prod", [row("w-prod", "vid-a", WHOLE, HOUR), row("w-prod", "vid-z", ZH_DUPLICATES, HOUR, "zh")]
    )
    write_rows(youtube, "w-prod", [row("w-prod", "vid-b", YOUTUBE_AFTER, HOUR / 2)])
    write_rows(
        youtube, "w-vad", [row("w-vad", "vid-a", CHUNKED, HOUR / 2), row("w-vad", "vid-z", ZH_DUPLICATES, 60, "zh")]
    )
    write_rows(youtube, "yt-auto", [row("yt-auto", "vid-b", CAPTIONS, 60, None)])
    make_meeting(tmp_path / "eval" / "recordings", "ami", "m1", AMI_LINES)
    write_rows(asr_layout("ami"), "w-prod", [row("w-prod", "m1", AMI_AFTER, HOUR / 2)])
    write_rows(asr_layout("ami"), "w-prod", [row("w-prod", "m2", AMI_AFTER, HOUR / 2, "zh")])
    archive = Layout(tmp_path / "eval" / "recordings" / "asr-prompt-echo-2026-01-01" / "ami")
    write_rows(archive, "w-prod", [row("w-prod", "m1", WHOLE, HOUR)])
    return tmp_path


@pytest.fixture
def before(root: Path) -> Path:
    folder = root / "before"
    write_rows(Layout(folder), "w-prod", [row("w-prod", "vid-b", YOUTUBE_BEFORE, HOUR / 2)])
    write_rows(Layout(folder), "w-prod", [row("w-prod", "vid-c", YOUTUBE_BEFORE, HOUR / 2)])
    write_rows(Layout(folder / "ami"), "w-prod", [row("w-prod", "m1", AMI_BEFORE, HOUR / 2)])
    write_rows(Layout(folder / "ami"), "w-prod", [row("w-prod", "m2", AMI_BEFORE, HOUR / 2, "zh")])
    return folder


def test_a_duplicate_is_an_adjacent_equal_latin_word_and_a_stop_signature_needs_a_mark_and_a_small_gap() -> None:
    found = duplicates([row("w", "f", WHOLE, 60)])
    assert [(d.key, d.stop) for d in found] == [("report", True), ("very", False), ("go", False)]
    assert key(" Report,") == "report"
    assert key("don't") == "dont"


def test_a_tail_word_echo_is_short_adjacent_and_shares_a_suffix_with_the_word_before_it() -> None:
    assert tail_echoes([row("w", "f", WHOLE, 60)]) == 3
    assert tail_echoes([row("w", "f", ZH_DUPLICATES, 60)]) == 1


def test_rates_count_stop_signature_duplicates_per_hour_by_engine_and_language_without_the_archives(root: Path) -> None:
    result = seam_echoes.rates()
    assert find(result, engine="w-prod", language="en") == {
        "engine": "w-prod",
        "language": "en",
        "files": 3,
        "hours": 2.0,
        "stop_duplicates": 1,
        "per_hour": 0.5,
    }
    assert find(result, engine="w-prod", language="zh")["stop_duplicates"] == 1
    assert find(result, engine="w-vad", language="en")["stop_duplicates"] == 0
    assert find(result, engine="yt-auto", language="?")["files"] == 1
    assert [(g["engine"], g["language"]) for g in result["groups"]] == [
        ("w-prod", "en"),
        ("w-prod", "zh"),
        ("w-vad", "en"),
        ("w-vad", "zh"),
        ("yt-auto", "?"),
    ]


def test_paired_counts_what_each_decode_of_the_same_english_audio_holds(root: Path) -> None:
    result = seam_echoes.paired("w-prod", "w-vad")
    assert result == {
        "groups": [
            {
                "corpus": "youtube",
                "files": 1,
                "hours": 1.0,
                "whole": 3,
                "chunked": 2,
                "both": 1,
                "whole_only": 2,
                "chunked_only": 1,
                "per_hour": {"both": 1.0, "whole_only": 2.0, "chunked_only": 1.0, "excess": 1.0},
            }
        ]
    }


def test_merges_count_duplicates_the_live_rows_hold_once_and_the_share_the_reference_repeats(
    root: Path, before: Path
) -> None:
    result = seam_echoes.merges(before)
    assert result["groups"] == [
        {
            "corpus": "ami",
            "hypothesis": "w-prod",
            "files": 1,
            "merged": 2,
            "checked": 2,
            "repeated_in_reference": 1,
            "share": 0.5,
        },
        {
            "corpus": "youtube",
            "hypothesis": "w-prod",
            "files": 1,
            "merged": 1,
            "checked": 1,
            "repeated_in_reference": 0,
            "share": 0.0,
        },
    ]
    assert result["total"] == {
        "files": 2,
        "merged": 3,
        "checked": 3,
        "repeated_in_reference": 1,
        "share": 0.333,
    }


def test_merges_without_a_reference_are_counted_but_not_checked(root: Path, before: Path) -> None:
    (root / "eval" / "runs" / "yt-auto" / "vid-b" / "hypotheses.jsonl").unlink()
    youtube = find(seam_echoes.merges(before), corpus="youtube")
    assert (youtube["merged"], youtube["checked"], youtube["share"]) == (1, 0, None)


def test_merges_against_ami_need_its_prepared_corpus(root: Path, before: Path) -> None:
    (root / "eval" / "recordings" / "ami" / "index.json").unlink()
    with pytest.raises(ConfigError, match="no prepared data"):
        seam_echoes.merges(before)


def test_residual_counts_tail_word_echoes_per_hour(root: Path) -> None:
    result = seam_echoes.residual()
    assert find(result, engine="w-prod", language="en")["tail_echoes"] == 3
    assert find(result, engine="w-prod", language="en")["per_hour"] == 1.5
    assert find(result, engine="w-prod", language="zh")["tail_echoes"] == 1


def test_the_commands_print_aggregate_json_only(root: Path, before: Path) -> None:
    runner = CliRunner()
    outputs = [
        runner.invoke(seam_echoes.main, ["rates"]),
        runner.invoke(seam_echoes.main, ["paired"]),
        runner.invoke(seam_echoes.main, ["paired", "--chunked", "w-missing"]),
        runner.invoke(seam_echoes.main, ["merges", "--before", str(before)]),
        runner.invoke(seam_echoes.main, ["residual"]),
    ]
    assert [o.exit_code for o in outputs] == [0] * 5
    parsed = [json.loads(o.output) for o in outputs]
    assert all(set(p) >= {"groups"} for p in parsed)
    assert parsed[2]["groups"] == []
    printed = "".join(o.output for o in outputs)
    assert "vid-a" not in printed
    assert "report" not in printed
    assert str(root) not in printed
