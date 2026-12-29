import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from click.testing import CliRunner

from anyverbatim.cli import main
from anyverbatim.contract import (
    ContextDocument,
    Edit,
    Flag,
    Segment,
    TranscriptRun,
    Untranscribed,
    Word,
    dump_document,
)
from anyverbatim.render import Unit, render_edited, render_markdown, render_transcript, units

MakeDoc = Callable[..., ContextDocument]
MakeSeg = Callable[..., Segment]
MakeFlag = Callable[..., Flag]

FIXTURES = Path(__file__).parent.parent / "fixtures"
GOLDEN = FIXTURES / "render"
NOTE = "Edited for reading by example-llm. Not verbatim: quote transcript.md or context.md."
EDITED_TEXTS = {
    "en": [
        "Revenue rose 12% to $4.2 billion in Q3, and guidance for next_quarter stays at *flat* [sic] and A&T.",
        "Thanks for watching.",
    ],
    "zh": ["大家好，今天聊聊英伟达NVDA，股价涨到了150美元。", "去年的价格也是150美元。"],
    "recording": [
        "好，我们开始吧。First item is the Q3 budget.",
        "我这边预算还是120万。",
        "OK, so we keep it flat, and next is hiring.",
    ],
}


def zh_doc(make_doc: MakeDoc, seg: MakeSeg, flag: MakeFlag) -> ContextDocument:
    price = "今天我们聊聊英伟达NVDA，股价涨到了150美元。"
    return make_doc(
        [
            seg("大家好，欢迎收看本期节目。", 0.0, 3.4, paragraph=0, chapter=0),
            seg(
                price,
                3.4,
                9.9,
                paragraph=0,
                chapter=0,
                flags=[
                    flag(
                        "numeric_disputed",
                        price,
                        "150",
                        note="engines disagree",
                        readings=[("asr:example-engine", "150"), ("caption_auto", "115")],
                    ),
                    flag("entity_corrected", price, "英伟达", note="company name"),
                ],
                edits=[Edit(stage="correction", before="英伟大", after="英伟达", llm="example-llm")],
            ),
            seg("去年的价格也是150美元。", 65.2, 70.0, paragraph=1, chapter=1),
        ],
        language="zh",
        duration_s=125.5,
        chapters={0: "开场", 1: "财报"},
        punctuation="engine",
        correction_llm="example-llm",
    )


def en_doc(make_doc: MakeDoc, seg: MakeSeg, flag: MakeFlag) -> ContextDocument:
    first = "Revenue grew 12% to $4.2 billion in Q3."
    second = "Guidance for next_quarter stays at *flat* [sic] and A&T."
    return make_doc(
        [
            seg(
                first,
                3.0,
                8.0,
                flags=[
                    flag("numeric_single_source", first, "12%", note="one engine only"),
                    flag("numeric_single_source", first, "$4.2 billion", note="one engine only"),
                    flag("low_confidence", first, "$4.2 billion", note="low decoder confidence"),
                ],
            ),
            seg(second, 8.0, 14.5),
            seg("Thanks for watching.", 3700.0, 3703.4, paragraph=1),
        ],
        language="en",
        duration_s=3725.0,
        punctuation="llm",
    )


def recording_doc(make_doc: MakeDoc, seg: MakeSeg, flag: MakeFlag) -> ContextDocument:
    budget = "我这边预算还是120万，没有变。"
    return make_doc(
        [
            seg("好，我们开始吧。", 0.0, 2.0, paragraph=0, speaker="S1"),
            seg("First item is the Q3 budget.", 2.0, 8.5, paragraph=0, speaker="S1"),
            seg(
                budget,
                9.0,
                14.0,
                paragraph=1,
                speaker="S2",
                flags=[
                    flag("low_confidence", budget, "120万", note="engine confidence 0.31"),
                    flag("overlapping_speech", budget, "我这边", note="a second speaker is active"),
                ],
            ),
            seg("OK, so we keep it flat.", 15.0, 17.0, paragraph=2, speaker="S1"),
            seg("Next is hiring.", 17.0, 18.5, paragraph=2, speaker="S1"),
        ],
        language="zh",
        languages=("zh", "en"),
        duration_s=2832.0,
        punctuation="llm",
        correction_llm="example-llm",
        source={"kind": "recording", "recorded_at": datetime(2026, 11, 3, 14, 5, tzinfo=timezone(timedelta(hours=8)))},
        speakers={"S1": (None, 12.0), "S2": (None, 6.0)},
    )


@pytest.mark.parametrize(("name", "build"), [("zh", zh_doc), ("en", en_doc), ("recording", recording_doc)])
def test_golden(
    name: str,
    build: Callable[[MakeDoc, MakeSeg, MakeFlag], ContextDocument],
    make_doc: MakeDoc,
    seg: MakeSeg,
    flag: MakeFlag,
) -> None:
    rendered = render_markdown(build(make_doc, seg, flag))
    assert rendered == (GOLDEN / f"{name}.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(("name", "build"), [("zh", zh_doc), ("en", en_doc), ("recording", recording_doc)])
def test_transcript_golden(
    name: str,
    build: Callable[[MakeDoc, MakeSeg, MakeFlag], ContextDocument],
    make_doc: MakeDoc,
    seg: MakeSeg,
    flag: MakeFlag,
) -> None:
    rendered = render_transcript(build(make_doc, seg, flag))
    assert rendered == (GOLDEN / f"{name}.transcript.md").read_text(encoding="utf-8")


def test_footnote_sits_at_the_flagged_occurrence_and_other_occurrences_stay_plain(
    make_doc: MakeDoc, seg: MakeSeg, flag: MakeFlag
) -> None:
    text = "Buy 150 now, 150 later, 150 always."
    doc = make_doc([seg(text, 0.0, 5.0, flags=[flag("numeric_disputed", text, "150", occurrence=1, note="n")])])
    body = render_markdown(doc)
    assert "Buy 150 now, 150[^1] later, 150 always." in body
    assert body.count("[^1]") == 2


def test_numbering_follows_document_order_across_segments(make_doc: MakeDoc, seg: MakeSeg, flag: MakeFlag) -> None:
    first, second = "alpha beta", "gamma delta"
    doc = make_doc(
        [
            seg(first, 0.0, 1.0, flags=[flag("low_confidence", first, "beta")]),
            seg(second, 1.0, 2.0, flags=[flag("low_confidence", second, "gamma")]),
        ]
    )
    body = render_markdown(doc)
    assert "alpha beta[^1] gamma[^2] delta" in body
    assert body.index("[^1]: 00:00") < body.index("[^2]: 00:01")


def test_links_use_floored_whole_seconds(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc([seg("hello", 61.999, 63.0)], duration_s=100.0)
    assert "[01:01](https://youtu.be/AAAAAAAAAAA?t=61) hello" in render_markdown(doc)


def test_no_chapters_gets_a_single_transcript_heading(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc([seg("one", 0.0, 1.0), seg("two", 1.0, 2.0, paragraph=1)])
    body = render_markdown(doc)
    assert body.count("## Transcript") == 1
    assert body.count("\n## ") == 1


def test_chapter_heading_links_to_chapter_start(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc([seg("one", 5.5, 9.0, chapter=0)], chapters={0: "First"})
    assert "## [00:05](https://youtu.be/AAAAAAAAAAA?t=5) First" in render_markdown(doc)


def test_hour_long_video_uses_h_mm_ss_everywhere(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc([seg("late", 3725.9, 3730.0)], duration_s=3600.0)
    body = render_markdown(doc)
    assert "[1:02:05](https://youtu.be/AAAAAAAAAAA?t=3725) late" in body
    assert "· 1:00:00 ·" in body


def test_short_video_uses_mm_ss(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc([seg("early", 5.0, 6.0)], duration_s=3599.9)
    body = render_markdown(doc)
    assert "[00:05]" in body
    assert "· 59:59 ·" in body


def test_zh_segments_join_without_separator_and_en_with_a_space(make_doc: MakeDoc, seg: MakeSeg) -> None:
    zh = render_markdown(make_doc([seg("你好。", 0.0, 1.0), seg("再见。", 1.0, 2.0)], language="zh"))
    en = render_markdown(make_doc([seg("Hello.", 0.0, 1.0), seg("Bye.", 1.0, 2.0)], language="en"))
    assert "你好。再见。" in zh
    assert "Hello. Bye." in en


@pytest.mark.parametrize(
    ("left", "right", "joined"),
    [
        ("Really strong quarter.", "Next we look at margins.", "Really strong quarter. Next we look at margins."),
        ("He said “stop.”", "Then he left.", "He said “stop.” Then he left."),
        ("It fell (sharply).", '"Why?" she asked.', 'It fell (sharply). "Why?" she asked.'),
        ("收入3.5万美元。", "Really strong quarter.", "收入3.5万美元。Really strong quarter."),
        ("Really strong quarter.", "大家好。", "Really strong quarter.大家好。"),
        ("大家好欢迎回来", "今天聊聊ETF", "大家好欢迎回来今天聊聊ETF"),
        ("今天聊聊利润", "really strong", "今天聊聊利润really strong"),
        ("引用", "「原话」", "引用「原话」"),
        ("“走吧。”", "然后", "“走吧。”然后"),
        ("我想想……", "好吧。", "我想想……好吧。"),
        ("好的!", "我们", "好的!我们"),
        ("好的？", "我们", "好的？我们"),
        ("就这样——", "下一个", "就这样——下一个"),
        ("增长了5%", "然后", "增长了5%然后"),
        ("今年", "2025年", "今年2025年"),
        ("到了2025", "年底", "到了2025年底"),
        ("他说‘好’", "我同意", "他说‘好’我同意"),
        ("Revenue grew 5%", "then fell.", "Revenue grew 5% then fell."),
    ],
    ids=[
        "end.Next",
        "latin-closer-latin",
        "latin-quote-opener",
        "cjk-stop-latin",
        "latin-stop-cjk",
        "cjk-cjk",
        "cjk-latin",
        "cjk-bracket",
        "cjk-quote-closer",
        "cjk-ellipsis",
        "cjk-ascii-bang",
        "cjk-fullwidth-question",
        "cjk-dash",
        "percent-cjk",
        "cjk-digit",
        "digit-cjk",
        "cjk-single-quote",
        "percent-latin",
    ],
)
def test_segments_join_by_the_script_at_each_boundary(
    make_doc: MakeDoc, seg: MakeSeg, left: str, right: str, joined: str
) -> None:
    doc = make_doc([seg(left, 0.0, 1.0), seg(right, 1.0, 2.0)], language="zh")
    assert f"[00:00](https://youtu.be/AAAAAAAAAAA?t=0) {joined}\n" in render_markdown(doc)


def test_the_joiner_reads_the_text_not_the_footnote_marker(make_doc: MakeDoc, seg: MakeSeg, flag: MakeFlag) -> None:
    text = "价格涨到12"
    doc = make_doc([seg(text, 0.0, 1.0, flags=[flag("low_confidence", text, "12")]), seg("today.", 1.0, 2.0)])
    assert "价格涨到12[^1] today." in render_markdown(doc)


def recording(**fields: object) -> dict[str, object]:
    return {"kind": "recording", **fields}


def test_a_recording_has_plain_timestamps_and_no_links(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc([seg("one", 5.0, 6.0, chapter=0)], chapters={0: "First"}, source=recording())
    body = render_markdown(doc)
    assert "## [00:05] First" in body
    assert "[00:05] one" in body
    assert "youtu" not in body


def test_a_recording_header_omits_an_unknown_date_and_names_a_plain_file(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc([seg("x", 0.0, 1.0)], duration_s=3725.0, source=recording(origin="file", file_name="a_b [1].m4a"))
    lines = render_markdown(doc).splitlines()
    assert lines[2] == "1:02:05 · a_b \\[1\\].m4a"
    assert lines[4] == "Transcript: example-engine · languages: en · punctuation: engine · corrected by: none · 0 flags"


def test_a_recording_time_is_shown_in_its_own_offset(make_doc: MakeDoc, seg: MakeSeg) -> None:
    moment = datetime(2026, 11, 3, 6, 5, tzinfo=UTC)
    doc = make_doc([seg("x", 0.0, 1.0)], source=recording(recorded_at=moment))
    assert "Recorded 2026-11-03 06:05 +00:00 · 10:00 · Voice Memos\n" in render_markdown(doc)


def test_a_single_speaker_gets_no_labels(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc(
        [seg("one.", 0.0, 1.0, speaker="S1"), seg("two.", 5.0, 6.0, paragraph=1, speaker="S1")],
        source=recording(),
        speakers={"S1": (None, 2.0)},
    )
    body = render_markdown(doc)
    assert "Speaker" not in body
    assert "[00:00] one.\n\n[00:05] two." in body


def test_ids_sharing_a_name_are_one_person(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc(
        [
            seg("Hi.", 0.0, 1.0, paragraph=0, speaker="S1"),
            seg("Hello.", 1.0, 2.0, paragraph=1, speaker="S2"),
            seg("And me.", 2.0, 3.0, paragraph=2, speaker="S3"),
            seg("Still me.", 9.0, 10.0, paragraph=3, speaker="S3"),
            seg("Bye.", 10.0, 11.0, paragraph=4, speaker="S1"),
        ],
        source=recording(),
        speakers={"S1": ("Alice", 2.0), "S2": ("Bob", 1.0), "S3": ("Bob", 2.0)},
    )
    body = render_markdown(doc)
    assert "Speakers: Alice (40%) · Bob (60%)" in body
    paragraphs = [line for line in body.splitlines() if line.startswith("[")]
    assert paragraphs == [
        "[00:00] **Alice:** Hi.",
        "[00:01] **Bob:** Hello. And me.",
        "[00:09] **Bob:** Still me.",
        "[00:10] **Alice:** Bye.",
    ]


def test_ids_sharing_a_name_stay_apart_across_a_long_pause(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc(
        [
            seg("Hi.", 0.0, 1.0, paragraph=0, speaker="S1"),
            seg("Hello.", 1.0, 2.0, paragraph=1, speaker="S2"),
            seg("A minute later.", 62.0, 63.0, paragraph=2, speaker="S3"),
        ],
        source=recording(),
        speakers={"S1": ("Alice", 1.0), "S2": ("Bob", 1.0), "S3": ("Bob", 1.0)},
    )
    paragraphs = [line for line in render_markdown(doc).splitlines() if line.startswith("[")]
    assert paragraphs == ["[00:00] **Alice:** Hi.", "[00:01] **Bob:** Hello.", "[01:02] **Bob:** A minute later."]


def test_ids_sharing_a_name_join_only_within_the_paragraph_size_limit(make_doc: MakeDoc, seg: MakeSeg) -> None:
    # Four sentences and three make seven, past the splitter's six.
    first = [seg(f"One {n}.", float(n), n + 1.0, paragraph=0, speaker="S1") for n in range(4)]
    second = [seg(f"Two {n}.", 4.0 + n, 5.0 + n, paragraph=1, speaker="S2") for n in range(3)]
    doc = make_doc(
        [*first, *second, seg("Hi.", 8.0, 9.0, paragraph=2, speaker="S3")],
        source=recording(),
        speakers={"S1": ("Bob", 4.0), "S2": ("Bob", 3.0), "S3": ("Alice", 1.0)},
    )
    paragraphs = [line for line in render_markdown(doc).splitlines() if line.startswith("[")]
    assert [line.split("** ")[0] for line in paragraphs] == ["[00:00] **Bob:", "[00:04] **Bob:", "[00:08] **Alice:"]


def test_an_untitled_recording_is_headed_by_its_file_name(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc([seg("x", 0.0, 1.0)], source=recording(title="  ", file_name="Memo 3.m4a"))
    assert render_markdown(doc).startswith("# Memo 3.m4a\n")


def test_ids_that_all_share_one_name_get_no_labels(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc(
        [seg("Hi.", 0.0, 1.0, speaker="S1"), seg("Hello.", 1.0, 2.0, paragraph=1, speaker="S2")],
        source=recording(),
        speakers={"S1": ("Alice", 1.0), "S2": ("Alice", 1.0)},
    )
    body = render_markdown(doc)
    assert "Alice" not in body
    assert "Speakers" not in body
    assert "[00:00] Hi. Hello." in body


def test_names_are_escaped(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc(
        [seg("Hi.", 0.0, 1.0, speaker="S1"), seg("Yo.", 1.0, 2.0, paragraph=1, speaker="S2")],
        source=recording(),
        speakers={"S1": ("*Al*", 1.0), "S2": (None, 1.0)},
    )
    body = render_markdown(doc)
    assert "[00:00] **\\*Al\\*:** Hi." in body
    assert "Speakers: \\*Al\\* (50%) · Speaker 2 (50%)" in body


def test_overlapping_speech_stays_in_the_json(make_doc: MakeDoc, seg: MakeSeg, flag: MakeFlag) -> None:
    text = "we both talk"
    overlap = flag("overlapping_speech", text, "both", note="a second speaker is active")
    doc = make_doc(
        [seg(text, 0.0, 2.0, flags=[overlap], speaker="S1")], source=recording(), speakers={"S1": (None, 2.0)}
    )
    body = render_markdown(doc)
    assert "overlapping" not in body
    assert "[^" not in body
    assert "0 flags" in body
    assert doc.segments[0].flags == (overlap,)


def test_numeric_single_source_needs_overlapping_low_confidence(
    make_doc: MakeDoc, seg: MakeSeg, flag: MakeFlag
) -> None:
    text = "up 12 and 34 today"
    lone = flag("numeric_single_source", text, "12", note="alone")
    covered = flag("numeric_single_source", text, "34", note="covered")
    low = flag("low_confidence", text, "34")
    body = render_markdown(make_doc([seg(text, 0.0, 2.0, flags=[lone, covered, low])]))
    assert "up 12 and 34[^1][^2] today" in body
    assert "alone" not in body
    assert "numeric_single_source: covered" in body


def test_timing_interpolated_stays_in_the_json(make_doc: MakeDoc, seg: MakeSeg, flag: MakeFlag) -> None:
    text = "Prices rose 12 today"
    timing = flag("timing_interpolated", text, text, note="interpolated")
    disputed = flag("numeric_disputed", text, "12", note="heard 20")
    doc = make_doc([seg(text, 0.0, 2.0, flags=[timing, disputed])])
    body = render_markdown(doc)
    assert "timing_interpolated" not in body
    assert "interpolated" not in body
    assert "Prices rose 12[^1] today" in body
    assert "1 flag" in body
    assert doc.segments[0].flags == (timing, disputed)


def test_numeric_single_source_ignores_low_confidence_elsewhere_in_segment(
    make_doc: MakeDoc, seg: MakeSeg, flag: MakeFlag
) -> None:
    text = "up 12 and shaky speech"
    lone = flag("numeric_single_source", text, "12", note="alone")
    low = flag("low_confidence", text, "shaky")
    body = render_markdown(make_doc([seg(text, 0.0, 2.0, flags=[lone, low])]))
    assert "up 12 and shaky[^1] speech" in body
    assert "alone" not in body


def test_entity_corrected_and_numeric_fixed_footnotes_show_the_before_text(
    make_doc: MakeDoc, seg: MakeSeg, flag: MakeFlag
) -> None:
    text = "Nvidia hit 150 today"
    edits = [
        Edit(stage="correction", before="Envidia", after="Nvidia", llm=None),
        Edit(stage="numeric", before="115", after="150", llm=None),
    ]
    flags = [flag("entity_corrected", text, "Nvidia", note="ticker"), flag("numeric_fixed", text, "150", note="n")]
    body = render_markdown(make_doc([seg(text, 0.0, 2.0, flags=flags, edits=edits)]))
    assert "00:00 — entity_corrected: ticker; was Envidia" in body
    assert "00:00 — numeric_fixed: n; was 115" in body


def test_the_before_text_shows_when_the_edit_is_narrower_than_the_flagged_span(
    make_doc: MakeDoc, seg: MakeSeg, flag: MakeFlag
) -> None:
    text = "涨了五十个百分点"
    edits = [Edit(stage="numeric", before="十五", after="五十", llm=None)]
    flags = [flag("numeric_fixed", text, "五十个百分点", note="十五个百分点 → 五十个百分点")]
    body = render_markdown(make_doc([seg(text, 0.0, 2.0, flags=flags, edits=edits)]))
    assert "numeric_fixed: 十五个百分点 → 五十个百分点; was 十五" in body


def test_a_numeric_fix_in_digits_shows_the_figure_it_replaced(make_doc: MakeDoc, seg: MakeSeg, flag: MakeFlag) -> None:
    text = "涨了50个百分点"
    edits = [Edit(stage="numeric", before="35", after="50", llm=None)]
    flags = [flag("numeric_fixed", text, "50个百分点", note="三十五个百分点 → 五十个百分点")]
    body = render_markdown(make_doc([seg(text, 0.0, 2.0, flags=flags, edits=edits)]))
    assert "50个百分点[^1]" in body
    assert "; was 35" in body


def test_an_edit_outside_the_flagged_span_shows_no_before_text(make_doc: MakeDoc, seg: MakeSeg, flag: MakeFlag) -> None:
    text = "Nvidia hit 150 today"
    edits = [Edit(stage="correction", before="Envidia", after="Nvidia", llm=None)]
    body = render_markdown(make_doc([seg(text, 0.0, 2.0, flags=[flag("entity_corrected", text, "150")], edits=edits)]))
    assert "was" not in body


def test_footnote_lists_readings_with_sources(make_doc: MakeDoc, seg: MakeSeg, flag: MakeFlag) -> None:
    text = "price is 150"
    f = flag("numeric_disputed", text, "150", note="n", readings=[("asr:x", "150"), ("caption_auto", "115")])
    body = render_markdown(make_doc([seg(text, 0.0, 1.0, flags=[f])]))
    assert "[^1]: 00:00 — numeric_disputed: n; heard 150 (asr:x) / 115 (caption_auto)" in body


def test_overlapping_flags_keep_text_intact_and_order_deterministically(
    make_doc: MakeDoc, seg: MakeSeg, flag: MakeFlag
) -> None:
    text = "the quick brown fox"
    flags = [
        flag("low_confidence", text, "quick brown", note="b"),
        flag("decoder_anomaly", text, "quick", note="a"),
        flag("entity_corrected", text, "brown fox", note="c"),
        flag("low_confidence", text, "quick brown", note="a"),
    ]
    doc = make_doc([seg(text, 0.0, 2.0, flags=flags)])
    body = render_markdown(doc)
    assert "the quick[^1] brown[^2][^3] fox[^4]" in body
    shuffled = doc.segments[0].model_copy(update={"flags": tuple(reversed(flags))})
    assert render_markdown(doc.model_copy(update={"segments": (shuffled,)})) == body
    footnotes = [line for line in body.splitlines() if line.startswith("[^")]
    assert footnotes == [
        "[^1]: 00:00 — decoder_anomaly: a",
        "[^2]: 00:00 — low_confidence: a",
        "[^3]: 00:00 — low_confidence: b",
        "[^4]: 00:00 — entity_corrected: c",
    ]


def test_a_localized_decoder_anomaly_footnotes_only_the_words_inside_the_span(
    make_doc: MakeDoc, seg: MakeSeg, flag: MakeFlag
) -> None:
    text = "Alpha beta gamma. Delta epsilon zeta."
    note = "the decoder looped or stalled at 0:03-0:06 and it could not be repaired"
    body = render_markdown(
        make_doc([seg(text, 0.0, 6.0, flags=[flag("decoder_anomaly", text, "Delta epsilon zeta.", note=note)])])
    )
    assert "Alpha beta gamma. Delta epsilon zeta.[^1]" in body
    assert body.count("[^") == 2
    assert f"[^1]: 00:00 — decoder_anomaly: {note}" in body


def test_flag_touching_the_segment_end_and_adjacent_segment(make_doc: MakeDoc, seg: MakeSeg, flag: MakeFlag) -> None:
    first, second = "ends here", "starts there"
    doc = make_doc(
        [
            seg(first, 0.0, 1.0, flags=[flag("low_confidence", first, "here")]),
            seg(second, 1.0, 2.0, flags=[flag("low_confidence", second, "starts")]),
        ]
    )
    assert "ends here[^1] starts[^2] there" in render_markdown(doc)


def test_escaping_is_minimal_and_leaves_cjk_tickers_and_numbers_alone(make_doc: MakeDoc, seg: MakeSeg) -> None:
    text = "英伟达NVDA涨到$1,150.50（+3.2%）, AT&T, snake_case, 2*3 [x] <b> `c` a_ _b \\ &amp;"
    body = render_markdown(make_doc([seg(text, 0.0, 1.0)]))
    expected = (
        "英伟达NVDA涨到$1,150.50（+3.2%）, AT&T, snake_case, 2\\*3 \\[x\\] \\<b\\> \\`c\\` a\\_ \\_b \\\\ \\&amp;"
    )
    assert expected in body


def test_tildes_cannot_strike_text_through(make_doc: MakeDoc, seg: MakeSeg) -> None:
    body = render_markdown(make_doc([seg("涨幅~~3%~~ and ~5~ points", 0.0, 1.0)]))
    assert "涨幅\\~\\~3%\\~\\~ and \\~5\\~ points" in body


def test_newlines_in_text_do_not_start_block_syntax(make_doc: MakeDoc, seg: MakeSeg, flag: MakeFlag) -> None:
    text = "intro\n# not a heading\n- not a list"
    f = flag("low_confidence", text, "heading")
    body = render_markdown(make_doc([seg(text, 0.0, 1.0, flags=[f])]))
    assert "intro # not a heading[^1] - not a list" in body


def test_title_and_chapter_titles_are_escaped(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc([seg("x", 0.0, 1.0, chapter=0)], chapters={0: "Q&A [live]"})
    body = render_markdown(doc)
    assert "Q&A \\[live\\]" in body


def test_provenance_line_labels(make_doc: MakeDoc, seg: MakeSeg, flag: MakeFlag) -> None:
    text = "a b"
    manual = TranscriptRun(
        id="cap-1",
        kind="caption_manual",
        engine=None,
        model_repo=None,
        model_revision=None,
        params={},
        vad=None,
        chunking=None,
        aligner=None,
    )
    doc = make_doc([seg(text, 0.0, 1.0, flags=[flag("low_confidence", text, "b")])], run=manual)
    assert "Transcript: manual captions · punctuation: engine · corrected by: none · 1 flag\n" in render_markdown(doc)


def test_header_omits_unknown_upload_date(make_doc: MakeDoc, seg: MakeSeg) -> None:
    body = render_markdown(make_doc([seg("x", 0.0, 1.0)], source={"upload_date": None}))
    assert "Example Channel · 10:00 · https://youtu.be/AAAAAAAAAAA" in body


def test_document_without_segments_renders_header_only(make_doc: MakeDoc) -> None:
    body = render_markdown(make_doc([]))
    assert body.startswith("# Example Title\n")
    assert body.rstrip().endswith("## Transcript")
    assert "0 flags" in body


def test_the_render_command_reads_a_1_1_document_as_its_2_0_upgrade(tmp_path: Path) -> None:
    context = tmp_path / "context.json"
    context.write_bytes((FIXTURES / "contract" / "context_v1_1.json").read_bytes())
    result = CliRunner().invoke(main, ["render", "--stdout", str(context)])
    assert result.exit_code == 0, result.output
    assert result.output == (FIXTURES / "pipeline" / "fxMixZhEn01" / "context.md").read_text(encoding="utf-8")


def test_a_transcript_has_no_timestamps_footnotes_or_provenance(
    make_doc: MakeDoc, seg: MakeSeg, flag: MakeFlag
) -> None:
    text = "Revenue grew 12% in Q3."
    doc = make_doc(
        [
            seg(text, 3.0, 8.0, flags=[flag("low_confidence", text, "12%", note="n")]),
            seg("Late news.", 3725.9, 3730.0, paragraph=1),
        ],
        duration_s=3800.0,
    )
    body = render_transcript(doc)
    assert not re.search(r"\[\d+:\d\d|\[\^", body)
    assert "youtu.be/AAAAAAAAAAA?t=" not in body
    assert "Transcript:" not in body
    assert body.endswith("Revenue grew 12% in Q3.\n\nLate news.\n")
    assert doc.segments[0].flags[0].kind == "low_confidence"


def test_transcript_chapters_are_plain_and_there_is_no_transcript_heading(make_doc: MakeDoc, seg: MakeSeg) -> None:
    chaptered = make_doc([seg("one", 5.5, 9.0, chapter=0)], chapters={0: "Q&A [live]"})
    assert "\n## Q&A \\[live\\]\n\none\n" in render_transcript(chaptered)
    flat = render_transcript(make_doc([seg("one", 5.5, 9.0)]))
    assert "## " not in flat


def test_transcript_escapes_as_the_markdown_does(make_doc: MakeDoc, seg: MakeSeg) -> None:
    text = "Guidance for next_quarter stays at *flat* [sic] and A&T ~5~."
    assert render_transcript(make_doc([seg(text, 0.0, 1.0)])).endswith(
        "Guidance for next_quarter stays at \\*flat\\* \\[sic\\] and A&T \\~5\\~.\n"
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("- yes", "\\- yes"),
        ("-", "\\-"),
        ("+ x", "\\+ x"),
        ("# x", "\\# x"),
        ("###### x", "\\###### x"),
        ("#", "\\#"),
        ("2. The second point", "2\\. The second point"),
        ("2024. That year", "2024\\. That year"),
        ("3) Third", "3\\) Third"),
        ("7.", "7\\."),
        ("---", "\\---"),
        ("-----", "\\-----"),
        ("***", "\\*\\*\\*"),
        ("___", "\\_\\_\\_"),
    ],
)
def test_an_untimed_paragraph_never_opens_as_a_markdown_block(
    make_doc: MakeDoc, seg: MakeSeg, text: str, expected: str
) -> None:
    assert render_transcript(make_doc([seg(text, 0.0, 1.0)])).endswith(f"\n\n{expected}\n")


@pytest.mark.parametrize(
    "text", ["-yes", "#hashtag", "####### seven", "1234567890. ten digits", "2.5 percent", "a - b", "-- dash", "--"]
)
def test_an_untimed_paragraph_leaves_text_that_is_no_block_marker(make_doc: MakeDoc, seg: MakeSeg, text: str) -> None:
    assert render_transcript(make_doc([seg(text, 0.0, 1.0)])).endswith(f"\n\n{text}\n")


def test_a_labelled_untimed_paragraph_needs_no_block_escape(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc(
        [seg("- yes", 0.0, 1.0, speaker="S1"), seg("2. no", 1.0, 2.0, paragraph=1, speaker="S2")],
        speakers={"S1": ("Alice", 1.0), "S2": ("Bob", 1.0)},
    )
    assert render_transcript(doc).endswith("**Alice:** - yes\n\n**Bob:** 2. no\n")


def test_a_timed_paragraph_is_not_block_escaped(make_doc: MakeDoc, seg: MakeSeg) -> None:
    assert render_markdown(make_doc([seg("- yes", 0.0, 1.0)])).endswith("(https://youtu.be/AAAAAAAAAAA?t=0) - yes\n")


def test_an_untimed_transcript_skips_empty_paragraphs(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc(
        [seg("one", 0.0, 1.0), seg("  ", 1.0, 2.0, paragraph=1), seg("two", 2.0, 3.0, paragraph=2)],
    )
    assert render_transcript(doc).endswith("\n\none\n\ntwo\n")


def test_an_untimed_transcript_skips_an_empty_labelled_paragraph(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc(
        [seg("Hi.", 0.0, 1.0, speaker="S1"), seg("", 1.0, 2.0, paragraph=1, speaker="S2")],
        speakers={"S1": ("Alice", 1.0), "S2": ("Bob", 1.0)},
    )
    assert render_transcript(doc).endswith("\n\n**Alice:** Hi.\n")


def test_an_untimed_transcript_has_no_heading_for_a_blank_chapter_title(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc(
        [seg("one", 0.0, 1.0, chapter=0), seg("two", 1.0, 2.0, paragraph=1, chapter=1)], chapters={0: " ", 1: "Next"}
    )
    assert render_transcript(doc).endswith("\n\none\n\n## Next\n\ntwo\n")
    assert "\n## [00:00](https://youtu.be/AAAAAAAAAAA?t=0)  \n" in render_markdown(doc)


def test_a_transcript_labels_every_paragraph_when_speakers_differ(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc(
        [
            seg("Hi.", 0.0, 1.0, paragraph=0, speaker="S1"),
            seg("Hello.", 1.0, 2.0, paragraph=1, speaker="S2"),
            seg("Again.", 9.0, 10.0, paragraph=2, speaker="S1"),
        ],
        speakers={"S1": ("Alice", 2.0), "S2": ("Bob", 1.0)},
    )
    body = render_transcript(doc)
    assert body.splitlines()[2].endswith("Speakers: Alice (67%) · Bob (33%)")
    assert body.endswith("**Alice:** Hi.\n\n**Bob:** Hello.\n\n**Alice:** Again.\n")


def test_a_transcript_of_one_person_has_no_labels(make_doc: MakeDoc, seg: MakeSeg) -> None:
    single = make_doc([seg("one.", 0.0, 1.0, speaker="S1")], speakers={"S1": (None, 1.0)})
    shared = make_doc(
        [seg("Hi.", 0.0, 1.0, speaker="S1"), seg("Hello.", 1.0, 2.0, paragraph=1, speaker="S2")],
        speakers={"S1": ("Alice", 1.0), "S2": ("Alice", 1.0)},
    )
    for doc in (single, shared):
        body = render_transcript(doc)
        assert "Speaker" not in body
        assert "**" not in body


def test_a_diarized_video_shows_its_speakers_in_both_renderings(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc(
        [seg("Hi.", 0.0, 1.0, speaker="S1"), seg("Hello.", 1.0, 2.0, paragraph=1, speaker="S2")],
        speakers={"S1": (None, 1.0), "S2": (None, 1.0)},
    )
    facts = (
        "Example Channel · 2026-01-01 · 10:00 · https://youtu.be/AAAAAAAAAAA"
        " · Speakers: Speaker 1 (50%) · Speaker 2 (50%)"
    )
    assert f"\n{facts}\n" in render_markdown(doc)
    assert f"\n{facts}\n" in render_transcript(doc)


def test_an_undiarized_video_header_has_no_speakers(make_doc: MakeDoc, seg: MakeSeg) -> None:
    assert "Speakers" not in render_markdown(make_doc([seg("x", 0.0, 1.0)]))


def test_a_transcript_without_segments_is_its_header(make_doc: MakeDoc) -> None:
    assert render_transcript(make_doc([])) == (
        "# Example Title\n\nExample Channel · 2026-01-01 · 10:00 · https://youtu.be/AAAAAAAAAAA\n"
    )


def test_the_render_command_writes_and_prints_the_transcript(make_doc: MakeDoc, seg: MakeSeg, tmp_path: Path) -> None:
    doc = make_doc([seg("Hello there.", 0.0, 1.0)])
    context = tmp_path / "context.json"
    context.write_text(dump_document(doc), encoding="utf-8")
    expected = render_transcript(doc)

    printed = CliRunner().invoke(main, ["render", "--transcript", "--stdout", str(context)])
    assert printed.exit_code == 0, printed.output
    assert printed.output == expected
    assert not (tmp_path / "transcript.md").exists()

    written = CliRunner().invoke(main, ["render", "--transcript", str(context)])
    assert written.exit_code == 0, written.output
    assert (tmp_path / "transcript.md").read_text(encoding="utf-8") == expected
    assert not (tmp_path / "context.md").exists()


def with_note(transcript: str) -> str:
    title, facts, rest = transcript.split("\n\n", 2)
    return f"{title}\n\n{facts}\n\n{NOTE}\n\n{rest}"


def assert_edited_equals_transcript(doc: ContextDocument) -> None:
    assert render_edited(doc, [unit.text for unit in units(doc)], NOTE) == with_note(render_transcript(doc))


def edited_body(doc: ContextDocument, texts: list[str]) -> str:
    return render_edited(doc, texts, NOTE).split(f"{NOTE}\n\n", 1)[1]


@pytest.mark.parametrize(("name", "build"), [("zh", zh_doc), ("en", en_doc), ("recording", recording_doc)])
def test_edited_golden(
    name: str,
    build: Callable[[MakeDoc, MakeSeg, MakeFlag], ContextDocument],
    make_doc: MakeDoc,
    seg: MakeSeg,
    flag: MakeFlag,
) -> None:
    rendered = render_edited(build(make_doc, seg, flag), EDITED_TEXTS[name], NOTE)
    assert rendered == (GOLDEN / f"{name}.edited.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(("name", "build"), [("zh", zh_doc), ("en", en_doc), ("recording", recording_doc)])
def test_edited_text_that_is_the_unit_text_renders_the_transcript(
    name: str,
    build: Callable[[MakeDoc, MakeSeg, MakeFlag], ContextDocument],
    make_doc: MakeDoc,
    seg: MakeSeg,
    flag: MakeFlag,
) -> None:
    doc = build(make_doc, seg, flag)
    assert len(units(doc)) == len(EDITED_TEXTS[name])
    assert_edited_equals_transcript(doc)


def test_the_invariant_holds_for_chapters_shared_names_and_empty_paragraphs(make_doc: MakeDoc, seg: MakeSeg) -> None:
    shared = make_doc(
        [
            seg("Hi.", 0.0, 1.0, paragraph=0, speaker="S1", chapter=0),
            seg("Hello.", 1.0, 2.0, paragraph=1, speaker="S2", chapter=0),
            seg("你好吗？", 2.0, 3.0, paragraph=2, speaker="S3", chapter=0),
            seg("Next *topic*.", 9.0, 10.0, paragraph=3, speaker="S1", chapter=1),
        ],
        chapters={0: "Intro [a]", 1: "Next"},
        speakers={"S1": ("Alice", 2.0), "S2": ("Bob", 1.0), "S3": ("Bob", 1.0)},
    )
    assert_edited_equals_transcript(shared)
    split_paragraph = make_doc(
        [
            seg("Before.", 0.0, 1.0, chapter=0),
            seg("After.", 1.0, 2.0, chapter=1),
            seg("", 2.0, 3.0, paragraph=1, chapter=1),
        ],
        chapters={0: "One", 1: "Two"},
    )
    assert_edited_equals_transcript(split_paragraph)


def test_an_underscore_at_a_cjk_join_is_the_known_exception(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc([seg("中_", 0.0, 1.0), seg("文", 1.0, 2.0)], language="zh")
    assert render_transcript(doc).endswith("\n\n中\\_文\n")
    assert render_edited(doc, [units(doc)[0].text], NOTE).endswith("\n\n中_文\n")


def test_units_are_one_per_paragraph_and_chapter_with_unescaped_joined_text(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc(
        [
            seg("Even *this* stays raw.", 0.0, 1.0, paragraph=0, chapter=0, speaker="S1"),
            seg(" And  next\r\nline. ", 1.0, 2.0, paragraph=0, chapter=0, speaker="S1"),
            seg("你好", 2.0, 3.0, paragraph=0, chapter=1, speaker="S1"),
            seg("再见", 3.0, 4.0, paragraph=0, chapter=1, speaker="S1"),
            seg("Hi.", 4.0, 5.0, paragraph=1, chapter=1, speaker="S2"),
        ],
        chapters={0: "One", 1: "Two"},
        speakers={"S1": ("Alice", 3.0), "S2": ("Bob", 1.0)},
    )
    assert units(doc) == [
        Unit(text="Even *this* stays raw. And  next  line.", speaker="S1", chapter=0),
        Unit(text="你好再见", speaker="S1", chapter=1),
        Unit(text="Hi.", speaker="S2", chapter=1),
    ]


def test_a_document_without_speakers_has_units_without_speakers(make_doc: MakeDoc, seg: MakeSeg) -> None:
    assert units(make_doc([seg("one", 0.0, 1.0)])) == [Unit(text="one", speaker=None, chapter=None)]


def test_edited_text_joins_by_the_script_of_the_edited_texts(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc(
        [
            seg("Hi.", 0.0, 1.0, paragraph=0, speaker="S1"),
            seg("Hello.", 1.0, 2.0, paragraph=1, speaker="S2"),
            seg("And me.", 2.0, 3.0, paragraph=2, speaker="S3"),
            seg("Bye.", 3.0, 4.0, paragraph=3, speaker="S1"),
        ],
        speakers={"S1": ("Alice", 2.0), "S2": ("Bob", 1.0), "S3": ("Bob", 1.0)},
    )
    assert edited_body(doc, ["Hi.", "Hello there.", "And me too.", "Bye."]) == (
        "**Alice:** Hi.\n\n**Bob:** Hello there. And me too.\n\n**Alice:** Bye.\n"
    )
    assert edited_body(doc, ["Hi.", "你好。", "还有我。", "Bye."]) == (
        "**Alice:** Hi.\n\n**Bob:** 你好。还有我。\n\n**Alice:** Bye.\n"
    )


def test_a_joined_block_keeps_the_label_when_its_first_unit_is_empty(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc(
        [
            seg("Hello.", 0.0, 1.0, paragraph=0, speaker="S1"),
            seg("And me.", 1.0, 2.0, paragraph=1, speaker="S2"),
            seg("Hi.", 2.0, 3.0, paragraph=2, speaker="S3"),
        ],
        speakers={"S1": ("Bob", 1.0), "S2": ("Bob", 1.0), "S3": ("Alice", 1.0)},
    )
    assert edited_body(doc, ["", "Only this.", "Hey."]) == "**Bob:** Only this.\n\n**Alice:** Hey.\n"


def test_edited_chapters_and_labels_follow_the_transcript(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc(
        [
            seg("One.", 0.0, 1.0, paragraph=0, chapter=0, speaker="S1"),
            seg("Two.", 1.0, 2.0, paragraph=1, chapter=1, speaker="S2"),
        ],
        chapters={0: "First [a]", 1: "Second"},
        speakers={"S1": ("Alice", 1.0), "S2": ("Bob", 1.0)},
    )
    assert edited_body(doc, ["Uno.", "Dos."]) == "## First \\[a\\]\n\n**Alice:** Uno.\n\n## Second\n\n**Bob:** Dos.\n"


def test_one_person_gets_no_labels_in_edited_text(make_doc: MakeDoc, seg: MakeSeg) -> None:
    single = make_doc(
        [seg("One.", 0.0, 1.0, speaker="S1"), seg("Two.", 5.0, 6.0, paragraph=1, speaker="S1")],
        speakers={"S1": (None, 2.0)},
    )
    shared = make_doc(
        [seg("One.", 0.0, 1.0, speaker="S1"), seg("Two.", 5.0, 6.0, paragraph=1, speaker="S2")],
        speakers={"S1": ("Alice", 1.0), "S2": ("Alice", 1.0)},
    )
    for doc in (single, shared):
        assert edited_body(doc, ["Uno.", "Dos."]) == "Uno.\n\nDos.\n"


def test_edited_text_is_escaped_as_the_transcript_is(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc([seg("one", 0.0, 1.0), seg("two", 1.0, 2.0, paragraph=1), seg("three", 2.0, 3.0, paragraph=2)])
    body = edited_body(doc, ["A *bold* claim, [sic] and a_b, _x_.", "# Heading? 1. no", "---"])
    assert body == "A \\*bold\\* claim, \\[sic\\] and a_b, \\_x\\_.\n\n\\# Heading? 1. no\n\n\\---\n"


def test_edited_text_needs_no_block_escape_behind_a_label(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc(
        [seg("Hi.", 0.0, 1.0, speaker="S1"), seg("Hello.", 1.0, 2.0, paragraph=1, speaker="S2")],
        speakers={"S1": ("Alice", 1.0), "S2": ("Bob", 1.0)},
    )
    assert edited_body(doc, ["# one", "- two"]) == "**Alice:** # one\n\n**Bob:** - two\n"


def test_edited_newlines_do_not_start_block_syntax(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc([seg("one", 0.0, 1.0)])
    assert edited_body(doc, ["# not a heading\n- not a list"]) == "\\# not a heading - not a list\n"


def test_empty_edited_texts_are_skipped(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc(
        [
            seg("one", 0.0, 1.0, paragraph=0, chapter=0, speaker="S1"),
            seg("two", 1.0, 2.0, paragraph=1, chapter=0, speaker="S2"),
            seg("three", 2.0, 3.0, paragraph=2, chapter=0, speaker="S1"),
        ],
        chapters={0: "Only"},
        speakers={"S1": ("Alice", 2.0), "S2": ("Bob", 1.0)},
    )
    assert edited_body(doc, ["", "  \n ", "Kept."]) == "## Only\n\n**Alice:** Kept.\n"
    assert edited_body(doc, ["", "", ""]) == "## Only\n"


def test_the_note_follows_the_facts_line(make_doc: MakeDoc, seg: MakeSeg) -> None:
    rendered = render_edited(make_doc([seg("one", 0.0, 1.0)]), ["One."], NOTE)
    assert rendered.split("\n\n") == [
        "# Example Title",
        "Example Channel · 2026-01-01 · 10:00 · https://youtu.be/AAAAAAAAAAA",
        NOTE,
        "One.\n",
    ]


def test_a_document_without_segments_is_its_header_and_note(make_doc: MakeDoc) -> None:
    assert render_edited(make_doc([]), [], NOTE) == (
        f"# Example Title\n\nExample Channel · 2026-01-01 · 10:00 · https://youtu.be/AAAAAAAAAAA\n\n{NOTE}\n"
    )


def test_edited_texts_must_match_the_units(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc([seg("one", 0.0, 1.0), seg("two", 1.0, 2.0, paragraph=1)])
    with pytest.raises(ValueError, match="1 texts for 2 units"):
        render_edited(doc, ["One."], NOTE)


@pytest.mark.parametrize("render", [render_markdown, render_transcript], ids=["context", "transcript"])
def test_missing_speech_is_marked_where_it_falls(
    make_doc: MakeDoc, seg: MakeSeg, render: Callable[[ContextDocument], str]
) -> None:
    doc = make_doc(
        [seg("First part.", 10.0, 20.0, paragraph=0), seg("Last part.", 70.0, 80.0, paragraph=1)],
        language="en",
        duration_s=120.0,
    )
    gaps = (
        Untranscribed(start=90.0, end=95.0),
        Untranscribed(start=2.0, end=6.0),
        Untranscribed(start=30.0, end=42.0),
    )
    marked = doc.model_copy(update={"transcript": doc.transcript.model_copy(update={"untranscribed": gaps})})

    text = render(marked)

    wanted = [
        "(speech not transcribed, 00:02–00:06)",
        "First part.",
        "(speech not transcribed, 00:30–00:42)",
        "Last part.",
        "(speech not transcribed, 01:30–01:35)",
    ]
    assert [text.index(part) for part in wanted] == sorted(text.index(part) for part in wanted)
    assert "not transcribed" not in render(doc)


@pytest.mark.parametrize("render", [render_markdown, render_transcript], ids=["context", "transcript"])
def test_a_mark_inside_a_sentence_stands_before_the_word_that_follows_the_missing_speech(
    make_doc: MakeDoc, seg: MakeSeg, render: Callable[[ContextDocument], str]
) -> None:
    words = tuple(Word(text=t, start=s, end=s + 0.5) for t, s in (("We", 0.0), ("left", 1.0), ("early.", 9.0)))
    doc = make_doc([seg("We left early.", 0.0, 9.5).model_copy(update={"words": words})], language="en")
    gap = Untranscribed(start=3.0, end=8.0)
    marked = doc.model_copy(update={"transcript": doc.transcript.model_copy(update={"untranscribed": (gap,)})})

    assert "We left *(speech not transcribed, 00:03–00:08)* early." in render(marked)


def test_an_edited_paragraph_is_followed_by_the_mark_that_falls_inside_it(make_doc: MakeDoc, seg: MakeSeg) -> None:
    words = tuple(Word(text=t, start=s, end=s + 0.5) for t, s in (("We", 0.0), ("left", 1.0), ("early.", 9.0)))
    doc = make_doc(
        [
            seg("We left early.", 0.0, 9.5, paragraph=0).model_copy(update={"words": words}),
            seg("Then lunch.", 20.0, 22.0, paragraph=1),
        ],
        language="en",
    )
    gap = Untranscribed(start=3.0, end=8.0)
    marked = doc.model_copy(update={"transcript": doc.transcript.model_copy(update={"untranscribed": (gap,)})})

    text = render_edited(marked, ["We left.", "Lunch."], "note")

    assert "We left.\n\n*(speech not transcribed, 00:03–00:08)*\n\nLunch." in text


@pytest.mark.parametrize(
    ("start", "above"),
    [pytest.param(80.0, True, id="lost before the chapter began"), pytest.param(92.0, False, id="lost inside it")],
)
def test_a_mark_stands_on_the_side_of_a_chapter_heading_where_the_speech_was_lost(
    make_doc: MakeDoc, seg: MakeSeg, start: float, above: bool
) -> None:
    doc = make_doc(
        [seg("First.", 0.0, 5.0, paragraph=0, chapter=0), seg("Second.", 100.0, 105.0, paragraph=1, chapter=1)],
        language="en",
        chapters={0: "One", 1: "Two"},
    )
    heading = doc.chapters[1].model_copy(update={"start": 90.0})
    gap = Untranscribed(start=start, end=start + 6)
    marked = doc.model_copy(
        update={
            "chapters": (doc.chapters[0], heading),
            "transcript": doc.transcript.model_copy(update={"untranscribed": (gap,)}),
        }
    )

    text = render_markdown(marked)

    assert (text.index("speech not transcribed") < text.index("Two")) == above


def test_what_was_read_of_missing_speech_stands_in_its_mark(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc([seg("We left.", 0.0, 2.0, paragraph=0), seg("Lunch.", 20.0, 22.0, paragraph=1)], language="en")
    gap = Untranscribed(start=3.0, end=8.0, unclear="we *meet* on\nmonday")
    marked = doc.model_copy(update={"transcript": doc.transcript.model_copy(update={"untranscribed": (gap,)})})

    text = render_markdown(marked)

    assert "*(unclear, 00:03–00:08: we \\*meet\\* on monday)*" in text
    assert "speech not transcribed" not in text


def test_a_mark_inside_chinese_opens_its_emphasis_and_leaves_the_footnote_on_its_word(
    make_doc: MakeDoc, seg: MakeSeg, flag: MakeFlag
) -> None:
    words = tuple(Word(text=t, start=s, end=s + 0.5) for t, s in (("好", 0.0), ("的", 9.0)))
    noted = seg("好的", 0.0, 9.5, flags=[flag("low_confidence", "好的", "好", note="low")])
    doc = make_doc([noted.model_copy(update={"words": words})], language="zh")
    gap = Untranscribed(start=3.0, end=8.0)
    marked = doc.model_copy(update={"transcript": doc.transcript.model_copy(update={"untranscribed": (gap,)})})

    assert "好[^1] *(speech not transcribed, 00:03–00:08)* 的" in render_markdown(marked)
    assert "好 *(speech not transcribed, 00:03–00:08)* 的" in render_transcript(marked)
