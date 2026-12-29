import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import groupby

from anyverbatim.contract import ContextDocument, Flag, RecordingSource, Segment, Untranscribed, YouTubeSource
from anyverbatim.text import segment as seg

_HOUR = 3600
_WATCH_URL = "https://youtu.be/"

# `_` only emphasises at a word edge; escaping it inside identifiers would just add noise. `&` is escaped only
# where it would start an HTML entity, so "AT&T" and "R&D" stay untouched. Every `~` is escaped, because GFM
# strikes through text between single tildes as well as double ones.
_ESCAPE = re.compile(
    r"[\\`*\[\]<>~]"
    r"|(?<![^\W_])_"
    r"|_(?![^\W_])"
    r"|&(?=#\d+;|#[xX][0-9a-fA-F]+;|[A-Za-z][A-Za-z0-9]*;)"
)

# A block marker at the start of a paragraph that nothing precedes: the escaped text keeps `-`, `+`, `#` and the
# `.` or `)` of a number. A run of `*` or `_` is already escaped by _ESCAPE, so only `---` needs its own case.
_BLOCK_START = re.compile(r"^(?:(?=#{1,6}(?:\s|$))|(?=[-+](?:\s|$))|\d{1,9}(?=[.)](?:\s|$)))")
_RULE = re.compile(r"-{3,}")

# The edit stage that records the replaced text for flags whose footnote shows a "was" value.
_BEFORE_STAGE = {"entity_corrected": "correction", "numeric_fixed": "numeric"}
# Timing and overlap provenance for programs; they say nothing a reader of the text can act on.
_JSON_ONLY = frozenset({"timing_interpolated", "overlapping_speech"})
_ORIGIN = {"voice_memos": "Voice Memos"}
# Ideographs, CJK symbols and punctuation, and fullwidth forms: a boundary next to one takes no space.
_CJK = re.compile(r"[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]")
# What a segment may end with after its last word (closers, and General Punctuation such as … — ” ’) or start with
# before its first (openers); the boundary is judged by the characters beyond them.
_TRAILING = re.compile(r"[\u2000-\u206f\"')）】」』》〕\]]+$")
_LEADING = re.compile(r"^[\u2000-\u206f\"'(（「『《【〔\[]+")


TRANSCRIPT_MD = "transcript.md"
EDITED_MD = "edited.md"


@dataclass(frozen=True, slots=True)
class Unit:
    """One paragraph of one chapter, as the edit sees it: its speaker id (None when undiarized) and chapter index."""

    text: str
    speaker: str | None
    chapter: int | None


def render_markdown(doc: ContextDocument) -> str:
    return _Renderer(doc, timed=True).render()


def render_transcript(doc: ContextDocument) -> str:
    return _Renderer(doc, timed=False).render()


def units(doc: ContextDocument) -> list[Unit]:
    return [
        Unit(
            text=_joined([s.text for s in group], [_one_line(s.text).strip() for s in group]),
            speaker=doc.paragraphs[group[0].paragraph].speaker,
            chapter=group[0].chapter,
        )
        for group in _groups(doc)
    ]


def render_edited(doc: ContextDocument, texts: Sequence[str], note: str) -> str:
    """Render `texts`, one per `units(doc)` entry, in `transcript.md`'s layout with `note` after the facts line.

    `note` is markdown the caller has already escaped. A unit whose text is empty is left out.
    """
    return _Renderer(doc, timed=False, texts=texts, note=note).render()


def _groups(doc: ContextDocument) -> list[list[Segment]]:
    return [list(group) for _, group in groupby(doc.segments, key=lambda s: (s.paragraph, s.chapter))]


class _Renderer:
    def __init__(
        self, doc: ContextDocument, *, timed: bool, texts: Sequence[str] | None = None, note: str = ""
    ) -> None:
        self._doc = doc
        self._timed = timed
        self._groups = _groups(doc)
        if texts is not None and len(texts) != len(self._groups):
            msg = f"{len(texts)} texts for {len(self._groups)} units"
            raise ValueError(msg)
        self._texts = texts
        self._note = note
        self._hours = doc.source.duration_s >= _HOUR
        self._footnotes: list[str] = []
        self._inline: dict[int, dict[int, list[str]]] = {}
        self._names = {speaker.id: speaker.label for speaker in doc.speakers}
        # Ids that share a name are one person, so a document whose speakers all share one name needs no labels.
        self._labelled = len(set(self._names.values())) > 1

    def render(self) -> str:
        # The body is rendered first: the provenance line reports how many flags it actually marked.
        body = self._body()
        blocks = [*self._header(), *body]
        if self._footnotes:
            blocks.append("\n".join(f"[^{number}]: {text}" for number, text in enumerate(self._footnotes, start=1)))
        return "\n\n".join(blocks) + "\n"

    def _header(self) -> list[str]:
        source = self._doc.source
        if isinstance(source, YouTubeSource):
            facts = [escape(source.channel)]
            if source.upload_date is not None:
                facts.append(source.upload_date.isoformat())
            facts += [self._clock(source.duration_s), f"{_WATCH_URL}{source.id}"]
        else:
            facts = self._recording_facts(source)
        if self._labelled:
            facts.append(f"Speakers: {self._shares()}")
        title = source.title if isinstance(source, YouTubeSource) else source.title.strip() or source.file_name
        header = [f"# {escape(title)}", " · ".join(facts)]
        if self._timed:
            return [*header, self._provenance()]
        return [*header, self._note] if self._texts is not None else header

    def _recording_facts(self, source: RecordingSource) -> list[str]:
        facts: list[str] = []
        if source.recorded_at is not None:
            facts.append(f"Recorded {_recorded(source.recorded_at)}")
        facts += [self._clock(source.duration_s), escape(_ORIGIN.get(source.origin, source.file_name))]
        return facts

    def _shares(self) -> str:
        talk: dict[str, float] = {}
        for speaker in self._doc.speakers:
            name = self._names[speaker.id]
            talk[name] = talk.get(name, 0.0) + speaker.speech_s
        total = sum(talk.values())
        return " · ".join(
            f"{escape(name)} ({round(100 * seconds / total) if total else 0}%)" for name, seconds in talk.items()
        )

    def _provenance(self) -> str:
        transcript = self._doc.transcript
        flags = len(self._footnotes)
        parts = [f"Transcript: {escape(self._source_label())}"]
        if isinstance(self._doc.source, RecordingSource) and transcript.languages:
            parts.append(f"languages: {', '.join(transcript.languages)}")
        parts += [
            f"punctuation: {transcript.punctuation}",
            f"corrected by: {escape(transcript.correction_llm or 'none')}",
            f"{flags} flag" if flags == 1 else f"{flags} flags",
        ]
        return " · ".join(parts)

    def _source_label(self) -> str:
        runs = {run.id: run for run in self._doc.transcript.runs}
        used = {segment.source.run for segment in self._doc.segments}
        labels: list[str] = []
        for run in runs.values():
            if used and run.id not in used:
                continue
            label = {"caption_manual": "manual captions", "caption_auto": "auto captions"}.get(
                run.kind, run.engine or run.id
            )
            if label not in labels:
                labels.append(label)
        return " + ".join(labels)

    def _body(self) -> list[str]:
        doc = self._doc
        blocks: list[str] = []
        if self._timed and not doc.chapters:
            blocks.append("## Transcript")
        current_chapter: int | None = None
        grouped = self._blocks()
        before, after, trailing = self._place_marks(grouped)
        for block in grouped:
            early = before.get(block[0], [])
            chapter_index = self._groups[block[0]][0].chapter
            if chapter_index is not None and chapter_index != current_chapter:
                chapter = doc.chapters[chapter_index]
                blocks += [self._mark(gap) for gap in early if gap.start < chapter.start]
                early = [gap for gap in early if gap.start >= chapter.start]
                title = escape(chapter.title)
                if self._timed:
                    blocks.append(f"## {self._link(chapter.start)} {title}")
                elif title.strip():
                    blocks.append(f"## {title}")
                current_chapter = chapter_index
            blocks += [self._mark(gap) for gap in early]
            text = self._paragraph(block)
            if self._timed or text:
                blocks.append(text)
            blocks += after.get(block[0], [])
        return blocks + trailing

    def _mark(self, gap: Untranscribed) -> str:
        span = f"{self._clock(gap.start)}–{self._clock(gap.end)}"
        if gap.unclear is not None:
            return f"*(unclear, {span}: {escape(_one_line(gap.unclear))})*"
        why = ", probably another language" if gap.maybe_other_language else ""
        return f"*(speech not transcribed{why}, {span})*"

    def _place_marks(
        self, grouped: list[list[int]]
    ) -> tuple[dict[int, list[Untranscribed]], dict[int, list[str]], list[str]]:
        """Put each mark for missing speech where it falls in the text.

        Returns the marks that stand before and after a block, by the block's first group, and those after the last
        one. A mark inside a paragraph goes into `_inline`, before the first word that follows the missing speech.
        """
        block_of = {segment.id: block[0] for block in grouped for index in block for segment in self._groups[index]}
        before: dict[int, list[Untranscribed]] = {}
        after: dict[int, list[str]] = {}
        trailing: list[str] = []
        for gap in sorted(self._doc.transcript.untranscribed, key=lambda u: u.start):
            mark = self._mark(gap)
            spot = _first_from(self._doc.segments, gap.start)
            if spot is None:
                trailing.append(mark)
                continue
            segment, offset = spot
            head = block_of[segment.id]
            if offset == 0 and segment.id == self._groups[head][0].id:
                before.setdefault(head, []).append(gap)
            elif self._texts is not None:
                # An edited paragraph has no word of the transcript to put the mark before.
                after.setdefault(head, []).append(mark)
            else:
                self._inline.setdefault(segment.id, {}).setdefault(offset, []).append(mark)
        return before, after, trailing

    def _blocks(self) -> list[list[int]]:
        """Group the segment groups into rendered paragraphs: one per paragraph and chapter, one person's turns joined.

        Paragraphs of two ids that share a name are one person's, so they join where the paragraph splitter itself
        would not have broken them: no chapter start, a short pause, and the joined block within its size limits.
        A block lists the indices of its groups, which are also the indices of `units` and of the edited texts.
        """
        blocks: list[list[int]] = []
        for index, segments in enumerate(self._groups):
            if blocks and self._same_person(blocks[-1], segments):
                blocks[-1].append(index)
            else:
                blocks.append([index])
        return blocks

    def _same_person(self, block: list[int], following: list[Segment]) -> bool:
        first_segment = self._groups[block[0]][0]
        last, first = self._groups[block[-1]][-1], following[0]
        before, after = last.speaker, first.speaker
        if before is None or after is None or before == after or self._names[before] != self._names[after]:
            return False
        return (
            last.chapter == first.chapter
            and last.maybe_other_language == first.maybe_other_language
            and first.start - last.end < seg.PARAGRAPH_PAUSE_S
            and sum(len(self._groups[index]) for index in block) + len(following) <= seg.PARAGRAPH_MAX_SENTENCES
            and following[-1].end - first_segment.start < seg.PARAGRAPH_MAX_S
        )

    def _paragraph(self, block: list[int]) -> str:
        first = self._groups[block[0]][0]
        paragraph = self._doc.paragraphs[first.paragraph]
        start = paragraph.start if first.id == paragraph.first_segment else first.start
        head = [self._link(start)] if self._timed else []
        if self._labelled and paragraph.speaker is not None:
            head.append(f"**{escape(self._names[paragraph.speaker])}:**")
        text = self._text(block)
        if text and first.maybe_other_language:
            end = self._groups[block[-1]][-1].end
            span = f"{self._clock(first.start)}–{self._clock(end)}"
            text = f"*(unsure, may be another language, {span}:* {text} *)*"
        if not self._timed:
            if not text:
                return ""
            if not head:
                text = _escape_block_start(text)
        head.append(text)
        return " ".join(head)

    def _text(self, block: list[int]) -> str:
        if self._texts is not None:
            edited = [self._texts[index] for index in block]
            return _joined(edited, [escape(text).strip() for text in edited])
        segments = [segment for index in block for segment in self._groups[index]]
        return _joined([segment.text for segment in segments], [self._segment(segment) for segment in segments])

    def _segment(self, segment: Segment) -> str:
        text = _one_line(segment.text)
        escaped = _escape_positions(text)
        markers: dict[int, list[str]] = {}
        flags = _visible_flags(segment) if self._timed else []
        for flag in sorted(flags, key=lambda f: (f.char_end, f.char_start, f.kind, f.note)):
            self._footnotes.append(self._footnote(segment, flag))
            markers.setdefault(flag.char_end, []).append(f"[^{len(self._footnotes)}]")
        for offset, marks in self._inline.get(segment.id, {}).items():
            # Markdown opens no emphasis straight after a letter, a Chinese character included.
            space = " " if offset and text[offset - 1].isalnum() else ""
            markers.setdefault(offset, []).append(space + "".join(f"{mark} " for mark in marks))
        out: list[str] = []
        for offset, char in enumerate(text):
            out += markers.get(offset, [])
            out.append(f"\\{char}" if offset in escaped else char)
        out += markers.get(len(text), [])
        return "".join(out).strip()

    def _footnote(self, segment: Segment, flag: Flag) -> str:
        head = f"{self._clock(segment.start)} — {flag.kind}"
        parts = [f"{head}: {escape(flag.note)}" if flag.note else head]
        before = _before_text(segment, flag)
        if before is not None:
            parts.append(f"was {escape(before)}")
        if flag.readings:
            heard = " / ".join(f"{escape(r.text)} ({escape(r.source)})" for r in flag.readings)
            parts.append(f"heard {heard}")
        return "; ".join(parts)

    def _link(self, seconds: float) -> str:
        source = self._doc.source
        if isinstance(source, YouTubeSource):
            return f"[{self._clock(seconds)}]({_WATCH_URL}{source.id}?t={_whole(seconds)})"
        return f"[{self._clock(seconds)}]"

    def _clock(self, seconds: float) -> str:
        total = _whole(seconds)
        minutes, secs = divmod(total, 60)
        if self._hours:
            hours, minutes = divmod(minutes, 60)
            return f"{hours}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"


def _first_from(segments: Sequence[Segment], moment: float) -> tuple[Segment, int] | None:
    """Find the first word that starts at `moment` or later: its segment and its offset in the segment's text."""
    for segment in segments:
        if not segment.words:
            if segment.start >= moment:
                return segment, 0
            continue
        text = _one_line(segment.text)
        cursor = 0
        for index, word in enumerate(segment.words):
            at = text.find(word.text, cursor)
            if word.start >= moment:
                return segment, 0 if index == 0 else at if at >= 0 else cursor
            if at >= 0:
                cursor = at + len(word.text)
    return None


def _whole(seconds: float) -> int:
    return math.floor(seconds)


def _recorded(moment: datetime) -> str:
    offset = moment.strftime("%z")
    return f"{moment:%Y-%m-%d %H:%M} {offset[:3]}:{offset[3:5]}"


def _joined(sources: Sequence[str], rendered: Sequence[str]) -> str:
    """Join rendered pieces with one space where Latin script meets Latin script, and with none at CJK.

    The boundary is judged on `sources`, the pieces' text before escaping and footnote markers.
    """
    out = ""
    left = ""
    for source, text in zip(sources, rendered, strict=True):
        if not text:
            continue
        stripped = source.strip()
        if out:
            right = _LEADING.sub("", stripped)[:1]
            out += "" if _CJK.match(left) or _CJK.match(right) else " "
        out += text
        left = _TRAILING.sub("", stripped)[-1:]
    return out


def _escape_positions(text: str) -> set[int]:
    return {match.start() for match in _ESCAPE.finditer(text)}


def _escape_block_start(text: str) -> str:
    if _RULE.fullmatch(text):
        return f"\\{text}"
    return _BLOCK_START.sub(lambda match: f"{match.group()}\\", text, count=1)


def _one_line(text: str) -> str:
    return text.replace("\r", " ").replace("\n", " ")


def escape(text: str) -> str:
    """`text` on one line, with every character Markdown would read as markup escaped."""
    flat = _one_line(text)
    escaped = _escape_positions(flat)
    return "".join(f"\\{char}" if offset in escaped else char for offset, char in enumerate(flat))


def _visible_flags(segment: Segment) -> list[Flag]:
    low_confidence = [flag for flag in segment.flags if flag.kind == "low_confidence"]
    return [
        flag
        for flag in segment.flags
        if flag.kind not in _JSON_ONLY
        and (
            flag.kind != "numeric_single_source"
            or any(flag.char_start < low.char_end and low.char_start < flag.char_end for low in low_confidence)
        )
    ]


def _before_text(segment: Segment, flag: Flag) -> str | None:
    stage = _BEFORE_STAGE.get(flag.kind)
    if stage is None:
        return None
    span = segment.text[flag.char_start : flag.char_end]
    # Edits carry no offsets, and a changed run can be narrower than the flagged span (十五→五十 inside 五十个百分点),
    # so an edit whose text lies inside the span, or contains it, counts; an exact match wins over a partial one.
    edits = [edit for edit in segment.edits if edit.stage == stage and edit.before]
    exact = [edit.before for edit in edits if edit.after == span]
    overlapping = [edit.before for edit in edits if edit.after and (edit.after in span or span in edit.after)]
    matches = exact or overlapping
    return matches[-1] if matches else None
