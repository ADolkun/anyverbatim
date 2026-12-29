"""Which stretches of a recording may be in a language that was not configured.

Cohere writes speech in a language it does not know as English or Mandarin, fluent or not. Whisper's detector, asked
about a few seconds at a time, puts little on the configured languages there. It also does so now and then on real
English or Mandarin, so a flag only says the words are unsure, and a recording gets flags at all only when somewhere
in it the detector is nearly certain.
"""

from collections.abc import Sequence

from anyverbatim.asr.chunks import Region
from anyverbatim.asr.models import ChunkHypothesis, LanguageScore

_WINDOW_S = 10.0
_PIECE_S = 8.0
_JOIN_GAP_S = 1.0
_MIN_WINDOW_S = 2.0
# A window costs about as much as a chunk, so only chunks the detector doubted are looked into.
SURE_CHUNK = 0.8
_CERTAIN = 0.05
_CERTAIN_WINDOWS = 3
_CERTAIN_SHARE = 0.01
_DOUBTFUL = 0.5


def language_windows(speech: Sequence[Region]) -> list[Region]:
    """Return the speech in stretches of at most ten seconds, leaving out those too short to judge."""
    found: list[Region] = []
    for region in speech:
        start = region.start
        while region.end - start > _WINDOW_S:
            found.append(Region(start, start + _PIECE_S))
            start += _PIECE_S
        if found and start - found[-1].end < _JOIN_GAP_S and region.end - found[-1].start <= _WINDOW_S:
            found[-1] = Region(found[-1].start, region.end)
        else:
            found.append(Region(start, region.end))
    return [window for window in found if window.end - window.start >= _MIN_WINDOW_S]


def doubtful(rows: Sequence[ChunkHypothesis]) -> tuple[list[LanguageScore], list[LanguageScore]]:
    """Return one file's windows and its gaps without words that may be in another language."""
    scores = [score for row in rows for score in row.scores]
    windows = [score for score in scores if not score.gap]
    certain = sum(score.p is not None and score.p < _CERTAIN for score in windows)
    if certain < _CERTAIN_WINDOWS or certain < _CERTAIN_SHARE * len(windows):
        return [], []
    return (
        [score for score in windows if score.p is not None and score.p < _DOUBTFUL and score.other_first],
        [score for score in scores if score.gap and score.p is not None and score.p < _DOUBTFUL],
    )
