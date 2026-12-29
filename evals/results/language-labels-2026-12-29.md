# Labelling speech in a language that was not configured

Run 2026-12-29. Aggregates only. `c-lid` often writes speech in a third language as if it were Mandarin or English. This
measures whether Whisper's language detector, asked about windows of at most ten seconds with every language open,
can say where that happens. It recovers nothing: words stay and are labelled unsure.

## First rule: one threshold, and why it was not enough

Flag a window when the configured languages together get under T. T was the largest of 0.01, 0.02, 0.05, 0.1 and 0.2
that loses at most 0.1% of the reference words on AMI and AliMeeting and no passage on ASCEND. It picked 0.05, which
flagged 99% or more of the windows of three public sets of clean speech in languages Cohere does not write (two FLEURS
languages, one OpenSLR corpus). Conversation that mixes such a language with English scores higher than clean speech,
so this threshold alone flags little of it.

## Rule used (written before the held-out audio was built or scored)

- Windows are measured inside chunks whose language probability is under 0.8, and on every stretch without words.
- A recording passes the gate with three or more windows under 0.05 that are also 1% or more of its windows.
- In a passing recording, a window under 0.5 with a language first that was not configured is labelled, and so is a
  stretch without words under 0.5.

Held-out audio, ten minutes each: 12 zh/en recordings from ASCEND's train clips, and 18 that mix such clips with
blocks of 5%, 15% or 40% speech in one of the three other languages, short English clips between them.

Figures "by window" count the detector's windows against the reference. "In the transcript" runs `c-lid` on the mixed
recordings and counts what the finished document labels.

| | required | by window | in the transcript |
|---|---|---|---|
| zh/en only: reference words labelled | at most 0.1% | 0 of 22,393; none of 12 passes the gate | not run; nothing can be labelled |
| mixed, 15% and 40%: recordings that pass the gate | all | 12 of 12 | 12 of 12 |
| mixed, 15% and 40%: third-language speech the voice detector found, labelled, per language | at least 70% | 81%, 91%, 71% | 99%, 98%, 91% |
| mixed, 15% and 40%: zh/en words labelled, per language | at most 2% | 0.18%, 0.30%, 2.03% | 0.18%, 0.32%, 1.83% |
| mixed, 15% and 40%: words written during third-language speech, labelled, per language | | | 99%, 88%, 69% (of 250, 209 and 154) |
| extra time for a two-hour meeting, estimated | at most 5 min | 1.0 to 4.8 min on three meetings; not on all audio, see below | |

The transcript column is higher than the window one for third-language speech mostly because it counts labels on
stretches without words: 77%, 58% and 84% of that speech is under one, and 30%, 54% and 20% under labelled text. A word
is labelled by where its own middle falls, a figure is labelled whole, and a word or two at the start or end of a
sentence goes with the longer stretch of words beside it. The last two rules were added in review, after this audio had been seen. Labelling
whole sentences instead, those with at least half their letters in labelled windows, was tried on the same audio and
labelled 2.9% of the zh/en words.

At 5% other speech, 2 of 6 recordings pass the gate, and under half of that speech is labelled in the two languages
where any is. AMI, AliMeeting and ASCEND test recordings, seen while the rule was made, do not pass the gate.

## Limits

- The third-language audio is read clips, not conversation; real code-switching is likely harder.
- Quiet speech that the voice detector misses gets no label. Counted over each clip from its first sample to its last,
  silence and missed speech included, 69%, 55% and 57% was labelled by window, and 96%, 79% and 88% in the
  transcript.
- A short or rare passage in another language gets no label.
- A label is not proof: accented English or Mandarin can get one.
- False labels on stretches without words ("probably another language") had no bar. In the 12 recordings at 15% and 40%, 140
  of 142 stretches lying mostly in third-language speech got the label, and so did 4 of 10 lying mostly in zh/en speech.
  It asks only for the configured languages under 0.5, so laughter or music in a passing recording can get it too.
- The extra time is not timed end to end. It is windows measured times 0.84 s each, the cost on an idle Mac. By that
  estimate 11 of the 30 held-out recordings would take more than five minutes longer per two hours, up to 10, and audio
  where the detector doubts every chunk up to about 15.
- By window, words labelled are the share of each reference utterance that falls in a flagged window. In the
  transcript, they are the words `c-lid` wrote whose middle falls in the utterance, by the engine's word times, which
  are rough.
