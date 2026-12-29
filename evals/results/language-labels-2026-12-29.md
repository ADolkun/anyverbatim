# Labelling speech in a language that was not configured

Run 2026-12-29. Aggregates only. `c-lid` writes speech in a third language as if it were Mandarin or English. This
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

| | required | measured |
|---|---|---|
| zh/en only: reference words labelled | at most 0.1% | 0 of 22,393; none of 12 passes the gate |
| mixed, 15% and 40%: recordings that pass the gate | all | 12 of 12 |
| mixed, 15% and 40%: speech in the third language labelled, per language | at least 70% | 81%, 92%, 71% |
| mixed, 15% and 40%: zh/en words labelled | at most 2% | 0.87% (by language 0.18%, 0.30%, 2.03%) |
| extra time for a two-hour meeting | at most 5 min | 1.0 to 4.8 min |

At 5% other speech, 2 of 6 recordings pass the gate, and under half of that speech is labelled in the two languages
where any is. AMI, AliMeeting and ASCEND test recordings, seen while the rule was made, do not pass the gate.

## Limits

- The third-language audio is read clips, not conversation; real code-switching is likely harder.
- A short or rare passage in another language gets no label.
- A label is not proof: accented English or Mandarin can get one.
- A recording where the detector doubts most chunks takes longer: up to about 15 minutes more per two hours.
- Words labelled are counted by the share of each reference utterance that falls in a flagged window, from the
  detector's windows alone; no transcript of the held-out audio was made.
