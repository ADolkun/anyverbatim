# Words at a change of speaker (E3)

Run 2026-12-28. Aggregates only, on public corpora; no transcript or reference text.

## Why a new measure

WDER scores only words whose time lies inside one reference speaker, so a word stretched into the pause or into the
other speaker's turn drops out of it. `evals/boundaries.py` aligns reference and hypothesis by their text instead, so a
word counts wherever its time put it (CJK by the character).

- **boundary:** the first two tokens of a turn and the last two of the turn before it, where neither utterance overlaps
  another speaker.
- **short:** every token of a turn of at most two tokens ("Yeah.", "对。").
- **inner:** every other token nobody talks over.
- **overlap:** tokens of an utterance another speaker talks over.

Data: AMI SDM (English, 6 meetings), AliMeeting far-field (Mandarin, 8), ASCEND sessions (Mandarin-English, 4), the
stored `d-nemotron-8bit` diarizations and the current `w-runs-lid` rows. Every other recording of each corpus is the dev
half, used to pick parameters.

## Today's number

| corpus | boundary | short | inner | overlap |
|---|---|---|---|---|
| AMI | 36/355 (10.1%) | 19/37 | 50/9863 (0.5%) | 755/11437 (6.6%) |
| AliMeeting | 36/485 (7.4%) | 17/26 | 48/15197 (0.3%) | 3339/34867 (9.6%) |
| ASCEND | 6/35 (17.1%) | 0/3 | 159/4040 (3.9%) | 914/3387 (27.0%) |
| all | 78/875 (8.9%) | 36/66 | 257/29100 (0.9%) | 5008/49691 (10.1%) |

E1 reports 0.2-0.5% WDER for AMI and AliMeeting.

The counts cover only words the engine got: a reference token with no matching text nearby is not counted. Of the
boundary tokens, 355 of 557 matched on AMI, 485 of 738 on AliMeeting and 35 of 53 on ASCEND.

## Cause

At the edges of a turn Whisper's word times run early against the reference: the first word of a turn starts a median
0.43 s early on AMI and 0.26 s on AliMeeting, the last word ends 0.24 s and 0.15 s early. The diarizer's turn starts are
within 0.06 s of the reference at the median.

## Deciding rule (written before any candidate ran)

A candidate passes only if, against today: boundary error over all recordings is lower with a paired bootstrap 95% CI
below 0; it is higher on no corpus and lower on the held-out half; short-turn errors are higher on no corpus; errors
over boundary, short and inner tokens rise on no corpus by more than 0.05 point; overlap errors rise by no more than
0.5 point; and the cases seen on real transcripts are right afterwards. Among passers, the lowest boundary error; a fix
of the cause wins a tie.

## Candidates

Boundary errors of 875, all recordings.

| candidate | errors | note |
|---|---|---|
| today | 78 | |
| carry rule from punctuation alone | 67 | Mandarin meetings carry almost no punctuation from Whisper |
| only the last 0.2 s of a word read | 46 | |
| silence inside a word | 46 | |
| a diarizer turn starting inside a word | 46 | |
| every word read 0.2 s later | 44 | nearly doubled the speaker changes on a transcript whose diarizer holds two channels at once |
| **read 0.2 s later, only once the earlier speaker has stopped** | 44 | added after that finding; the same rule judged it |
| the same plus the carry rule | 40 | shipped |

- Held-out half, boundary errors: 47 today, 29 with the shipped rules (dev half: 31 to 11).
- Lag: from 0.15 to 0.3 s all did about as well (38-44 without the carry rule); 0.4 s gave 52 and 0.5 s 72.
- Reading later passes on its own (change in boundary error -6.0 to -1.9 points, 95% CI). The carry rule on Whisper's
  own punctuation adds no significant gain (-1.4 to +0.1 points). It is in for punctuated text, below, and because the
  time correction alone leaves the fragments seen on real transcripts where they were.
- The comma guard was added after the punctuated run: without it the carry rule moved answers the punctuator set off
  with a comma, and AliMeeting's short-turn errors went from 11 to 14. With it they are 11 again and the boundary errors
  are the same. Moving only words of the previous sentence's speaker also kept the short turns, with 3 more boundary
  errors.
- A second addition, after the pipeline was run through on one seen case: the punctuator wrote the "？" the carry rule
  needs in 1 of 5 tries, so "一" and "千" of one number stayed with two speakers. A Chinese digit whose unit follows at
  once now takes the unit's speaker, and the case came out right in 5 of 5. Its evidence is that one case: it is the
  only number split between speakers in the 13 transcripts below. Review widened it from the last digit to the whole
  number before a unit, since moving one digit of "二十五" left two other numbers, and limited it to words that read as
  one number.

## Shipped

`uv run --group eval python -m evals.run_boundaries`, on Whisper's own punctuation:

| corpus | boundary | short | inner | overlap |
|---|---|---|---|---|
| AMI | 11/355 | 17/37 | 31/9863 | 564/11437 |
| AliMeeting | 23/485 | 11/26 | 31/15197 | 3012/34867 |
| ASCEND | 6/35 | 0/3 | 155/4040 | 903/3387 |
| all | 40/875 (4.6%) | 28/66 | 217/29100 (0.7%) | 4479/49691 (9.0%) |

`--punctuator sonnet`: the pipeline's own stretches, punctuated by its punctuation stage (Claude Sonnet, low effort),
before and after the carry rule. This is the path a Mandarin transcript takes, since the marks first exist there.

| corpus | rule | boundary | short | inner | overlap |
|---|---|---|---|---|---|
| AMI | lag | 15/355 | 17/37 | 37/9864 | 651/11436 |
| AMI | lag+carry | 10/355 | 17/37 | 30/9864 | 556/11436 |
| AliMeeting | lag | 23/485 | 11/26 | 31/15198 | 3039/34866 |
| AliMeeting | lag+carry | 12/485 | 11/26 | 24/15198 | 2906/34866 |
| ASCEND | lag | 6/37 | 0/3 | 170/4111 | 945/3496 |
| ASCEND | lag+carry | 6/37 | 0/3 | 169/4127 | 937/3500 |
| all | lag | 44/877 | 28/66 | 238/29173 | 4635/49798 |
| all | lag+carry | 28/877 (3.2%) | 28/66 | 223/29189 | 4399/49802 |

## Real transcripts

13 stored diarized transcripts, replayed with no LLM call. "Carried" is one or two words after a sentence end that go to
one speaker while the sentence goes on with another.

| | today | shipped |
|---|---|---|
| speaker changes | 2529 | 2321 |
| changes mid-sentence | 887 | 663 |
| carried fragments | 503 | 134 |

About 1.3% of words change speaker. Most fragments left are "yeah,", "no,", "okay," and "right,": the comma guard leaves
them with whoever the diarizer heard. The two cases seen (a number's first character and a word's first character left
with the previous speaker) come out right. Run through the build path with fresh punctuation, the number stays whole in
5 of 5 tries, but the word before the question still stays with the previous speaker in the 4 tries where the punctuator
puts no full stop before it.

## Against the audio

Two sets of moved word groups from the 13 transcripts: 120 sampled at random from those that join a neighbour's speaker
(60 moved by the later reading, 60 by the carry rule), and all those that end up alone between two other speakers' words
(90 judged). Whisper large-v3 transcribed the 3 s on each side of the diarizer's turn edge, and the side that holds the moved
words judged the move. This tests which side of the diarizer's edge a word was spoken on, not the edge itself. One
recording had no audio and is not sampled.

| moved | right | wrong | heard on neither side | on both | no turn edge near |
|---|---|---|---|---|---|
| to a neighbour, later reading | 41 | 3 | 15 | 1 | 0 |
| to a neighbour, carry rule | 28 | 1 | 21 | 1 | 9 |
| alone | 49 | 4 | 28 | 2 | 7 |

Of those the audio settled, 69 of 73 moves to a neighbour are right and 49 of 53 moves that stand alone. Three of the 4
wrong moves to a neighbour push a sentence's last word to the next speaker.

That cost shows in the transcripts too: one or two words that close a sentence but sit with the next speaker go from
191 to 239. A mirror rule that gives them back was tried and left out. It brought the count to 125 and the punctuated
boundary errors from 28 to 27, but against the audio it was right 21 times and wrong 11 (48 unsettled), and on one build
of a seen case it moved a question back to the wrong speaker.

## What it does not fix

- Words Whisper timed wrongly by most of a second stay wherever their times put them unless punctuation shows the
  sentence they belong to.
- A sentence's last word can now go to the next speaker (above).
- E1's WDER, which scores only words inside one reference speaker, rises with the later reading (no carry rule there):
  errors 111 to 113 of 18914 on AMI, 72 to 88 of 33378 on AliMeeting, 355 to 356 of 4978 on ASCEND.
- Short answers are still wrong 28 times in 66. Against today, 10 short-turn tokens became right and 2 wrong, both by
  the later reading.
- A diarizer that holds one voice as two channels at once still labels it by a near coin flip.
- ASCEND is stitched from utterances and did not move.
- Only Whisper's word times are read later. The carry and number rules run for every engine and are unmeasured outside
  Whisper.
- A number can stay split where the number rule does not reach ("二十" and "五万"). `numerals` then leaves both halves
  in characters, also where they are two figures by two speakers. None of the 1934 speaker changes in the 9 documents of
  the stored library has a figure on both sides; 8 of 8388 in the documents the LLM-edit eval keeps there do, copies
  included.
