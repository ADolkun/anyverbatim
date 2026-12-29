# Reading speech that got no words, as unsure

Run 2026-12-29. Aggregates only. `c-lid` marks two seconds or more without words. Each such stretch of at most 30 s is
now read on its own by Cohere and by Whisper, unless it is labelled as another language or the language Whisper hears
first there is not a configured one. Both are told that language. Cohere's reading is shown, in the mark only, when the
two share at least four units in order and at least half of their units, neither repeats a block four times or more,
and neither holds a stock phrase. A unit is a Han character or a word; hesitations do not count towards agreement.

## Rule (written before any scoring)

1. Text outside the marks is identical to main's. Any difference fails.
2. Every unit of every reading is judged against the reference in and 2 s around the stretch: right (said, in that
   language), translated, or made up. More than 20% made up leaves the reading out of the product. Under 10 readings in
   all, the share is not judged: report the counts and ask.
3. A loop or a stock phrase in any shown reading fails.
4. The owner's own recordings: every reading is listed and reported privately, never here.

The agreement thresholds were not tuned on any of the audio below.

## Public audio

The first 18 meetings and sessions (6 AMI, 8 AliMeeting, 4 ASCEND test; 8.5 h) gave only 8 readings, under rule 2's
ten. The counts were reported, and the amount of further audio was then fixed before reading any of it: every ASCEND
train clip, joined into 62 ten-minute recordings (10.3 h). Both were judged together. The judge was Claude, one pass.

| | readings | units | said | translated | made up |
|---|---|---|---|---|---|
| 18 meetings and sessions | 8 | 81 | 65 | 0 | 16 (19.8%) |
| 62 ASCEND train recordings | 6 | 91 | 84 | 0 | 7 (7.7%) |
| together | 14 | 172 | 149 | 0 | 23 (13.4%) |

No reading loops or holds a stock phrase.

After the judging the code was tightened by review: nothing is read where the language heard first is not a configured
one, the stock phrase list is longer and holds Traditional script, a contraction is one word, and a loop of any block
length counts. All 101 public stretches were then read again with the final code: the same 14 readings, none added,
dropped or changed.

## Text outside the marks (rule 1)

On 14 of the public meetings and sessions, 967 rows, neither a row nor the text differs from main's. The other 4 AMI
meetings and the ASCEND train recordings were not compared with main.

## Limits

- Few readings, and one judge. On the meetings alone the share is one unit under the line.
- "Translated: 0" is about these corpora. If the detector names the wrong language for a short stretch, both engines
  may translate it alike, which agreement does not catch.
- A block repeated three times passes.
- Two readings in different Chinese scripts can fail to agree, which only loses a reading.
- Most lost speech still has no reading: the two engines do not agree on it.
