# ASR selection results

Each `asr-<date>.md` here is written by `uv run python -m evals.run_asr decide`. It holds aggregates only:

- files appear as generic labels (`zh-01`, `en-01`), never by video id or title;
- no transcript, reference, caption or context text;
- the screening table, the absolute error against the one manual reference, the blind A/B win rates, speed and
  memory, the quality-gate inputs, and the decision with every check that led to it.

Everything else (audio, plans, hypotheses, judge verdicts, A/B sessions and decisions, the full report) stays in
the private eval directory, `$ANYVERBATIM_EVAL_DIR`.

## How a result is produced

```bash
export ANYVERBATIM_EVAL_DIR=~/.local/share/anyverbatim/eval
uv run python -m evals.run_asr vad                        # shared speech regions, ≤30 s chunk plan, windows
uv run python -m evals.run_asr asr --hyp w-prod           # one hypothesis at a time; resumable per chunk
uv run python -m evals.run_asr cleanup --hyp q-base       # after its outputs are complete
uv run python -m evals.run_asr captions                   # yt-auto pseudo-hypothesis and ref-manual reference
uv run python -m evals.run_asr screen                     # disputes, automatic metrics, blind LLM judge sample
uv run python -m evals.run_asr session --control w-prod --challenger q-ctx   # both must be complete on every file
uv run python -m evals.run_asr listen                     # the owner's blind terminal A/B
uv run python -m evals.run_asr report
uv run python -m evals.run_asr decide
```

The LLM judge only screens challengers. The decision comes from the blind two-option human A/B, and only once every
span has a decision (`listen` brings skipped spans back). A challenger replaces Whisper anywhere only if its overall
win rate's Wilson 95% lower bound is above 0.5, and in a language only if that language's lower bound is above 0.5
too, it is non-inferior on
numeric and entity spans (point estimate at least 0.5, lower bound above 0.40), its quality gates hold, and its
CER on the manual reference is within one point of the control's. Otherwise Whisper stays. See
`evals/decide.py` for the exact rule and tolerances.

# Correction-LLM results

Each `correction-<date>.md` here is written by `uv run python -m evals.run_correction decide`. It follows the same
privacy rules as the ASR results: aggregates only, files as generic labels (`zh-01`, `en-01`), candidates by id
(`c-sonnet`, `l-qwen35-9b`), and no transcript, reading, caption or context text.

It holds the judge screening of every candidate (fix precision, over-correction and net errors removed per hour, with
95% intervals), the guard false-reject shares, the owner's labels of the picked candidate with the judge-human
agreement, the change in error against the one manual reference, cost, and the decision with every check behind it.

## How a result is produced

```bash
export ANYVERBATIM_EVAL_DIR=~/.local/share/anyverbatim/eval
uv run python -m evals.run_correction base --hyp w-prod             # normalize and punctuate once: the shared base
uv run python -m evals.run_correction correct --candidate c-sonnet  # the production correction, per candidate
uv run python -m evals.run_correction correct --candidate c-haiku
uv run python -m evals.run_correction correct --candidate l-qwen35-9b
uv run python -m evals.run_correction correct --candidate x-gpt61-medium   # external: needs the factory variable below
uv run python -m evals.run_correction screen                        # edit disputes, blind judge sample, the pick
uv run python -m evals.run_correction session                       # the picked candidate's edits, blind A/B
uv run python -m evals.run_correction listen                        # the owner's blind terminal A/B
uv run python -m evals.run_correction report
uv run python -m evals.run_correction decide                        # prints the decision JSON, writes the file
uv run python -m evals.run_correction cleanup --candidate l-qwen35-9b   # last: deletes the local weights
```

`cleanup` comes last and is skipped when the local model wins and the owner keeps its weights.

An external candidate (`x-gpt61-medium`, `x-gpt61-high`: model `gpt-6.1-sol` at reasoning effort `medium` or `high`)
uses a model the repo cannot call itself. Set `ANYVERBATIM_EVAL_CLIENT_FACTORY=package.module:function`; `correct`
imports it and calls `function(model="<model>", effort="<effort>")`, keyword arguments only. The result must be a
`anyverbatim.LLMClient`: a string `id` property and `complete(request) -> LLMResponse`. The harness makes no readiness
call for it, so the factory must raise (preferably `anyverbatim.errors.ConfigError`) when its model is unreachable.
An unset variable, an import failure, or an object without `id` and `complete` stops the run with a `ConfigError`;
nothing falls back to another client. The run is keyed `external:<model>@<effort>`, so each effort is its own run
and an effort change never resumes the other's checkpoints. External candidates have no weights, so `cleanup` does not
apply. `screen` includes a finished external run like any other.

Correction changes the text only where it edits, so a candidate's net change in errors is the sum over its edits of
+1 (a fix), -1 (a break) and 0. The blind LLM judge labels a uniform sample of those edits to rank the candidates and
pick one to test (`screen --judge-n`, `--max-calls` and the judge cache resume across quota windows). `session` builds
on `screen.json` and refuses while the judge sample is incomplete. The owner's labels of that one candidate, weighted
back by stratum, decide.

Correction ships default-on only if every session span is decided, at least 30 spans are decided (with fewer, the
interval is meaningless), over-correction is at most 15%, the upper 95%
bound of the change in errors per hour is below 0, no number changed, and no correction call returned invalid JSON
after its retry (the first-try validity is reported, not gated). Otherwise it stays default-off. See
`evals/correction_metrics.py` for the exact rule.

A candidate with a correction call that raised `LLMOutputError` (invalid JSON after the retry, a cut-off or empty
reply, or a `<think>` block from the local model) keeps its `failure.json` and stays ineligible, as production would
have failed on it too; `correct` refuses to run it again. To try it again, move `correction/runs/<candidate>` aside
and rerun `correct` from scratch.

## Limits

- **Punctuation parity:** production punctuates with the same `[llm]` model that corrects. Here the base is punctuated
  once by `claude-sonnet-5-5` for every candidate, a deliberate choice so all candidates correct identical text. A
  local winner's own punctuation is therefore not measured.
- The intervals cover edit sampling and labelling, not variation between videos or channels; recall (errors
  correction missed) is not measured.

# Loop-repair results

Each `loops-<date>.md` here is written by hand from the JSON that `evals.run_recordings_asr rescore` prints. It holds
error counts, time spans and word counts on the public meeting corpora, never transcript or reference text. The
recordings flagged with `decoder_anomaly` are moved out of the live layout into a dated `asr-loops-before-<date>`
folder, decoded again with `run --recordings`, and compared with `rescore --before`; the rules are in the file.

# Language-policy results

Each `language-<date>.md` here is written by hand from the JSON that `evals.run_recordings_asr score` and `compare`
print, over the public meeting and code-switching corpora. It holds error rates, paired intervals, translation-incident
counts and per-language chunk counts, never transcript or reference text:

```bash
uv run python -m evals.run_recordings_asr run --hyp w-runs-lid          # each hypothesis, every public corpus
uv run python -m evals.run_recordings_asr score --hyp w-runs-lid
uv run python -m evals.run_recordings_asr compare --a w-runs-lid --b w-prod
```

`language-2026-12-09.md` also has a section on the YouTube eval videos, by label only, from
`evals.run_asr asr` and `screen --no-judge` run in a scratch copy of `$ANYVERBATIM_EVAL_DIR`.

# Two-token results

`two-token-<date>.md` is the record of one pre-registered comparison, written by hand from the same `score` and
`compare` output as the language-policy results. It holds the decision rule, error rates, paired translation-incident
counts and the verdict, never transcript or reference text. The engine it tested, `w-runs-cs`, was rejected and is not
in the repository, so its commands there no longer run; `score` and `compare` still pair any two hypotheses.

# Caption-corroboration results

`corroboration-<date>.md` is the record of one pre-registered evaluation, written by hand from the report of an eval
command that replayed three caption rules over the stored correction runs. It holds the decision rule, case counts and
the owner's answers by kind, rates per hour and the verdict, never transcript, caption or reference text, names or video
ids. Two of the rules were rejected; they and the command stayed on their branch, so the commands listed there do not
run from this repository. The third, name flags, ships.

# Correction-guard results

`guards-<date>.md` is the record of one comparison of the correction guards over stored LLM replies, written by hand. It
holds the decision rule, edit counts by reader label, error rates and the verdict, never transcript text, names or ids.

# Diarization results

`speaker-changes-<date>.md` is written by hand from `evals.run_boundaries`, with and without `--punctuator`, over the
stored rows and diarizations of the public corpora; counts only, never transcript or reference text.

```sh
uv run --group eval python -m evals.run_boundaries --punctuator sonnet
```

Each `diarization-<date>.md` here is written by hand from what `evals.run_diarization run`, `compare` and the
per-recording `score.json` files give, over the public meeting corpora. It holds DER, WDER with and without smoothing,
speaker-count error, speed and memory, and the paired intervals, never transcript or reference text:

```bash
uv run python -m evals.run_diarization run --diarizer d-nemotron-8bit
uv run python -m evals.run_diarization compare --challenger d-nemotron-bf16
```

WDER needs the words of an ASR run: `evals.run_recordings_asr words --hyp w-runs-lid` writes them first.

# Edit-fidelity results

Each `edit-<date>.md` here is written by `uv run python -m evals.edit_fidelity decide --split test`. It measures
whether the opt-in LLM edit (`edited.md`) changes what a speaker said. It holds aggregates only: public hours per
corpus rounded to 0.1 h, per-language hours rounded down to 0.5 h (every rate and bound uses those), the stored
videos as a count, recall and error counts per kind and language, and the rule table with the decision. It never
holds transcript text, document labels, ids or titles. `edit-2026-12-14.md` is the exception: the test run was stopped, so it reports the dev
split's `decide --compare`, written by hand under the same rules.

## How a result is produced

```bash
export ANYVERBATIM_EVAL_DIR=~/.local/share/anyverbatim/eval
# edit/sources.json lists each document folder with its corpus (ami, alimeeting, ascend, stored, added) and language.
uv run python -m evals.edit_fidelity freeze --sol gpt-6.2-sol   # seeded split, inputs copied, Sol and versions pinned
uv run python -m evals.edit_fidelity claims --split test --family opus --step extract   # blind to the edit
uv run python -m evals.edit_fidelity claims --split test --family sol --step extract
uv run python -m evals.edit_fidelity edit --split test --effort medium   # the pipeline's own edit, then measured
uv run python -m evals.edit_fidelity plant --split test --effort medium --seed 20261207   # no LLM
uv run python -m evals.edit_fidelity judge --split test --effort medium --reader opus
uv run python -m evals.edit_fidelity judge --split test --effort medium --reader sol
uv run python -m evals.edit_fidelity claims --split test --effort medium --family opus --step check
uv run python -m evals.edit_fidelity claims --split test --effort medium --family sol --step check
uv run python -m evals.edit_fidelity adjudicate --split test --effort medium --family opus   # writes the item list
uv run python -m evals.edit_fidelity adjudicate --split test --effort medium --family sol
uv run python -m evals.edit_fidelity adjudicate --split test --effort medium --tiebreak
uv run python -m evals.edit_fidelity label --read --effort medium   # the owner's read comes first
uv run python -m evals.edit_fidelity label --effort medium          # only while an item can change the decision
uv run python -m evals.edit_fidelity decide --split test --effort medium
```

- `freeze` draws one dev session per public corpus by a seeded shuffle and puts every other session, the stored
  videos and any added documents in test. A second `freeze` may only add test documents; `--update-versions` records
  new prompt versions on purpose, and `edit` and `decide` on test refuse versions that differ from the frozen ones.
- Readers: two judges (Opus 5.5 and the pinned Sol, both at xhigh) and two claim passes (Opus at xhigh,
  `gpt-6.3-astra` at low) read every pair and every plant blind, 8 per call, in a seeded order. Findings whose quotes
  overlap on one side of a pair form one item. An item both families raised with one kind is settled; every other item
  goes to one adjudicator per family (Opus at xhigh, `gpt-6.3-astra` at low), and Opus at xhigh breaks their splits.
  The ChatGPT-side claim pass and adjudicator run on Astra because ChatGPT plan limits made Sol at max too slow. On
  a plant pair, only items that touch the plant are adjudicated: the others repeat the real edit's own differences,
  which the real pair's items already count. The owner labels tie-broken items only while they could change the
  decision.
- On dev, `adjudicate --direct` and `--settled N` check the adjudicators, and `decide --split dev --compare
  medium,xhigh` applies the editor-effort rule: a higher effort wins only with at least two fewer errors (splits
  counted as errors) and no more paragraphs kept as transcribed.
- Every command resumes from its cache. A usage or plan limit, or a lapsed sign-in, stops it with the provider's
  message, the calls made and the batches left, and exit status 1: rerun the same command after the reset or after
  `anyverbatim login`. Timeouts and other transient failures are retried three times; a reply that cannot be used
  halves its batch down to one paragraph, then stops.
- The rules (V1, V2, R1–R5) are in `evals/edit_fidelity_stats.py`. The edit can be proposed as the default only if
  every one passes; a failed instrument check with every rule passing makes the result inconclusive.

# Seam-echo counts

`evals/seam_echoes.py` counts Whisper seam echoes in stored `hypotheses.jsonl` rows, with no ASR, LLM or network. Whisper
can emit the last word of a decode window again at the start of the next, so a whole-file decode holds duplicates a
chunked decode of the same audio does not. Output is aggregate JSON: counts, hours and rates, never transcript text,
video ids, titles or paths. It reads the live layouts only (the YouTube eval files and each recordings corpus); archive
folders such as `asr-prompt-echo-<date>` are not scanned.

```bash
uv run python -m evals.seam_echoes rates                           # stop-signature duplicates per hour
uv run python -m evals.seam_echoes paired --whole w-prod --chunked w-vad   # the same audio, whole call vs chunked
uv run python -m evals.seam_echoes merges --before DIR             # duplicates DIR holds that the live rows hold once
uv run python -m evals.seam_echoes residual                        # tail-word echoes per hour
```

- A stop-signature duplicate is a Latin word ending in `. ? !` followed within 0.1 s by the same word (casefolded
  letters and digits). `paired` counts every adjacent equal Latin word, and reports duplicates both decodes hold, only
  the whole call holds, and only the chunked decode holds, with the excess per hour (whole-only minus chunked-only).
- `merges` compares worker folders aside in `DIR` (laid out as `DIR/<corpus>/runs/<hyp>/<item>/`, the YouTube eval files
  as `DIR/runs/<hyp>/<file>/`) with the rows decoded again. A merge is an adjacent repeat before whose word the live rows
  hold once at the same place. `share` is the part of the checked merges that the reference repeats adjacently within
  5 s: AMI's `reference.jsonl`, or the YouTube auto captions (`yt-auto`) for the YouTube eval files. A high share means
  the merge removed real repeats.
- A tail-word echo is a second word of at most 0.3 s with no gap after a word ending in `. ? !`, that shares a suffix
  of at least 3 letters with it or is a suffix of it (`something.` then `thing.`).
