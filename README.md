# AnyVerbatim

Turn YouTube videos and your own recordings (meetings, iPhone Voice Memos) into verified, timestamped transcripts for LLM context.

Language models need transcripts they can cite. `anyverbatim` aims to produce text where every line carries a timestamp, so a quote can be traced back to the exact moment in a video or a meeting. Speech recognition runs locally on Apple Silicon (MLX), with a focus on Mandarin and English.

- **YouTube** videos, playlists and channels. It works with your own logged-in browser session, so Premium and members-only videos you can already watch are covered.
- **Local recordings:** audio or video files, folders of them, and iPhone Voice Memos synced to your Mac.
- **Speakers:** interviews, podcasts and meetings get speaker labels, whether they come from YouTube or your own recordings.

**Status: pre-alpha.** `anyverbatim run` turns a source into a transcript with local Whisper and checks numbers against independent readings where there are any (a video's own captions, or an optional second engine). With an LLM (ChatGPT's newest Sol model by default, or one you choose), it also restores missing punctuation and corrects misheard words. An engine evaluation kept mlx-whisper large-v3 as the default ([result](evals/results/asr-2026-11-13.md)). Recordings support is new and is still being checked on real meetings and memos.

## Install

Requirements:

- macOS on Apple Silicon
- `ffmpeg`, with `ffprobe`
- For YouTube: a JavaScript runtime for yt-dlp, Deno or Node 22 or newer
- `curl_cffi` (installed with anyverbatim, MIT): yt-dlp asks for browser impersonation on caption downloads, and without it YouTube rate-limits them (HTTP 429) more often and yt-dlp warns that no impersonate target is available

Install the tool with [uv](https://docs.astral.sh/uv/). This puts `anyverbatim` on your `PATH`:

```
uv tool install "anyverbatim[whisper,asr] @ git+https://github.com/ADolkun/anyverbatim"
uv tool upgrade anyverbatim            # to update later
```

There is no PyPI release yet, so the install comes from the repository. That installs the newest `main`; to pin a release, add its tag, as in `…/anyverbatim@v0.1.1`. The part in brackets names two optional extras, which hold the speech engines. `run` checks for the extra it needs before it downloads anything, and its error names the extra that is missing.

| You want | Extras |
|---|---|
| YouTube and recordings with the default options: the default engines (mlx-whisper large-v3 as `w-prod` when the language is known, `c-lid`, Cohere Transcribe 2 with that Whisper, when it is not) plus speaker diarization, which labels who speaks when | `whisper` and `asr` |
| Diarization off (`--no-diarize` or `[diarize] mode = "off"`) together with a forced language (`--language`), `[asr] languages = []` or `--engine w-prod` | `whisper` |
| The chunked engines `w-vad`, `w-vad-lid`, `w-runs-lid` and `c-lid` (the default when the language is unknown) | `whisper` and `asr` |
| The other engines (`q-base`, `q-ctx`, `f-aed`, `m-4bit`) | `asr` |

To work on anyverbatim itself, use a checkout and run it through uv:

```
uv sync --extra whisper --extra asr
uv run anyverbatim --help
```

### Renamed from ytverbatim

This project was renamed from ytverbatim. If you installed it under the old name, run `uv tool uninstall ytverbatim` and install `anyverbatim` as above. Your transcripts, settings, browser login source and ChatGPT sign-in carry over: the first `anyverbatim` command moves each old directory to its new name (`…/ytverbatim` to `…/anyverbatim` under `~/.local/share`, `~/.config`, `~/.local/state` and `~/Library/Caches`) and says so on stderr. Finished transcripts are not computed again. If both an old and a new directory exist, it stops and asks you to merge or remove one. Rename any `YTVERBATIM_*` variables to `ANYVERBATIM_*`, and update scheduled jobs that call the old command. See [docs/library.md](docs/library.md#breaking-changes) for the library side.

## Quick start

The commands assume `anyverbatim` is on your `PATH`; from a checkout, write `uv run anyverbatim …`.

```
anyverbatim login                                     # once, for the default LLM
anyverbatim run 'https://www.youtube.com/watch?v=VIDEO_ID'    # quote it: zsh reads ? and & itself
anyverbatim run meeting.m4a                           # a recording; folders work too
anyverbatim run memos:new                             # new iPhone Voice Memos
anyverbatim speakers rec-0123456789abcdef S1=Alice S2=Bob
```

No ChatGPT plan? Skip `login` and add `--llm none` to each `run`, or pick another provider (see [LLM](#llm)).

| Command | What it does |
|---|---|
| `run TARGET... [--edited] [--stdout]` | Transcribe YouTube URLs or ids, files, folders, or `memos:` selectors. `--edited` also writes `edited.md`, the text edited for reading. `--stdout` prints each text without timestamps on stdout (`edited.md` with `--edited`) and everything else on stderr. |
| `memos` | List the iPhone Voice Memos synced to this Mac. |
| `speakers TARGET [ID=NAME]...` | List, name or merge the speakers of a video or recording. |
| `render CONTEXT.json [--transcript] [--stdout]` | Rewrite `context.md` from a `context.json` (`transcript.md` with `--transcript`), or print it with `--stdout`. |
| `fetch URL...` | Download a video's metadata, captions and audio without transcribing. |
| `auth` | Set up your browser login for YouTube (see [docs/auth.md](docs/auth.md)). |
| `login`, `logout` | Sign in to or out of ChatGPT, the default LLM. |
| `status` | Show the YouTube login, the ChatGPT sign-in, the LLM in use and Voice Memos access, with no LLM call. |
| `llm test` | One tiny live call to the configured LLM. |

`status` exits 1 when a line needs attention. No browser login is fine: YouTube is then limited to public videos. The Voice Memos line is information only and never changes the exit code.

A run takes one kind of target: YouTube, or local (files, folders and memos, which can be mixed). Exit codes: 0 ok, 1 some sources failed, 2 auth error, 3 batch stopped (a YouTube cooldown).

## For agents

A program or agent that wants a transcript as text:

- Quote the URL, because zsh reads `?` and `&` in it: `anyverbatim run 'https://www.youtube.com/watch?v=VIDEO_ID' --stdout`.
- `--stdout` prints only the transcript text on stdout, the `transcript.md` of each source as it finishes, with a blank line between two documents. The ✓ lines, notices, progress, the summary and the paths go to stderr. A failed source prints nothing on stdout, and the exit codes are the same.
- The ✓ line shows the path of `context.md`. `transcript.md` is in the same folder, and so is `context.json`. `--quiet` still works for local targets only.
- Run `anyverbatim status` first. With no terminal, `run` never opens a sign-in browser: it stops before any download and says to run `anyverbatim login`.
- An hour of audio takes minutes. If your tool calls time out, start `run` in the background and read `transcript.md` from that folder afterwards.
- To read a transcript that is already on disk, including during a YouTube cooldown, run `anyverbatim render <folder>/context.json --transcript --stdout`. It makes no request, starts no worker and calls no LLM.
- `anyverbatim run 'URL' --stdout --edited` prints the [edited text](#edited-text) instead: easier to read, but not verbatim, as its note line says. Quote from `transcript.md`.

## YouTube

```
anyverbatim run URL... [--out DIR] [--auth SPEC] [--engine ID] [--source asr|captions] [--correct/--no-correct]
                      [--chapters auto|none] [--diarize/--no-diarize] [--language CODE] [--glossary TERMS]
                      [--llm SPEC] [--captions/--no-captions] [--edited/--no-edited] [--force] [--ignore-cooldown]
                      [--stdout]
```

Each video (playlists and channels are expanded) gets a folder `<out>/<video id>/` under `~/.local/share/anyverbatim/videos/`. It holds:

- `context.json`, the versioned [contract](#contract-2x)
- `context.md`, the same transcript as markdown with a timestamped link per paragraph, flag footnotes and YouTube chapters as headings
- `transcript.md`, the same text for reading or handing to an LLM: the title, chapter headings and speaker labels, with no timestamps and no footnotes (only a mark for missing speech gives its times). It sits beside `context.md`, which stays the file to cite
- `edited.md`, with `--edited`: the text edited for reading, not verbatim (see [Edited text](#edited-text))
- `speakers.json`, once you [name speakers](#speakers)
- the downloaded audio, plus `video.mp4` when [video](docs/library.md#video) is on

A video transcribed with ASR is diarized, so an interview or a podcast gets speaker labels and a talk gets none (see [Speakers](#speakers)). `--source captions` trusts the video's manual caption track, which is never diarized, and falls back to ASR with a warning when there is none.

When YouTube answers with a bot check or a rate limit, the batch stops and a cooldown starts (1 hour, doubling on repeats up to 24 hours). Until it ends, `run` and `fetch` refuse to start. Only a `run` whose targets are all single videos it has already finished goes ahead, because it requests nothing. `--ignore-cooldown` starts anyway, at the risk of your account being flagged; use it only when you know the block has lifted.

## Recordings

```
anyverbatim run meeting.m4a standup.mp4 ~/Recordings/2026-11/
```

Files and folders (searched recursively) work like YouTube videos, with no download and no cooldown. YouTube-only options (`--auth`, `--source`, `--captions`, `--ignore-cooldown`) are refused for them, and `--quiet` is refused for YouTube.

**Recording other people needs their consent.** See [Privacy and consent](#privacy-and-responsible-use) before you do.

- **Id.** A recording's id is `rec-` plus 16 hex digits: the first 16 of the SHA-256 of the transcribed audio stream's encoded packets. Renaming the file, editing its tags or remuxing it keeps the id. The same audio twice in a run is transcribed once.
- **Folder.** `~/.local/share/anyverbatim/recordings/rec-0123456789abcdef/` holds `context.json`, `context.md`, `transcript.md`, `edited.md` with `--edited` and, once you name speakers, `speakers.json`. Your file is only read, never copied or changed.
- **`index.md`.** The recordings folder has an `index.md`: every recording by date, title, duration and speakers, newest first, each linking to its `context.md` and, in the last column, its `transcript.md` and `edited.md`. It is the one file to hand to another tool.
- **Reruns.** A recording whose `context.json` is current is skipped. A rerun with other options redoes only the stages they reach. `--force` redoes everything, including paid LLM calls.
- **Title and date** come from the file's tags, or its name, and never from its modification time.

Everything else, including the folder layout, the markdown format and the file types read from folders, is in [docs/recordings.md](docs/recordings.md).

## Voice Memos

```
anyverbatim memos [--all] [--json]
anyverbatim run memos:new|latest|all|ID [--quiet] ...
```

- `memos` lists your memos, newest 20 or `--all`: date, duration, title, status and a short id. Status is `transcribed`, `new`, `not downloaded` or `unsupported`.
- `memos:new` transcribes the memos that have no document yet, and hashes only the ones it has not seen before. `memos:latest` and `memos:all` do what they say. `memos:ID` takes the start of an id as `memos` lists it (8 characters). Every `run` option applies.
- The memo's title and recording date from Voice Memos become the document's `title` and `recorded_at`. If you rename a memo, or first transcribed its shared file as a plain file, the next `memos:` run that selects it updates the record from the stored stages, with no ASR or LLM call.

Setup:

- Turn on Voice Memos in iCloud settings on the iPhone and the Mac, and open Voice Memos on the Mac once, so memos sync.
- Give the app you run anyverbatim from Full Disk Access (System Settings → Privacy & Security → Full Disk Access), then restart it. anyverbatim reads a private copy of the Voice Memos database, so nothing is written into Apple's folder; the audio is read in place.
- A memo that is not downloaded to this Mac is skipped with a notice. Open it once in Voice Memos to download it.

To transcribe new memos on a schedule, see [Automation](docs/recordings.md#automation): `run memos:new --quiet`, which prints nothing when idle, skips memos another run holds, needs Full Disk Access for the program the job runs, and needs `anyverbatim login` to have run once.

## How a run works

The stages run in this order:

1. Metadata, captions and audio for YouTube, or the file's audio for a recording.
2. ASR (or, with `--source captions`, the manual caption track). A word Whisper decodes twice where one 30 s window hands over to the next is kept once.
3. Speaker diarization, for every source transcribed with ASR unless it is turned off (see [Speakers](#speakers)). A manual caption track is never diarized.
4. Normalize: Simplified Chinese by default, with ASCII marks next to Chinese characters written full-width (`[text] script = "keep"` leaves both alone). Both work on the characters, so Chinese inside an English stretch is converted too, whatever language the stretch was decoded in. Hesitation fillers (English um, uh, hmm, er; Chinese standalone 嗯 and 啊 at a boundary, doubled 然后 and 就是说) are removed by default and follow the stretch's language; `[text] fillers = "keep"` leaves the text exactly as said.
5. Punctuation, only where the transcript has too few sentence marks or its casing contradicts them.
6. Correction, whenever the text stages have an LLM (`--no-correct` or `[text] correct = false` turns it off). A name the LLM changed in Latin script is flagged `entity_corrected`, as tickers and acronyms are. For a YouTube video the LLM also gets the title and description, for the spelling of names. [Checks](#what-correction-may-change) refuse an edit that could change what was said.
7. Numeric verification against captions in the transcript's language. Without such captions or a second opinion the numbers rest on the transcript alone, and a warning says so (recordings have no captions).
8. For Mandarin, Chinese numerals written as digits (see [Numerals](#numerals)).
9. Sentences, paragraphs, chapters and the documents.
10. With `--edited` only, the [edit](#edited-text): `edited.md`, from the finished document.

Every stage is stored under `.stages/` in the source's folder (the numerals stage only when it runs), keyed by what it read. A rerun with other options recomputes only the stages those options reach, an interrupted run resumes, and a source whose `context.json` is current is skipped. `--force` discards the stored stages and recomputes every one, including the paid LLM calls. The 16 kHz WAV is deleted once the transcript and the speaker turns are stored; the compressed audio of a video stays, and a rerun that needs the WAV again converts it locally, with no request to YouTube. That is how a video transcribed before YouTube was diarized by default gets its speakers on its next run; [docs/library.md](docs/library.md#breaking-changes) says what that rerun costs.

**Engines and memory.** The default engine for a known language, `w-prod`, is mlx-whisper large-v3. For an unknown one, `c-lid` decodes Mandarin and English with [Cohere Transcribe 2](https://huggingface.co/mlx-community/cohere-transcribe-2.0-8bit) (8-bit, 2.6 GB, downloaded once, Apache-2.0) and keeps Whisper large-v3 beside it for the language of each stretch and for what Cohere cannot do. It needs a memory cap of 10 GiB, so by default a Mac with 20 GiB or more. Without that, or without 4 GiB of free disk for the first download, or if the download fails, the run uses `w-runs-lid`, Whisper alone, and says so: where Mandarin and English are mixed, some speech may then be written as a translation. A 16 GiB Mac can run `c-lid` with `memory_cap_gib = 10`. ASR and diarization run in separate worker processes under a memory watch, so a runaway model cannot take down the Mac. The worker is killed if its physical footprint passes `memory_cap_gib` (default: half of physical memory) or if the system's available memory falls below 10%. The batch then stops with a fix for whichever one fired, and the next run resumes from the chunks already finished. On an 8 GiB Mac the default cap of 4 GiB may be too tight for Whisper large-v3; raise it (at most 90% of physical memory) in `~/.config/anyverbatim/config.toml`:

```toml
[asr]
memory_cap_gib = 8
```

## Edited text

`--edited` (or `[text] edited = true`) also writes `edited.md` beside `transcript.md`: the same title, chapters, paragraphs and speaker labels, with each paragraph edited for reading by the run's LLM. Hesitations, filler phrases, stutters and false starts go, and punctuation and light grammar slips are fixed. Every number, name, negation, hedge and qualifier stays, and nothing is added. Each edited paragraph is checked against what was said. One that fails the check is asked again once, then kept as transcribed. A line under the facts line names the LLM, says the text is not verbatim, and counts the passages kept as transcribed (a paragraph, or its part under one chapter):

```markdown
Edited for reading by chatgpt:gpt-6.2-sol@medium: hesitations, false starts and repetitions removed, grammar lightly fixed. Not verbatim: quote transcript.md or context.md. 2 of 166 passages are as transcribed: their edit failed a fidelity check.
```

- **Off by default, because it is not faithful enough to quote.** In the [edit evaluation](evals/results/edit-2026-12-14.md) it changed or added meaning 0.7 to 1.4 times per audio hour, depending on the effort, so quote `transcript.md` or `context.md`, never `edited.md`.
- **Effort.** The edit runs at the LLM's `effort`. At xhigh it made about half medium's errors (9 against 17 on 1.46 h) for about 20 minutes of LLM time per audio hour against 5. Max made a few fewer (6) but took about 64 minutes per audio hour, and slows punctuation and correction about tenfold too, so it is not worth it.
- **The verbatim files never change.** `context.json`, `context.md` and `transcript.md` are the same with or without `--edited`, and turning it on never makes a finished document stale. A current source gets `edited.md` with no ASR and no YouTube request, even during a cooldown.
- **It needs an LLM.** `--edited` with `--llm none` is refused before any work.
- **Stored.** The edit is stored under `.stages/`, so a rerun asks nothing. When a later run changes the transcript's text, `edited.md` is removed with a notice until a run with `--edited` edits it again. Naming speakers rewrites it under the new names. `--force` removes it.
- **A failed edit fails the source** (exit 1), but the verbatim files are already written and stay current. Run again with `--edited` to finish it; finished batches are kept.
- **Cost.** About one LLM call per 3,000 characters of text, plus a retry for paragraphs that failed the check: about 15 calls per hour of audio in the evaluation (22 calls for 1.46 h of English and Mandarin meetings at medium). The run prints what it cost on its own line; it is not in `llm_usage`.

## Speakers

Every source transcribed with ASR is diarized by default, YouTube videos and recordings alike: a local model (Nemotron-3-Diarization, 8-bit, about 107 MB, downloaded once; needs the `asr` extra) finds who speaks when, up to 8 speakers. Paragraphs break at every change of speaker, and `context.md` and `transcript.md` label each one `**Speaker 1:**`, `**Speaker 2:**`, … with each speaker's share of the talk time in the header. A source with one speaker shows no labels, and its text goes to the LLM exactly as it would undiarized. A manual caption track (`--source captions`) is never diarized.

`[diarize] mode` is `"auto"` (the default, which follows the project's default policy, today every source transcribed with ASR), `"on"` (the same, pinned) or `"off"`, and `--diarize/--no-diarize` overrides it for one run.

```
anyverbatim speakers rec-0123456789abcdef                    # list: id, name, talk time, first line
anyverbatim speakers rec-0123456789abcdef S1=Alice S2=Bob    # name
anyverbatim speakers rec-0123456789abcdef S2=                # clear a name
anyverbatim speakers rec-0123456789abcdef S1=Alice S3=Alice  # merge: one name, one person
anyverbatim speakers VIDEO_ID S1=Host S2=Guest               # a video works the same way
```

Nothing is transcribed again and names are never sent to an LLM. Re-diarizing drops saved names with a warning. Details: [docs/recordings.md](docs/recordings.md#speakers).

## Languages

`--language CODE` forces one spoken language for any source (`zh`, `en`, …). `[asr] languages` limits the languages a language-detecting engine may choose from, for a source whose language is unknown; it defaults to `["zh", "en"]`.

One rule picks the engine: a source whose language is known, because you forced it or the YouTube video declares one, is decoded whole by `w-prod` in that language; a source whose language is unknown, which is every recording and a video that declares none, gets `c-lid`, which detects each stretch's language among `[asr] languages` and decodes it with that language (`w-runs-lid` when `c-lid` cannot run on the Mac, or when `languages` holds any language besides `zh` and `en`). Each stretch is then normalized, punctuated and given digit numerals by its own language's rules. A video declares no language when yt-dlp reports none for it. **A recording, or a video that declares no language, in another language needs `--language CODE` or `[asr] languages`** (for Spanish and English, `languages = ["es", "en"]`); otherwise it is decoded as Mandarin or English, and may come out translated instead of transcribed. `languages = []` allows any language and brings back `w-prod` for such a source, which decodes the whole file and detects one language for it, from the start of the file. `--engine ID` picks the engine for every source; the ids and the evidence are in [docs/recordings.md](docs/recordings.md#languages).

## Glossary

To steer correction toward names and jargon it would otherwise mishear, set `[text] glossary = ["Acme", "Kubernetes"]` (at most 20 terms) or pass `--glossary "Acme, Kubernetes"` for one run. For a YouTube video the configured terms come first and the video's tags follow, up to 20 in all. The terms are sent to the LLM. Details: [docs/recordings.md](docs/recordings.md#glossary).

## What correction may change

Each proposed fix is checked against what was recognized. An edit that breaks a check is dropped, with the other edits of its clause; those in the segment's other clauses still apply. A refused ticker or name also drops the proposal's dissimilar name changes in every clause, and a proposal that rewrites the segment is dropped whole.

- Numbers, amounts and buy/sell or up/down words stay.
- Words are not added at a segment's edge when the segment next to it, once corrected, still has them there and no sentence ends between the two. Such an edit is dropped alone. Words the neighbour gave up were moved across the break, and stay.
- A negation stays, and no word is added or dropped right before one. The one exception is 非 and the characters that sound like it (费, 飞 and the like), which may be swapped for one another: 非 misheard for 费城.
- A ticker or acronym may change case, or take one inserted, deleted or transposed letter.
- It may also become a ticker from the video's title, tags, pinned note or your glossary with the same first letter and one letter substituted, added or both. It may become a word from those or from the description, if it has at least three letters, the word more than three, and they share the first letter and about half the rest. Neither happens to a well-known ticker or term (TSM, CEO, CPI and the like), to one any of those texts holds, or to one the recording says five times or more.
- A name of four letters or more that those texts hold is not replaced by a dissimilar one. Neither is one the recording says five times or more, unless the new name is in those texts or said as often.

These checks do not prove the meaning is kept. In a video whose title names a ticker, for one, a correctly heard lesser-known one a letter or two off could be turned into it. A changed name, ticker or acronym is flagged `entity_corrected`; a change of case only is not.

## Numerals

Mandarin transcripts write amounts as digits, following GB/T 15835-2011 (出版物上数字用法). For recordings this applies to the Mandarin stretches. `[text] numerals = "keep"` leaves the numerals as recognized.

| Kind | Example |
|---|---|
| Percentages | `百分之八十` → `80%` |
| Currency | `六百五十六美元` → `656美元` |
| Values in 万 or 亿, in the speaker's unit | `三万五` → `3.5万`, `一亿五千三` → `1.53亿` |
| 千 and 百, which never stay beside digits | `4千` → `4000` |
| Years | `二零二六年` → `2026年` |
| Counts of two and up | `三个` → `3个`, `两年` → `2年` |
| Dates | `一月一日` → `1月1日` |
| Clock times | `下午四点四十分` → `下午4点40分`, `三点半` → `3点半`, `两点零五分` → `2点05分` |
| Index points | `涨了三点` → `涨了3点`, `指数两千八百点` → `指数2800点` |
| Bare numbers | `三点五` → `3.5` |
| Ranges, whole | `三到五个` → `3到5个`, `下午两点到四点` → `下午2点到4点`, `两到三亿` → `2到3亿`, `两到三百万` → `200到300万` |

X点 up to 10 is written in digits only as a clock time (minutes, 半 or a time of day such as 下午 before it) or after a move such as 涨, 下跌 or 收涨, so `两点最重要` and `有三点需要注意` stay.

These stay Chinese:

- approximations (`三四个`, `几十`, `二十几岁`)
- idioms and set words (`一样`, `万一`, `三大`, `十二生肖`)
- ordinals (`第二十五期`, `二季度`)
- 一 before a count word (`一个`, `一次`)
- lunar dates (`腊月二十三`, `八月十五`)
- fractions (`三分之一`)
- spoken two-digit years (`九七年`)
- figures a following numeral continues (`三块五`, `一米八`)
- ranges that share a percent between their ends (`百分之三到五`), carry a magnitude on the left (`三万到五`) or cannot be rewritten whole
- 一到 meaning "as soon as" (`一到三月份就涨`)

Only figures the [quantity tokenizer](docs/library.md#quantities) reads are rewritten, and a rewrite never changes a figure's value. The stage runs after numeric verification, so punctuation, correction and verification read the text as recognized, and a change to these rules never repeats an LLM call. Word timings, flags and edits follow the rewritten text; a figure its timed words only partly match stays as said.

## LLM

Punctuation, correction and numeric verdicts use an LLM. The default is the newest Sol model your ChatGPT plan lists, at medium reasoning effort. It needs a ChatGPT plan and one sign-in:

```
anyverbatim login           # opens OpenAI's sign-in page and waits for it; --no-browser only prints the URL
anyverbatim login --switch  # signs in with another account, registered anew; the current one stays until it is verified
anyverbatim status          # the YouTube login, the ChatGPT sign-in, the LLM in use; no LLM call
anyverbatim llm test        # one tiny live call to the configured LLM (--provider/--model/--effort override it)
anyverbatim logout          # revokes the sign-in and removes its tokens from this machine
```

**Which model.** The model name is `gpt-sol` by default, an alias for the newest model of the Sol family.

- At the start of each run anyverbatim reads your plan's model catalog (one request, no quota) and uses the highest listed version, such as gpt-6.2-sol, for every LLM call of that run. Hidden models, models the API does not offer, and other families (`gpt-6.2-sol-mini` is not in `sol`) are never picked.
- A name without a version, `gpt-<family>`, does the same for that family: `--llm chatgpt:gpt-astra`, or `model = "gpt-astra"` under `[llm]`.
- A name with a version (`--llm chatgpt:gpt-6.1-sol`) pins that model and skips the catalog.
- If the catalog cannot be read or lists no model of the family, the run stops before any download and says how to pin a version. It never falls back to a fixed one.
- The resolved model is part of each stored result's identity. When a newer model ships, a rerun redoes the LLM stages, and `context.json` records which model corrected the text.
- `anyverbatim status` shows the model in use.

**Overloads are retried.** When the LLM's server reports that it is overloaded or failing (`server_is_overloaded`, or HTTP 500, 502, 503 or 504), a call is repeated up to four more times, waiting about 15, 30, 60 and 120 seconds with some jitter, and each retry prints one line. If the fifth attempt fails too, the run fails with the original error and says how many attempts were made; stored batches mean a rerun starts where it stopped. Nothing else is retried: a plan or rate limit (429), a lapsed sign-in, a timeout, a network error and an unusable reply all fail on the first error.

In the [correction evaluation](evals/results/correction-2026-11-13.md) gpt-6.1-sol led the screen, removing about 57.6 net errors per hour against 42.7 for Claude Sonnet, at a fix precision of 0.929. Medium effort matched high (57.6 against 57.8 net errors removed per hour, with overlapping intervals) in about 0.6 times the time, so medium is the default.

**The sign-in.**

- It belongs to anyverbatim alone. Its tokens stay in an owner-only file under `~/.local/state/anyverbatim/llm/chatgpt/` and are never printed.
- It is kept alive automatically: short-lived access tokens are renewed at the first moment OpenAI allows, both before a run starts and before each call, so one sign-in lasts as long as OpenAI keeps renewing it.
- It stays until you sign out: anyverbatim never signs you out on its own.
- One account at a time. OpenAI registers anyverbatim for the workspace you sign in to, and its tokens are only ever used with that registration. Signing in again to the same account, after `logout` too, reuses it. A workspace refuses another account's registration, so `login --switch` registers the account you pick anew.
- If OpenAI's page shows an error instead of returning to anyverbatim, the reason is only in the browser: a workspace that blocks third-party apps, or a ChatGPT Business workspace policy, is decided by its admin. `login` waits five minutes, then says so and keeps the stored sign-in.
- If OpenAI refuses a renewal, the stored sign-in is kept and its access token is used until 30 seconds before it expires, but it is not renewed again. `anyverbatim status` says a new sign-in is needed, and `anyverbatim login` signs in again with your account preselected.
- When the sign-in is missing, refused or lapsed, an interactive `run` (a terminal on both stdin and stderr) opens the browser to sign in again and then continues. A ChatGPT request refused as unauthorized mid-run does the same, once.
- A non-interactive run (no terminal, cron, the library) never opens a browser: it stops before any download and tells you to run `anyverbatim login`.

**Choosing another LLM.** `--llm PROVIDER:MODEL` picks the text stages' LLM for one run:

- `--llm claude-cli:claude-sonnet-5-5` runs through the `claude` CLI on your claude.ai subscription.
- `--llm openai-compat:MODEL`, with `[llm] base_url` set, uses any OpenAI-compatible endpoint, such as a local `mlx_lm.server`.
- `--llm none` runs without an LLM and keeps everything on your machine.

A provider other than the configured one starts from its own defaults, so a configured `base_url` or `effort` does not get in the way. The LLM's effort and endpoint host are part of its identity, so changing them redoes the LLM stages. To change the default for every run, set it in `~/.config/anyverbatim/config.toml`; `effort` takes low, medium, high, xhigh or max for chatgpt and claude-cli:

```toml
[llm]
provider = "claude-cli"
model = "claude-sonnet-5-5"
```

**Without an LLM,** punctuation is left as transcribed, correction is skipped and disputed numbers stay flagged with every reading. Punctuation and numbers are recorded in `quality.warnings` and printed as a notice. With an LLM, correction runs unless switched off; `--correct` (or `[text] correct = true`) without an LLM is an error.

`llm_usage` is what the document cost in LLM tokens, per stage. Batches reused from earlier runs count too, so a rerun that reuses everything reports the same totals: it is not what one run spent.

## Privacy and responsible use

**Recording other people.** Get everyone's consent before you record a conversation. In many places recording without it is illegal, and some require every participant's consent. anyverbatim does not check.

- **Stays on your Mac:** audio, your files, your Voice Memos library, speech recognition and diarization. Your YouTube cookies never leave your machine.
- **Sent to the LLM provider** (ChatGPT, so OpenAI, by default): transcript text, speaker ids (`S1`, `S2`, …) when two or more people speak, and glossary terms. For a YouTube video also its title, description (the first 1500 characters) and tags, and the uploader's pinned note only when `[ytdlp] creator_note = true` (off by default). With `--edited`, the transcript text is sent a second time, for the edit.
- **Never sent:** a recording's title, file name, recording date and speaker names.
- **Opt out** with `--llm none` (or `[llm] provider = "none"`): no transcript text is sent anywhere.

Whether your ChatGPT plan's data controls apply to this sign-in is unverified; see [docs/recordings.md](docs/recordings.md#privacy-and-consent) for that and the rest.

**YouTube.** Use `anyverbatim` only on content you can already access with your own account. It does not circumvent DRM. You are responsible for complying with YouTube's Terms of Service and with copyright law.

## Library

```python
import anyverbatim

ids = anyverbatim.expand("https://www.youtube.com/playlist?list=...", limit=20)
result = anyverbatim.process(ids[0], llm=client)  # or process("meeting.m4a", llm=client)
document = result.document
```

The stable surface is every name in `anyverbatim.__all__`, plus the modules `anyverbatim.errors`, `anyverbatim.contract` and `anyverbatim.config`; everything else is internal. [docs/library.md](docs/library.md) lists it, with the versioning policy and the breaking changes of each release.

`process` takes a YouTube video or a local audio or video file and returns a `Result`: the `document`, the exact `context.json` bytes (`json_bytes`), its `directory`, the `markdown_path` and `transcript_path`, the `video_path` when the video track was requested, and what was `reused`. It takes any object that satisfies `anyverbatim.LLMClient` as `llm=`. Without one it uses the configured LLM, ChatGPT by default, and raises `ConfigError` until `anyverbatim login` has run once; `process(url, Options(llm=LLMOptions(provider="none")))` runs without an LLM. The library never opens a browser unless you pass `interactive=True`.

`w-prod`, the default engine for a source whose language is known, needs `anyverbatim[whisper]`, and the other engines (`c-lid`, the default when the language is unknown, among them) and the diarizer need `anyverbatim[asr]` as well, so the default options need `anyverbatim[whisper,asr]`. With `DiarizeOptions(mode="off")`, `anyverbatim[whisper]` is enough when a language is forced, `AsrOptions(languages=())` is set, or the engine is `w-prod`. `anyverbatim.check_dependencies(options, source="youtube")` (or `"recording"`) raises `DependencyError` naming the missing extra, and `process` runs the same check before any request.

Also in the library, all described in [docs/library.md](docs/library.md): `expand` for playlist and channel ids, the opt-in `video.mp4` track, `quantity_tokens`, and the errors, each with a `fix` and a `stage`.

## Contract 2.x

`context.json` carries `schema_version` `"2.0"`, `"2.1"` when it lists speech that got no words, `"2.2"` when it says speech may be in another language, or `"2.3"` when it holds an unsure reading of lost speech; the bundled schema, `anyverbatim/contract/context.v2.schema.json`, describes them all.

- **`source`** says where the transcript came from, as a union on `source.kind`:
  - `"youtube"` holds the video's `id`, `url`, `title`, `channel`, `channel_id`, `upload_date`, `duration_s`, `description`, `language`, `tags`, `creator_note` and `access` (how it was fetched: auth source, cookies, login, Premium, membership, availability, yt-dlp version, warnings).
  - `"recording"` holds a local recording's `id` (`rec-` plus the first 16 hex digits of `audio_sha256`, the hash of its audio stream's encoded packets), `title`, `file_name` (a basename, never a path), `origin` (`file` or `voice_memos`), `recorded_at` (or `None` when unknown), `duration_s` and `language`.
- **`speakers`** lists each diarized speaker (`id` `S1`, `S2`, …; `name`; `speech_s`) and is empty when the transcript was not diarized. Ids are numbered by first appearance when the speech is attributed and are never renumbered, so a later text change can leave a gap or let a higher id speak first. The list is in id order, each id once. Each segment and paragraph then names its `speaker`, and a paragraph never spans two.
- **`transcript.languages`** lists every language the transcript was decoded in, the document's own first and the others by the speech they cover. `transcript.diarization` describes the diarizer run, or is `None`.
- **`transcript.untranscribed`** (added in 2.1) lists the stretches of speech that got no words, as `{start, end}` in seconds, so that the text is not taken for all that was said. Only `c-lid` fills it, and both markdown files mark each stretch where it falls.
- **`maybe_other_language`** (added in 2.2), on a segment and on an untranscribed stretch, is `true` where the speech sounds like a language that was not configured, and is left out elsewhere. Such a segment's words may be made up or a translation, so do not quote them as said. Only `c-lid` sets it ([how](docs/recordings.md#mandarin-and-english)).
- **`unclear`** (added in 2.3), on an untranscribed stretch, is what `c-lid` could read of it on its own. It can be made up or a translation, so it is in no segment; do not quote it as said.
- **Flags.** `overlapping_speech` marks speech under another speaker; like `timing_interpolated` it stays out of the markdown. `entity_corrected` marks a ticker or acronym the LLM changed, and a Latin-script name it changed: in a Chinese segment any Latin-script word, elsewhere a word with a capital after its first letter or a capitalized word inside a sentence (a name that opens a sentence is not flagged). A change only of case, spaces or punctuation inside the name is not flagged. Its note reads `before → after`, where `before` is the text that stood in its place, Chinese characters included, and is empty for a name inserted into unchanged text. Names written in Chinese are not flagged.
- **`creator_note`** (added in 1.1) is `{text, author, like_count, published}`, the uploader's own pinned comment (often an erratum), or `None`. It is only filled when `[ytdlp] creator_note = true`, which adds a bounded page of comments to the video's one metadata request. Turning it on for a video fetched without it extracts its metadata once more and rebuilds the document from the stored stages. With the option off, the default, no extra request is made.

**Versions.** Minor versions only add optional fields. `load_document` reads any `2.x` document, dropping the fields a newer minor version adds, and upgrades a 1.0 or 1.1 document in memory (`video` and `access` become a YouTube `source`, with no speakers and its one language as `transcript.languages`). Any other version is refused with `ContractError`, whose `fix` says to upgrade anyverbatim when the document is newer. Readers refuse enum values they do not know, so a new flag kind, `origin` or `source.kind` comes with a new major version, never a minor one.

**Upgrading from contract 1.1.** Every YouTube `context.json` becomes 2.0, and each video's `context.md` is written again. Its text changes only where two segments of a Mandarin transcript meet in Latin script on both sides, which is rare: an English sentence that follows another no longer runs into it ("end.Next" becomes "end. Next"), while a boundary at any Chinese character or punctuation still takes no space. The next `run` or `process` of each video rebuilds only the document from its stored stages: no download, no Whisper run and no LLM call. A reader of `document.video` reads `document.source` (after checking `source.kind == "youtube"`), and `document.access` is now `document.source.access`.

**Upgrading to character-level script conversion.** With `[text] script = "zh-Hans"`, Chinese inside English stretches is now converted to Simplified and its marks written full-width, as it already was in Chinese stretches. The next `run` or `process` of each document normalizes it again once, then rebuilds the context from the stored stages. Only two things change: Chinese characters in a non-Chinese stretch with the marks next to them, and an ASCII mark that follows a full-width one with no Chinese character beside it (`Well…, ok`), which no longer turns full-width. Every other stretch keeps its text byte for byte. Stages after normalization are redone only where their input text changed, so a document with no such text makes no new LLM call.

**Upgrading to name flags.** The contract stays 2.0: no field, flag kind or edit stage is new. The next `run` or `process` of each document applies the correction guards again to the stored LLM replies, so correction makes no new call, then redoes numeric verification and the document, and the numerals stage where its input changed. Numeric verification asks the LLM again only for a disputed batch whose prompt changed, which the caption cue fix does when a mostly-Chinese caption track's cues meet in Latin script or digits (they are now read as separate words, not one). Punctuation and every earlier stage are kept. More segments carry an `entity_corrected` flag, most of all in Mandarin transcripts with Latin-script names; the flags change no text.

## What ships, and what is next

Shipped:

- YouTube and local recordings, each with local ASR, timestamps on every segment (word-level where the engine provides them) and number checks
- Speaker diarization for videos and recordings, with naming and merging
- Voice Memos, with scheduled runs
- A versioned JSON contract plus a markdown rendering
- LLM punctuation and correction, with a glossary, and per-stretch language handling for mixed-language recordings
- Login and status commands that explain problems with a fix (`login`, `status`, `auth doctor`)
- An opt-in edited text for reading (`--edited`), checked paragraph by paragraph and [measured](evals/results/edit-2026-12-14.md)

Not yet:

- Separate tracks for each participant of a call, and importing the transcripts meeting apps produce (with their speaker names)
- Chapters for recordings
- The edited text as a default: in the [edit evaluation](evals/results/edit-2026-12-14.md) it still changed or added meaning 0.7 to 1.4 times per audio hour, and a default needs at most 0.5
- A speaker count hint for the diarizer
- Voice Memos listing, speaker naming and folder expansion in the library; they stay CLI features
- Mandarin and English written as a translation: often where `c-lid` cannot run, and still sometimes with it; decoding each Whisper run with both language tokens [did not clear its pre-registered rule](evals/results/two-token-2026-11-16.md)
- Speech where one passage holds both languages can be left out by `c-lid`: the transcript marks where, and at most shows an unsure reading of it ([#114](https://github.com/ADolkun/anyverbatim/issues/114))
- Speech in a third language is not transcribed by `c-lid`: it labels what it can tell apart as unsure ([evaluation](evals/results/language-labels-2026-12-29.md))
- Checking correction against a video's manual captions: the uploaders' captions in the evaluation repeated the recognizer's errors, so vetoing fixes they contradict and taking their spelling of names [did not clear their pre-registered rules](evals/results/corroboration-2026-11-17.md)

## License

[MIT](LICENSE)
