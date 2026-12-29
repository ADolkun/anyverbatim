# Using anyverbatim as a library

`anyverbatim` is also a Python library. This page lists what is stable, how it is versioned, and what each release breaks. `tests/test_public_api.py` pins the names, the signatures and the dataclass fields below, and the error attributes an application reads, so a change to them is always deliberate.

## The stable surface

Everything in `anyverbatim.__all__`, plus the modules `anyverbatim.errors`, `anyverbatim.contract` and `anyverbatim.config`. Every other module, function and attribute is internal and may change in any release, a patch included.

| Name | What it is |
|---|---|
| `process(target, options=None, *, llm=None, out=None, auth=None, captions=None, force=False, cookies_first=None, interactive=False, progress=None) -> Result` | Transcribe one YouTube video or one local audio or video file. |
| `Result` | A frozen dataclass: what `process` made. |
| `expand(target, *, limit=0, auth=None, options=None) -> list[str]` | The video ids behind a video, playlist or channel URL. |
| `video_file(video_id, out=None) -> Path \| None` | The validated `video.mp4` of a video, or `None`. It never downloads. |
| `parse_youtube(text) -> YouTubeRef \| None`, `YouTubeRef`, `RefKind`, `video_url(video_id)` | Classify a YouTube URL or id as a video, playlist or channel. |
| `check_dependencies(options=None, *, source="youtube") -> None` | Raise `DependencyError` naming the missing extra, before any work. |
| `load_document`, `ContextDocument` | Read and model `context.json` (contract 2.x); the sub-models are in `anyverbatim.contract`. |
| `render_transcript(doc) -> str` | The document as timestamp-free markdown, the text of `transcript.md`: title, facts line, chapter headings and speaker labels, with no `[mm:ss]` links, flag footnotes or provenance line. |
| `Options`, `AuthOptions`, `YtdlpOptions`, `AsrOptions`, `TextOptions`, `DiarizeOptions`, `LLMOptions` | The options; also in `anyverbatim.config`. |
| `LLMClient`, `LLMRequest`, `LLMResponse`, `Usage` | The protocol an injected LLM implements. |
| `ProgressEvent` | What the `progress` callback receives: `id`, `stage`, `detail` and `retry`. |
| `STAGES`, `ProgressStage`, `LLM_STAGES` | The stage names in run order, their type, and the frozenset of stages that may call your `LLMClient`. |
| `quantity_tokens`, `QToken`, `QKind` | The quantity tokenizer that numeric verification uses. |
| `SUPPORTED_BROWSERS`, `__version__` | The browsers `--auth` accepts, and the installed version. |
| `anyverbatim.errors` | Every error class, plus `AuthState` and `Signal`. |

`import anyverbatim` loads nothing heavy: each name is imported on first use.

### `process`

`target` is a YouTube video URL or id, or a path to a local audio or video file (a `PathLike` is always a file). It takes one source: a playlist or channel URL, or a folder, raises `ValueError`, so a caller loops over files itself, and `expand` lists a playlist or channel. `options` defaults to the configured options (`config.toml`). `out` is the output root; by default `~/.local/share/anyverbatim/videos` for a video and `.../recordings` for a recording (both under `$ANYVERBATIM_HOME` when it is set).

A recording gets the id `rec-` plus 16 hex digits of the hash of its audio, and a folder of that name holding `context.json`, `context.md`, `transcript.md` and the stored stages. Its title and recording date come from the file's own tags, and nothing in the library sets them. As `anyverbatim run` does, `process` also rewrites the recordings root's `index.md` and `batch_report.json`. See [docs/recordings.md](recordings.md#the-recording-id).

`auth`, `captions` and `cookies_first` apply to YouTube only, and `None` means the default (`captions=True`, `cookies_first=False`, the configured auth source). Giving any of them for a file raises `ValueError`.

`llm` is any `LLMClient`. Without one, the configured `[llm]` provider applies, ChatGPT by default, and `process` raises `ConfigError` before any work until `anyverbatim login` has run once. The default model, `gpt-sol`, is resolved at that point to the newest Sol model the ChatGPT plan lists (one catalog request); `LLMOptions(model="gpt-astra")` picks the newest of another family, and a versioned model such as `"gpt-6.1-sol"` pins it with no catalog request. If the catalog cannot be read or lists no model of the family, `ConfigError` is raised with a `fix` that says how to pin a version. `interactive=True` lets the ChatGPT provider open a browser to sign in again, for an application with a person at the screen; the library never does so otherwise.

To run without an LLM, pass `Options(llm=LLMOptions(provider="none"))` (both from `anyverbatim.config`). The LLM stages are then skipped and `Result.notices` says which. `anyverbatim.process(url, options, llm=client)` takes any object that satisfies `LLMClient`.

`progress` is called with a `ProgressEvent` as each stage starts. It is also called with `retry=True` when an LLM call of that stage failed transiently and will be repeated; `detail` then reads like `LLM unavailable (server_is_overloaded); retry 1/4 in 17s`. Such an event is not a stage starting, so a consumer that counts stages skips it. `id` is the video or recording id, and `stage` is one of the names below. `anyverbatim.STAGES` lists the stage names in run order (typed as `anyverbatim.ProgressStage`), and `anyverbatim.LLM_STAGES` is the frozenset of those that may call your `LLMClient` (`punctuate`, `correct`, `numeric`, `edit`); both are API.

| Stage | When |
|---|---|
| `fetch` | The video's metadata, captions, audio or video are being downloaded (a recording's audio is being converted). |
| `skip` | A current `context.json` already exists. |
| `captions` | A source with manual captions reads them instead of running `asr`. |
| `asr`, `diarize`, `second_opinion` | Speech recognition; speaker diarization, which runs after the decode unless diarization is off (see `DiarizeOptions`); and the second engine's reading of numbers. |
| `normalize`, `punctuate`, `correct`, `numeric`, `numerals` | The text stages. |
| `write` | The document is being built and written. |
| `edit` | Only with `TextOptions(edited=True)`: the finished document's paragraphs are being edited for reading into `edited.md`. Emitted just before the first LLM request, so not when a stored edit or its stored replies answer. |

### `Result`

| Field | Meaning |
|---|---|
| `id` | The video id, or the recording id (`rec-` plus 16 hex digits). |
| `kind` | `"youtube"` or `"recording"`. Matches `document.source.kind`. |
| `document` | The `ContextDocument`. |
| `json_bytes` | The exact bytes of `context.json`, read while the source's lock was held. Store these, not a re-dump of `document`: a document of an older contract minor re-dumps differently. |
| `directory` | The source's folder, holding `context.json`, `context.md`, `transcript.md` and the downloaded media. |
| `markdown_path` | `directory / "context.md"`. |
| `transcript_path` | `directory / "transcript.md"`: the text of `render_transcript(document)`, without timestamps, except in the marks for missing speech. A property, not a field, so a `Result` built without it keeps working. |
| `video_path` | The validated `video.mp4` when the video track was requested (`ytdlp.video`), else `None`. It is probed under the same lock as `json_bytes`; a video that is missing or cannot be probed fails the call with `stage == "video"`. |
| `reused` | What an earlier run already had: `context` when the whole document was current, otherwise any of `info`, `captions`, `audio`, `wav`, `video`. |
| `notices` | The stages that could not run as asked (for example punctuation without an LLM). They are also in `document.quality.warnings`, except the notices of the edit (`edited.md` removed, or passages kept as transcribed), which are not about the document. |

### `expand`

`expand(target, *, limit=0, auth=None, options=None)` returns the video ids behind one video, playlist or channel URL, in order and without repeats. A video id costs no request, and `limit` caps the listing (0 lists everything; the `max_videos_per_run` cap belongs to `run`). Like every request, it refuses to start during a cooldown and goes through the same stop guard, so a bot check or rate limit starts the cooldown and raises.

Only a members playlist (`UUMO...`) is listed with cookies, from `auth` or the configured source. With none (or with `auth.policy = "always"` and none), `expand` raises `AuthError` instead of listing anonymously. The ids carry no memory of where they came from, so for ids from a members playlist call `process(video_id, cookies_first=True)`: the video's first request then uses cookies, where otherwise each one is requested anonymously, refused, and only then retried with cookies.

### Video

The video track is opt-in, for callers that need frames (screenshots, say). With `[ytdlp] video = true` (or `Options(ytdlp=YtdlpOptions(video=True))`), `run`, `process` and `fetch` also save `<out>/<video id>/video.mp4` after the audio: the best video-only stream up to 1080p, remuxed to MP4, requested on the same cookie path as the audio, so a members-only or Premium video needs nothing extra.

- It is validated like the audio: it decodes and covers at least 90% of the video's duration. A file that fails is downloaded again, and a valid one is reused.
- A video that is already transcribed is not transcribed again for this. `process` only fetches the missing file, which is one `video` download plus a fresh metadata extraction when the saved one is over an hour old (its signed URLs have expired), made with cookies if the earlier run used them.
- With the option off, the default, no video is ever requested. A failed video download fails the video.
- `anyverbatim.video_file(video_id, out=None)` returns the path of the validated file under `out` (default output root), or `None` when it is missing or fails validation. It never downloads. A probe that times out counts as absent; a missing `ffprobe` raises `DependencyError`, and a malformed id `ValueError`.

### Quantities

`anyverbatim.quantity_tokens(text)` returns the numbers, currency amounts, percentages, tickers, Chinese numerals and spelled-out English numbers in `text` as `anyverbatim.QToken`s in order. It is the tokenizer that numeric verification and the correction guards use.

- `char_start` and `char_end` are half-open offsets into `text`; `surface` is the text matched.
- `value_itn` is the normalized value two spellings share: `一百五十期` and `150期` are both `150期`, `$1.5B` is `$1500000000`, `twenty-five` is `25`.
- `kind` is a `anyverbatim.QKind`: `number`, `currency`, `percent`, `ticker` or `cjk_quantity`.

A Chinese numeral is a quantity when it has two or more numeral characters (`三十`), follows `第` or `百分之`, or is 十 before 几 (`十几`), or has a measure word: a currency, 个, 年, 次, a count classifier such as 家, 种 or 位, a time or measurement unit such as 分钟, 岁 or 公里, or a value unit such as 倍 or 个基点.

- 一 after a figure in 万 or 亿 starts a per-unit phrase, so `三万一个月` is `30000` and `1个月`.
- 点 before tens is a clock time: `三点四十分` is `3点` and `40`.
- Ranges of adjacent digits (`三四个`), idioms (`万一`, `一样`, `十万八千里`) and weekdays are not quantities.
- A fraction's `value_itn` is over/under: `三分之一` and `1/3` are `1/3`.
- The start of a range linked by 到, 至, ~ or - shares its end's 万 or 亿 and currency sign, in either script: `两到3亿美元` and `2到3亿美元` are `$200000000` and `$300000000`, `三到五万` is `30000` and `50000`. A start never takes a scale that would put it at or above its end (`两千到三万` keeps `2000`). A one-digit start may take the end's leading place as well: it does when only that reading fits (`两到三亿`), takes the magnitude alone when only that fits (`五到十二万` is `50000`), and takes the place when both fit only if the end is one digit and a 百 or 千 (`两到三百万` is `2000000`); otherwise it stays unscaled (`两到三十万`, `2到30万`). Chains share the scale in either script (`3到五到七万`). A start with its own magnitude, percent, ordinal or unit, a magnitude on the left (`三万到五`), 千 or 百 alone (`两到三千` is `2` and `3000`) and a list with 、 share nothing. The token's `surface` stays the start as written (`两`, `2`).
- A `-` or `−` written directly after a number or Chinese numeral (not a ticker) links a range and is no minus sign: `10%-20%` is `10%` and `20%`, while `利润-5%` is `-5%`, and so is a percentage after a figure with its own unit, magnitude or currency sign (`3000点-1.5%`, but `30-50%` is a range).
- A rough figure with 几 or 数 carries `~`: `二十几岁` and `20几岁` are `~20`, `十几个` and `10几个` are `~10`, and `数十亿` is `~1000000000`. Each agrees with its other spelling but never with an exact value.

### Errors

Every error `process` and `expand` raise on purpose subclasses `AnyverbatimError`, and carries:

- `fix`: a one-line remedy to show the user, or `""` when there is nothing specific to say. It is set for every `BatchStopError`, `AuthError` and `YtDlpError` they raise.
- `stage`: where the failure happened, or `None` when unknown. While fetching a video it is `info` (the metadata request), `captions`, `audio` or `video`; after the fetch it is the stage that was running (`asr`, `punctuate`, `correct`, ...). A failed video download is `stage == "video"`, and so is every failure of the video-only fetch that a finished document needs when the video track is requested later, so a caller can retry without the video track.

`process` raises the source's own error as it happened: `AuthError`, `UnavailableError`, `YtDlpError`, `MediaValidationError` (a recording that cannot be read, for one), `ProcTimeout`, `EngineError`, `LLMError` or `ContractError`, with `fix` set where a remedy exists.

`LLMUnavailableError` has a `transient` attribute, `False` by default. A provider sets it for a server-side overload or error that passes by itself (the ChatGPT `server_is_overloaded` and HTTP 500, 502, 503 and 504, for one), and `process` then repeats that LLM call up to four more times, waiting about 15, 30, 60 and 120 seconds with jitter, before it raises the original error with the number of attempts in its message. An `LLMClient` you pass as `llm=` opts in by raising `LLMUnavailableError(..., transient=True)`; every other error, `LLMOutputError` included, is raised on the first attempt. Each retry repeats a call that stored nothing on the provider's side, so only raise it for a failure that leaves the call safe to send again.

`BatchStopError` (`signal`, `until`) means YouTube asked to back off; the cooldown is already written, and every later request refuses until it ends. `process` and `expand` both raise it. `AuthError` carries an `AuthState`, and `YtDlpError` its primary `Signal`; both enums are importable from `anyverbatim.errors`. Bad input raises `ValueError`, and a missing engine extra `DependencyError`.

### Dependencies

`check_dependencies(options, source="youtube")` checks that the ASR engine the options select for that source (`"youtube"` or `"recording"`) can be imported, plus the diarizer unless `DiarizeOptions.mode` is `"off"` and the numeric second-opinion engine when one is on, and names the extra that is missing: `whisper` for `w-prod`, and `asr` for the other engines (`c-lid` and `w-runs-lid` need both) and the diarizer. A source whose language is known (`AsrOptions.language`, or a YouTube video's declared language) defaults to `w-prod`, and one whose language is unknown to `c-lid` unless `AsrOptions.languages` is empty (`w-runs-lid` when it holds any other language than `zh` and `en`). A recording's language is known only when forced, and a video's declaration is known only once its metadata is fetched, so for YouTube both engines are checked unless a language is forced. So the default options need both extras, `anyverbatim[whisper,asr]`, for YouTube and recordings alike, and `DiarizeOptions(mode="off")` needs only `anyverbatim[whisper]` together with a forced language, `AsrOptions(languages=())` or `AsrOptions(engine="w-prod")`. YouTube in captions mode needs the diarizer's extra too, since a video without a manual track falls back to ASR. `process` runs the same check before any request. Nothing is imported or downloaded; an unknown engine is a `ConfigError`, and an unknown source a `ValueError`.

### Edited text

`TextOptions(edited=True)`, or `[text] edited = true`, also writes `edited.md` into the source's folder: the transcript's paragraphs edited for reading by the run's LLM, with a note line saying it is not verbatim. See the README's [Edited text](../README.md#edited-text). It needs an LLM: without one, `process` raises `ConfigError` before any work. It is not in the contract, `Result` has no field for it, and no finished document depends on it: `context.json`, `context.md`, `transcript.md` and the run key are the same with it on or off, so a current document is edited with no ASR and no YouTube request. A failed edit raises its `LLMError` with `stage == "edit"`, after the document is written; an `OSError` or `ValueError` in the edit (a full disk, say) is raised as an `AnyverbatimError` with `stage == "edit"` and the original as its `__cause__`; the next call without the option returns that document as current. Read the file from `result.directory / "edited.md"`. It changed or added meaning 0.7 to 1.4 times per audio hour in the [edit evaluation](../evals/results/edit-2026-12-14.md), so the option stays off by default.

### Diarization

`DiarizeOptions(mode="auto")`, the `[diarize]` section of `config.toml`, decides which sources get speaker labels. See [docs/recordings.md](recordings.md#speakers) for how speakers are found, named and merged. `"auto"` is the project's default policy and follows its future changes: today it diarizes every source transcribed with ASR, YouTube videos and recordings alike. `"on"` pins that, and `"off"` diarizes nothing. A manual caption track is never diarized. A document with one speaker sends its text to the LLM without speaker ids, exactly as an undiarized one. A diarized document lists its speakers in `document.speakers` (`S1`, `S2`, … numbered by first appearance when attributed, listed in id order, each with `speech_s`; a later text stage never renumbers them, so ids may have gaps and need not appear in order), names one on every segment and paragraph, and describes the diarizer in `document.transcript.diarization`; an undiarized one has no speakers, `speaker` is `None` everywhere and `transcript.diarization` is `None`. An application that wants no diarization, whatever the source, sets `mode="off"` explicitly.

## Versioning

- 0.1.0 is the first release with a declared surface.
- Before 1.0, a minor release may break the surface. Every break is listed below and in the release notes. A patch release never breaks it.
- 1.0 follows once an application has run on this surface and the recordings milestone has settled.
- The contract version is independent of the package version: it is 2.3 now, and later optional fields become 2.x. A document says the lowest version that has every field it uses. See the README's [contract section](../README.md#contract-2x).

## Breaking changes

### Next release: Cohere Transcribe for sources whose language is unknown

A recording, or a video that declares no language, now defaults to `c-lid` instead of `w-runs-lid`, which wrote some mixed Mandarin and English speech as a translation ([evaluation](../evals/results/cohere-2026-12-28.md), [how it works](recordings.md#mandarin-and-english)). `AsrOptions.engine` still wins, and `AsrOptions(engine="w-runs-lid")` keeps the old path.

Speech that `c-lid` got no words for is listed in `document.transcript.untranscribed` (contract 2.1) and marked in the markdown. A reader that validates against an older copy of the schema refuses such a document; `load_document` of an older release reads it without the list.

Segments and untranscribed stretches that sound like a language outside `languages` carry `maybe_other_language = True` (contract 2.2), and the markdown labels them unsure. An application that quotes or summarizes a transcript should not present such a segment as what was said. The next `run` or `process` that selects a `c-lid` document made before this decodes it again: a few words can differ, and speaker names can be dropped with a warning.

An untranscribed stretch can carry `unclear` (contract 2.3): what two engines read, and largely agreed on, when they were given that audio alone. It can be made up or a translation. Show it only as unsure, and never as part of the transcript's text. The next `run` or `process` that selects a `c-lid` document made before this decodes it again.

- **Model and memory.** The first such run downloads Cohere Transcribe 2 (2.6 GB). The speech worker needs a memory cap of 10 GiB. Without the memory, the disk room or the download, `process` returns a `w-runs-lid` document and its notices say why.
- **Existing documents.** Where `languages` holds only `zh` and `en`, those made with `w-runs-lid` by default are not current any more. The next `run` or `process` that selects one decodes it again, keeps the diarization, asks the LLM again for the batches whose text changed, and drops speaker names with a warning. A recording needs its file passed again; `memos:new` never selects a finished memo. Where `c-lid` cannot run, they stay current.

### Next release: correction keeps the passing part of a refused fix

- Nothing in the stable surface changes. The next `run` or `process` of each document asks the correction LLM again (its prompt changed), then redoes numeric verification, the document and, where its input changed, the numerals stage. Speech recognition, diarization and punctuation are kept.
- For a YouTube video the title and description now go to the correction LLM.
- [What correction may change](../README.md#what-correction-may-change) lists the checks.

### Next release: an opt-in edited text

- `STAGES` and `ProgressStage` gain `edit`, after `write`, and `LLM_STAGES` includes it. It is emitted only with `TextOptions(edited=True)`, so a consumer that maps every stage name needs one more entry.
- `TextOptions` gains `edited` (default `False`). No finished document depends on it: it is left out of the run key.
- With the default options nothing changes: no `edit` event, no `edited.md` and no extra LLM call.

### Next release: Mandarin and English by default when a source's language is unknown

Where this section says `w-runs-lid`, a `languages` of only `zh` and `en` now gets `c-lid`, as [the section on Cohere Transcribe](#next-release-cohere-transcribe-for-sources-whose-language-is-unknown) says.

`AsrOptions.languages` now defaults to `("zh", "en")`, not `()`, and one rule picks the engine for every source when `AsrOptions.engine` is `None`:

1. A source whose language is known uses `w-prod` in that language. It is known when `AsrOptions.language` (`--language`) forces it, or when a YouTube video declares one.
2. A source whose language is unknown, which is every recording and a YouTube video that declares none, uses `w-runs-lid`. It detects each stretch's language within `AsrOptions.languages` and decodes it with that language, and the text stages read each stretch by its own language.
3. With `AsrOptions.languages` empty, such a source uses `w-prod` instead, with one detection among all languages from its first 30 seconds, as before.

Before, every source used `w-prod` unless a recording had `languages` set. With that single detection, a source could come out in a language nobody spoke, and a Mandarin and English conversation was decoded wholly in the language of its opening. In the [default-language evaluation](../evals/results/language-2026-12-09.md), `w-prod` put 2 of 18 public meetings and conversations in the wrong language (an English meeting as Norwegian Nynorsk, a mostly Mandarin conversation as English) and `w-runs-lid` none. `w-runs-lid` was better on English meetings and mixed conversations, and within 0.3 points of `w-prod` on Mandarin meetings and 0.1 points on YouTube videos that declare no language.

- **YouTube.** A video declares no language when yt-dlp reports none (`VideoMetadata.language is None`): the video has no audio-track language and no original-language automatic captions. Such a video now runs `w-runs-lid` within `AsrOptions.languages`; `source.language` stays `None`, and `transcript.languages` lists the languages decoded. A video that declares a language, and any video run with a forced language, keeps `w-prod` and every key it had. A manual caption track is still used as before, and the ASR fallback of captions mode follows the rule. A document is reused by the language the video declared when it was made, so a language yt-dlp reports later does not redo it; it only steers the next decode.
- **Recordings with a forced language.** A recording run with `AsrOptions.language` while `AsrOptions.languages` was set used `w-runs-lid`, one run over the speech. It now uses `w-prod`, the whole file in that language, the path YouTube already took for a known language.
- **Other languages.** A recording, or a video that declares no language, in a language other than Mandarin or English needs `AsrOptions(language=...)` (`--language CODE`) or its languages in `AsrOptions.languages` (`[asr] languages`). Otherwise each stretch is decoded as Mandarin or English, and Whisper may translate the speech instead of transcribing it. Nothing warns about it.
- **Validation.** YouTube used to ignore `AsrOptions.languages`. It is now checked for YouTube too, so a code the engine does not know, such as `("xx",)`, raises `ConfigError` before any request.
- **Dependencies.** `w-runs-lid` needs the `asr` extra. A recording with diarization off now needs `anyverbatim[whisper,asr]`, and so does YouTube with diarization off, since any video may declare no language and `check_dependencies` runs before its metadata is fetched. A forced language, `AsrOptions(languages=())` or `AsrOptions(engine="w-prod")` needs only `anyverbatim[whisper]` with diarization off. `check_dependencies` and `process` raise `DependencyError` before any work or request.
- **Speed.** `w-runs-lid` took about 1.2 times `w-prod`'s decode time on the evaluation meetings, plus voice-activity detection, and about 1.27 times on the YouTube evaluation videos.
- **The way back.** `AsrOptions(languages=())`, `[asr] languages = []` or `load_options(overrides={"asr": {"languages": ()}})` gives `w-prod` again for a source whose language is unknown, with the run key and ASR key it had before, for recordings and YouTube alike. An explicit engine (`AsrOptions(engine=...)`, `[asr] engine`, `--engine`) still wins for every source.

An existing document whose engine or allowed set changed is not current any more, since both are part of the settings a finished document depends on. Its next `run` or `process` does this:

| Existing document | Next `run` or `process` that selects it |
|---|---|
| Recording made with neither `languages` nor `engine` set and no forced language | Decoded again with `w-runs-lid`, which needs the source file passed again, or the memo selected with `memos:ID` or `memos:all`. The diarization is reused. Normalization runs again, and punctuation, correction and number verification ask the LLM again for the batches whose text changed, which after a new decode is most of them. Speaker names are dropped with a warning, since the words changed. |
| Recording made with a forced language while `languages` was set | Decoded again with `w-prod` in that language; otherwise as above. |
| Recording made with a forced language and no `languages` | Unchanged. |
| YouTube video that declares no language, made with no `engine` | Decoded again with `w-runs-lid`. The WAV is remade from the kept audio with no request to YouTube, or the audio is downloaded again if it was deleted. The diarization is reused. The text stages run again, now per stretch, and speaker names are dropped with a warning. During a YouTube cooldown it is refused, as after the fillers change; pass `--ignore-cooldown` to `run`. |
| YouTube video that declares no language, made in captions mode from a manual track | Rebuilt from its stored stages, since its run key now names `w-runs-lid` and the allowed set, the engine its ASR fallback would use. No decode, no LLM call and no request; `created_at` changes. During a YouTube cooldown it is refused like the row above. |
| YouTube video that declares a language, or made with a forced language | Unchanged. |
| Recording made with a detecting engine set (`w-vad-lid`, `w-runs-lid`), `languages` set and no forced language | Unchanged. |
| Recording made with a detecting engine set and no `languages`, or a YouTube video that declares no language made with a detecting engine set | Decoded again, with detection now limited to `AsrOptions.languages`. |
| Recording made with a detecting engine set, a forced language and `languages` set | Decoded again, since a forced language no longer sends the allowed set to the engine. The forced language already decided every chunk, so the text should come out the same. |
| Recording made with `languages` set and no forced language | Unchanged. |
| Any source made with a non-detecting engine set (`w-prod`, `w-vad`, `q-*`, `f-aed`, `m-4bit`) | Unchanged. |
| YouTube video that declares a language, made in captions mode from a manual track | Unchanged. |

`memos:new` never selects a finished memo, so a scheduled job leaves these documents alone. If a document's `transcript.languages` in `context.json` (also shown in the `context.md` header of a recording) names a language nobody spoke, it was decoded in the wrong language: run it again. With `languages = []` set, every one of these documents stays current and nothing is redone.

### Next release: words at a change of speaker

The first words of a turn land on the previous speaker less often ([docs/recordings.md](recordings.md#speakers)). Attribution rules are part of the settings a finished diarized document depends on, so its next `run` or `process` rebuilds it from the stored stages: no ASR or diarizer worker. Where words change speaker before punctuation, the punctuation and correction batches around them are asked of the LLM again, and speaker names saved for that document are dropped with a warning. `transcript.diarization.params.attribution` gains `whisper_lag_s`, `handover_share`, `carry_words` and `carry_gap_s`. The carry rules apply to every engine. Where one speaker's words end with a number and the next speaker's begin with one, `numerals` now leaves both as said. With `[text] numeric_second_opinion` set, that engine decodes again where the moved stretches change its spans, which needs the audio. An `edited.md` whose paragraphs or speakers change is deleted with a notice, and `--edited` asks the LLM for it again.

### Next release: a dash between figures, and 十几

`quantity_tokens` reads `10亿-20亿` and `10%-20%` as two positive figures (the second was negative), and `十几` as the rough `~10`. A finished document is rebuilt from its stored stages: no Whisper run and no download. Stored LLM replies are reused, except where the new readings change a request, and for a punctuation reply that changed how a number reads (`5 10` returned as `510`), which is now refused and asked again. With `[text] numeric_second_opinion` set, that engine decodes again where the new readings change its spans, which needs the audio. Words are also timed better where the words spell the text, so some stretch times may move; speaker names saved for a document whose speaker assignment then differs are dropped with a warning.

### Next release: YouTube videos are diarized by default

`DiarizeOptions(mode="auto")`, the default, now diarizes YouTube videos transcribed with ASR as well as recordings, so an interview or a podcast gets speaker labels. A manual caption track (`AsrOptions(source="captions")`) is never diarized; the ASR fallback used when a video has none is. `DiarizeOptions`' fields and values are unchanged; the default's meaning is what changed.

- **Dependencies.** YouTube with the default options now needs `anyverbatim[whisper,asr]`; with `[whisper]` alone, `check_dependencies` and `process` raise `DependencyError` before any request, naming the `asr` extra and the way to turn diarization off.
- **Prompts.** Speaker ids, and the sentence saying the text is a conversation, reach the punctuation and correction prompts only when two or more people speak. A one-speaker document's prompts are those of an undiarized one, and a monologue is no longer called a conversation. No prompt version changed: a finished one-speaker document (a recording, or a video diarized with `mode = "on"`) stays current. Any rebuild of it asks correction once more with the speaker-free prompts, and punctuation where needed. That includes a change to a display-only option such as `numerals` or `chapters`, because every `TextOptions` field is in the run key and the one-speaker punctuation and correction keys no longer carry `conversation`.
- **Model and memory.** With the default options, a video's first run downloads the diarization model once (about 107 MB, into the Hugging Face cache). The diarizer runs as a second worker process under the same memory cap (`memory_cap_gib`) as the ASR worker.
- **The way back.** `DiarizeOptions(mode="off")`, `[diarize] mode = "off"` or `--no-diarize` keeps every video undiarized, with the run key, stage keys and prompts it had before.

An existing YouTube document made under the default options is not current any more, since the diarizer is part of the settings a finished document depends on. Its next `run` or `process` does this:

| Existing document | Next `run` or `process` |
|---|---|
| YouTube, ASR, one speaker found | Re-diarized, then rebuilt from its stored stages. |
| YouTube, ASR, two or more speakers found | As above, and correction is asked again, as are punctuation where it is needed and number verification for a disputed batch whose prompt changed: the prompts now carry speaker ids, and sentences split at changes of speaker. |
| YouTube, manual captions | Rebuilt from its stored stages, since its run key changed. No request, no worker, no LLM call and no speakers. |
| YouTube whose compressed audio was deleted | The audio is downloaded again, which is a request to YouTube. |
| YouTube made with `mode = "on"` or `"off"` set explicitly | Unchanged. |
| Recording, any number of speakers | Unchanged: it stays current. |

A YouTube video with one speaker found, in detail: the stored Whisper decode is reused, and the 16 kHz WAV is remade from the kept audio with no request to YouTube. Diarization takes seconds (a real-time factor of about 0.003, plus loading the model). The asr and normalize stages are recomputed. Punctuation, correction and number verification are answered from the stored LLM replies, so no LLM call is made, except when the resolved LLM model changed since and for batches that failed before: a reply that failed was never stored, and is asked again on any rerun. `context.md` and `transcript.md` come out byte-identical, except where one of those batches now succeeds, and `context.json` gains `speakers`, `transcript.diarization` and a speaker on each segment.

During a YouTube cooldown, a video whose document is not current under the new default is refused, as after the fillers change. Wait for the cooldown to end, or pass `--ignore-cooldown` to `run`; `anyverbatim render <folder>/context.json --transcript --stdout` still reads what is on disk with no request.

### Next release: fillers are removed by default

`TextOptions.fillers` now defaults to `"remove"`, not `"keep"`, so `Options()` and a `config.toml` without `[text] fillers` drop hesitation fillers from the text: English um, uh, hmm and er, Chinese standalone 嗯 and 啊 at a clause boundary, and a doubled 然后 or 就是说. Demonstratives are never removed, and a stretch is never emptied. To keep the text exactly as said, set `TextOptions(fillers="keep")` or `[text] fillers = "keep"`.

A finished transcript made with the old default is not reused: `fillers` is part of the settings a finished document depends on, so the next `run` or `process` of each YouTube video or recording makes it again, from its stored stages. No Whisper run and no audio download happen. The normalize stage runs once more. Stages after it are redone only where their input text changed: a document with no filler in it makes no new LLM call, and in one with fillers, punctuation and correction ask the LLM again only for the batches whose text changed, and number verification only for a disputed batch whose prompt changed. A YouTube video may repeat its metadata request when the saved one is old. With `fillers = "keep"` set, the document stays current and nothing is redone.

### Next release: renamed to anyverbatim

The project was renamed from ytverbatim to anyverbatim, since it transcribes recordings as well as YouTube videos. The surface is otherwise unchanged.

1. The import path: the package was renamed from `ytverbatim` to `anyverbatim`, so `from ytverbatim import process` is now `from anyverbatim import process`, and `ytverbatim.errors|contract|config` are `anyverbatim.errors|contract|config`.
2. The distribution was renamed too: depend on `anyverbatim[whisper,asr] @ git+https://github.com/ADolkun/anyverbatim`, and drop the old ytverbatim requirement.
3. The base error `YtverbatimError` was renamed to `AnyverbatimError`.
4. Environment variables were renamed from `YTVERBATIM_*` to `ANYVERBATIM_*` (`ANYVERBATIM_HOME`, `ANYVERBATIM_AUTH`, `ANYVERBATIM_JS_RUNTIMES`). An old variable set without its new counterpart is a `ConfigError` whose `fix` names the new one.
5. A new document's `generator.name` is `anyverbatim`.

Stored work carries over. On first use, each directory left from before the project was renamed (`~/.local/share/ytverbatim`, `~/.config/ytverbatim`, `~/.local/state/ytverbatim`, `~/Library/Caches/ytverbatim`) is moved to its `anyverbatim` counterpart in one rename, and a notice goes to stderr. If both exist, the call raises `ConfigError` and moves nothing. A move to another filesystem is never copied: it raises `ConfigError` too. A home set with `ANYVERBATIM_HOME` is never moved. Transcripts, diarization and LLM results made before the rename stay current, so the first run after it rebuilds only `context.json` and `context.md`.

### 0.1.0

1. `process` returns a `Result`, not a `ContextDocument`. Read `result.document`.
2. Contract 2.0: `document.video` is `document.source` (check `source.kind == "youtube"`), and `document.access` is `document.source.access`. `load_document` still upgrades 1.0 and 1.1 documents in memory.
3. Internal modules are no longer API. Of the modules an application may have imported, `ids`, `paths`, `pipeline`, `acquire.*`, `auth.*`, `asr.*`, `ytdlp.*` and `llm.*` are internal; the names below replace what they were used for.
4. `BatchStopError.fix` is set by `process` as well as `expand`, and every error from either has a `stage` attribute.
5. `AsrOptions.engine` defaults to `None`, meaning the source's default engine. That is `w-prod` for YouTube, and for a recording too unless `AsrOptions.languages` is non-empty, which makes it `w-runs-lid`. An engine you set wins for every source. Since `w-runs-lid` checks the languages it is given, an unknown code in `languages` is now a `ConfigError` for a recording, where `w-prod` ignored it.
6. A new `[diarize]` section (`DiarizeOptions`, a new `Options.diarize` field); `auto` means no change for YouTube.
7. `ProgressEvent.video_id` is now `ProgressEvent.id`, since it also names recordings.
8. `process` no longer takes `runner_factory`.

If you imported internals, the replacements are:

| Before | Now |
|---|---|
| `ids.extract_video_id`, `ids.classify`, `ids.RefKind`, `ids.video_url` | `parse_youtube` (read `.id` and `.kind`), `RefKind`, `video_url` |
| `acquire.session.MEMBERS_PLAYLIST_PREFIX` | `parse_youtube(url).members_only` |
| `paths.video_dir`, `pipeline.video_lock`, `pipeline.CONTEXT_JSON`, reading `context.json` under the lock | `result.directory`, `result.json_bytes` |
| `acquire.video.video_file` after `process` | `result.video_path` |
| `acquire.audio.WAV_NAME` and inferring the failed stage from progress events | `error.stage == "video"` |
| `asr.registry.get` and `check_dependencies` | `check_dependencies(options)` |
| `auth.cooldown.stop_fix`, `auth.fixes.fix_for` | `error.fix`, always set by `process` and `expand` |
| `auth.state.AuthState`, `ytdlp.types.Signal` | `anyverbatim.errors.AuthState`, `anyverbatim.errors.Signal` |
| `auth.chromium.SUPPORTED_BROWSERS` | `anyverbatim.SUPPORTED_BROWSERS` |
| `pipeline.ProgressEvent`, `anyverbatim.llm.LLMClient` and its request types | `anyverbatim.ProgressEvent`, `LLMClient`, `LLMRequest`, `LLMResponse`, `Usage` |
| `pipeline.VideoResult`, `BatchReport`, `VideoOutcome` in a test double | a fake `process` that returns a `Result` |

## Not in the library yet

Voice Memos listing, speaker renaming (`anyverbatim speakers`), folder expansion, a recording type with caller-given metadata, and batch reports stay CLI features. They can be added without breaking the surface.
