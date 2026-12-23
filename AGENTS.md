# Audio Book Maker — Agent Instructions

## Purpose

Convert EPUB or PDF chapters into a chaptered M4B, locally with Kokoro or, opt-in, through the ElevenLabs API. Use `audiobook.py`; it checkpoints every synthesis unit, validates artifacts, and resumes safely after interruption.

## Rules

- Run Python through `.venv/bin/python`, or through the Docker image (see [Docker](#docker)).
- Use `audiobook.py` for Kokoro and ElevenLabs rendering. Never use `render_chapter.py` for a full book; it is an unsafe legacy comparison script.
- `render_chatterbox.py` is comparison-only. `audiobook.py` does not support Chatterbox.
- Do not start a full-book render until the user has approved the engine, voice, chapter scope, and spoken-title choice. An ElevenLabs render is billed per character: state the character count and cost first.
- Never write the ElevenLabs API key into a file the repository tracks, a plan, or a command echoed to the log. It is read from `ELEVENLABS_API_KEY` only.
- Never delete `out/work/runs/` or its `_unit-cache` during recovery. Those files contain completed synthesis.
- Resume by rerunning the exact command. Do not alter voice, language, speed, title behavior, model repository, device, or chapter order unless a new immutable plan is intended.
- Never write directly over checkpoint files or published M4Bs. Let `audiobook.py` perform atomic publication.

## Environment

Expected project inputs and executables:

```text
books/the-prince.epub
books/super_system_2.pdf
.venv/bin/python
ffmpeg
ffprobe
```

Both engines write mono 24 kHz float-WAV checkpoints, followed by a single final AAC encode. Kokoro is the default engine.

Install the pinned dependencies into `.venv` with `uv pip install --python .venv/bin/python -r requirements.txt`. `requirements.in` lists the top-level packages; regenerate `requirements.txt` from it with the command at its top.

abogen 1.3.1's caps-quote normalizer speaks everything after an unclosed opening quote twice, so every paragraph of a multi-paragraph quotation but the last was doubled. `audiobook.py` replaces that function (`normalize_all_caps_quotes`) and names the patch in the plan's `extraction.normalizer_patches`. Remove both once an abogen release includes upstream fix #196.

## Docker

The image pins Python, every Python package (`requirements.txt`) and ffmpeg, so a host upgrade cannot break a render. The repository is mounted at `/app`, so `books/` and `out/` (checkpoints included) stay on the host; Kokoro weights persist in the `hf-cache` volume.

```bash
docker compose build
docker compose run --rm audiobook render books/the-prince.epub --chapters 9 --no-title \
  --runs-dir out/work/smoke-runs --output out/work/resume-smoke.m4b
docker compose run --rm --entrypoint python audiobook -m unittest -v test_audiobook.py
```

Every `audiobook.py` argument works after `render`. Packaging records the ffmpeg version, so the first containerized run of an existing plan repackages the M4B once; committed units are reused.

## ElevenLabs engine

`--engine elevenlabs` sends text to the ElevenLabs text-to-speech API instead of rendering with Kokoro. It runs only when `ELEVENLABS_API_KEY` is set and stops before planning when it is not. Kokoro plans are unchanged by its presence.

- `--voice` takes an ElevenLabs voice ID; the default is George (`JBFqnCBsd6RMkjVDRZzb`). Other premade narrators: Daniel `onwK4e9ZLuTAKqWW03F9`, Brian `nPczCjzI2devNBz1zQrb`, Adam `pNInz6obpgDQGcFmaJgB`, Eric `cjVigY5qzO86Huf0OWal`.
- `--elevenlabs-model` defaults to `eleven_v4_turbo` (pay-as-you-go $0.04 per 1,000 characters at the time of writing); `eleven_v4` costs twice that for similar quality.
- `--lang` still selects abogen's text normalization and the spoken chapter word. `--speed` must stay within 0.7–1.2. `--device`, `--repo-id` and `--espeak-language` are Kokoro-only.
- `--paragraph-voice LANG=VOICE_ID` maps a marked language to another voice ID, for example `es=<voice id>`.
- A unit is one paragraph, or, for a paragraph over 2,000 characters, whole sentences packed under that limit. The neighbouring pieces of the same paragraph go with each request as `previous_text`/`next_text`.
- Audio arrives as raw 24 kHz 16-bit PCM, so nothing is resampled or decoded lossily. Requests use a fixed seed, but the API is not bit-reproducible: the committed unit WAV is the source of truth, and resume reuses it instead of paying again.
- The default output name ends in ` - ElevenLabs`, so it never replaces the Kokoro book of the same title.

```bash
ELEVENLABS_API_KEY=... .venv/bin/python audiobook.py render \
  books/the-prince.epub \
  --chapters 9 \
  --engine elevenlabs \
  --voice JBFqnCBsd6RMkjVDRZzb \
  --no-title \
  --resume \
  --runs-dir out/work/smoke-runs \
  --output out/work/elevenlabs-smoke.m4b
```

## Output layout

```text
out/
├── books/  # finished audiobooks for the user
└── work/   # checkpoints, caches, smoke renders, prompts and intermediate files
```

Keep human-facing M4Bs in `out/books/`. Put everything an operator does not normally need to inspect under `out/work/`.


## Smoke render

Render section index 9 without a separately spoken title:

```bash
.venv/bin/python audiobook.py render \
  books/the-prince.epub \
  --chapters 9 \
  --engine kokoro \
  --voice bm_george \
  --lang b \
  --speed 1.0 \
  --no-title \
  --resume \
  --runs-dir out/work/smoke-runs \
  --output out/work/resume-smoke.m4b
```

Run the same command again to verify recovery. The second run must report `REUSE` for all units, the chapter, the final M4B, and the published output; it must not report `SYNTH`.

## Non-English books

`--lang` selects the Kokoro language code and, with it, the voice family: `e` = Spanish (`ef_dora`, `em_alex`, `em_santa`). For any non-English `--lang`, `audiobook.py` switches off abogen's English-only rewrites (number, currency, title, contraction and footnote handling — the last one eats the digit in units such as `m2`) and runs a language pre-normalizer instead.

`--espeak-language` overrides the espeak-ng voice behind the G2P; Kokoro maps `e` to peninsular `es`. Use `es-419` for Latin American Spanish (seseo and yeísmo: *sero*, *por siento*, *novijos*). The override is part of the engine identity, so it is frozen into the plan and a resume can never switch dialect.

Spanish pre-normalization (`normalize_spanish`) speaks figures and units instead of leaving them to espeak, which reads `1.635` as *uno punto seiscientos* and `0,75 kg/a/d` as *sero, setenta y sinco kilogramo barra a barra de*. Extend `SPANISH_UNITS` and `SPANISH_ABBREVIATIONS` when a book uses units they do not cover.

Voice audition (one section each, published under `out/work/`):

```bash
for v in ef_dora em_alex em_santa; do
  .venv/bin/python audiobook.py render \
    "books/Recria y engorde de bovinos.epub" \
    --chapters 0 \
    --engine kokoro \
    --voice "$v" \
    --lang e \
    --espeak-language es-419 \
    --speed 1.0 \
    --no-title \
    --resume \
    --runs-dir out/work/smoke-runs \
    --output "out/work/voz-$v.m4b"
done
```

Use `--no-title` for these EPUBs: the extractor already emits the section heading as the first spoken chunk, so a spoken title says it twice. Every EPUB heading (`h1`–`h6`) is extracted as a paragraph of its own, so it gets a paragraph pause instead of running into the first sentence after it.

## Paragraphs in another language

An EPUB paragraph marked `<p lang="es">` (book-parser writes it from a `[es] ` line prefix) is read by the voice that `--paragraph-voice LANG=VOICE[:ESPEAK]` maps to that language; every other paragraph keeps the narrator. The voice prefix sets the Kokoro language (`ef_dora` → `e`), and the optional espeak voice works like `--espeak-language`. A marked language without a mapping is read by the narrator. The paragraph voices are part of the immutable plan.

Juan Perón: British narrator, Spanish epigraphs in Latin American Spanish, published as `out/books/Juan Peron The Life of the Peoples Colonel - Jill Hedges.m4b`:

```bash
.venv/bin/python audiobook.py render \
  "books/Juan Peron - audiobook.epub" \
  --chapters 0:19 \
  --engine kokoro \
  --voice bm_george \
  --lang b \
  --paragraph-voice es=ef_dora:es-419 \
  --speed 1.0 \
  --no-title \
  --resume
```

## PDF books

A PDF has no chapter markup, so `audiobook.py` extracts one section per page and the operator groups pages into chapters with `--chapter-map` (mutually exclusive with `--chapters`). Section indices are zero-based: section `2` is page 3.

```json
[
  {"title": "Foreword", "sections": "2:4"},
  {"title": "Preface", "sections": "5:6"}
]
```

Paragraph structure is recovered from page geometry, because typeset body text has no blank lines: a paragraph ends where the next line starts a new text block, where extra leading precedes it, or where the ragged right edge shows that the next line's first word would still have fitted. A mid-sentence break in front of a lowercase word is treated as layout noise. Bare-numeral lines are dropped as page footers, dot leaders are collapsed, and a paragraph split by a page break is rejoined inside a chapter.

PDF metadata is usually junk, so pass `--title` and `--author`; both are frozen into the plan and drive the M4B tags and the default output filename. A PDF contributes no cover, and `audiobook.py` validates that the M4B then carries no video stream.

`--hyphenated-numbers separate` speaks `10-9` as *ten nine* instead of abogen's range reading *ten to nine*. Use it for books where hyphenated numerals are pairs — card ranks, scores — and leave the default `range` where `10-20` really is a range.

Use `--no-title` when the page text already opens with the chapter heading, which is the normal case for a PDF.

Super System 2 is 446 pages of poker with 17 chapters, published as `out/books/Super System 2 - Doyle Brunson.m4b`:

```bash
.venv/bin/python audiobook.py render \
  books/super_system_2.pdf \
  --chapter-map books/super_system_2.chapters.json \
  --title "Super System 2" \
  --author "Doyle Brunson" \
  --engine kokoro \
  --voice am_michael \
  --lang a \
  --speed 1.0 \
  --hyphenated-numbers separate \
  --no-title \
  --resume
```

The card suits in this PDF have no Unicode mapping — every extractor emits a placeholder, so `A? K?` is really `A♦ K♦`. The suit cannot be recovered; a placeholder glued to a card rank is dropped, and the rank alone is spoken.

## Full-book render

After explicit user approval, render the 26 core chapters, EPUB indices 9–34:

```bash
.venv/bin/python audiobook.py render \
  books/the-prince.epub \
  --chapters 9:34 \
  --engine kokoro \
  --voice bm_george \
  --lang b \
  --speed 1.0 \
  --resume
```

Default output:

```text
out/books/The Prince - Niccolo Machiavelli.m4b
```

Omit spoken chapter titles only when explicitly requested by adding `--no-title`. Chapter order follows the order supplied to `--chapters`; changing it creates a different plan.

## Runtime messages

```text
PLAN      immutable plan selected
SYNTH     unit is being generated
RETRY     failed unit is being attempted again
REUSE     committed artifact in this run was validated and reused
IMPORT    validated unit was copied from the cross-plan content cache
ASSEMBLE  chapter PCM is being rebuilt from committed units
PACKAGE   final AAC/M4B is being rebuilt
PUBLISHED validated M4B was atomically copied to the requested output
```

If the process, terminal, or machine stops, rerun the exact command. Valid units are rehashed, fully decoded, and reused; incomplete `.part.*` files are discarded; invalid chapter or M4B assembly is rebuilt without rerunning valid TTS units.

## Recovery verification

Run the behavioral recovery test:

```bash
.venv/bin/python -m unittest -v test_audiobook.py
```

The test hard-kills a spawned renderer during unit 4 of 5, verifies units 1–3 remain byte-identical, resumes only units 4–5, checks two exact chapter boundaries, confirms a third process performs zero synthesis, and verifies metadata-only plans import cached units. The ElevenLabs tests run against a local HTTP stand-in and never call the paid API.

## Final media verification

Inspect streams, chapters, duration, and metadata:

```bash
ffprobe -v error \
  -show_entries 'format=duration:format_tags=title,artist:stream=codec_name,codec_type,sample_rate,channels:chapter=start_time,end_time:chapter_tags=title' \
  -of json \
  'out/books/The Prince - Niccolo Machiavelli.m4b'
```

Require one AAC audio stream, mono 24 kHz audio, 26 ordered chapters for the default scope, chapter 1 starting at zero, correct title/author, and an attached cover image. Then fully decode the audio:

```bash
ffmpeg -v error \
  -i 'out/books/The Prince - Niccolo Machiavelli.m4b' \
  -map 0:a:0 \
  -f null -
```

Success produces no ffmpeg error output. `audiobook.py` performs these validation gates before publication; the explicit commands provide operator-visible confirmation.
