# Audio Book Maker — Agent Instructions

## Purpose

Convert EPUB chapters into a chaptered M4B locally with Kokoro. Use `audiobook.py`; it checkpoints every synthesis unit, validates artifacts, and resumes safely after interruption.

## Rules

- Run Python through `.venv/bin/python`.
- Use `audiobook.py` for Kokoro rendering. Never use `render_chapter.py` for a full book; it is an unsafe legacy comparison script.
- `render_chatterbox.py` is comparison-only. `audiobook.py` does not support Chatterbox.
- Do not start a full-book render until the user has approved the engine, voice, chapter scope, and spoken-title choice.
- Never delete `out/runs/` or its `_unit-cache` during recovery. Those files contain completed synthesis.
- Resume by rerunning the exact command. Do not alter voice, language, speed, title behavior, model repository, device, or chapter order unless a new immutable plan is intended.
- Never write directly over checkpoint files or published M4Bs. Let `audiobook.py` perform atomic publication.

## Environment

Expected project inputs and executables:

```text
books/the-prince.epub
.venv/bin/python
ffmpeg
ffprobe
```

The implemented engine is Kokoro with mono 24 kHz float-WAV checkpoints and a single final AAC encode.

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
  --runs-dir out/smoke-runs \
  --output out/resume-smoke.m4b
```

Run the same command again to verify recovery. The second run must report `REUSE` for all units, the chapter, the final M4B, and the published output; it must not report `SYNTH`.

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
out/The Prince - Niccolo Machiavelli.m4b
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

The test hard-kills a spawned renderer during unit 4 of 5, verifies units 1–3 remain byte-identical, resumes only units 4–5, checks two exact chapter boundaries, confirms a third process performs zero synthesis, and verifies metadata-only plans import cached units.

## Final media verification

Inspect streams, chapters, duration, and metadata:

```bash
ffprobe -v error \
  -show_entries 'format=duration:format_tags=title,artist:stream=codec_name,codec_type,sample_rate,channels:chapter=start_time,end_time:chapter_tags=title' \
  -of json \
  'out/The Prince - Niccolo Machiavelli.m4b'
```

Require one AAC audio stream, mono 24 kHz audio, 26 ordered chapters for the default scope, chapter 1 starting at zero, correct title/author, and an attached cover image. Then fully decode the audio:

```bash
ffmpeg -v error \
  -i 'out/The Prince - Niccolo Machiavelli.m4b' \
  -map 0:a:0 \
  -f null -
```

Success produces no ffmpeg error output. `audiobook.py` performs these validation gates before publication; the explicit commands provide operator-visible confirmation.
