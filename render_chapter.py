#!/usr/bin/env python
"""Render one or more EPUB chapters to audio with Kokoro.

Bypasses abogen's wizard (whose chapter-selection path reuses stale chunks:
build_chunks_for_chapters runs only at prepare time in
abogen/webui/routes/utils/form.py:858-860, and wizard_update's "chapters"
branch never rebuilds them). Uses abogen's parser/chunker/normalizer directly,
so chunk content always matches the selected chapter.

Usage:
    render_chapter.py BOOK.epub --list
    render_chapter.py BOOK.epub --chapter 9 [--chapter 14] \
        [--voice bm_george] [--lang b] [--speed 1.0] [--out-dir out]
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 24000
PARAGRAPH_GAP_S = 0.35
TITLE_GAP_S = 0.6


def load_book(path: Path):
    from abogen.book_parser import get_book_parser

    parser = get_book_parser(str(path))
    parser.load()
    parser.process_content(replace_single_newlines=False)
    # get_chapters() -> [(href, title), ...]; text lives in content_texts[href]
    return parser.get_chapters(), parser.content_texts


def build_payload(chapters, texts, wanted: set[int]):
    from abogen.utils import calculate_text_length

    payload = []
    for index, (href, title) in enumerate(chapters):
        text = texts.get(href) or ""
        payload.append(
            {
                "id": f"{index:04d}",
                "href": href,
                "title": title,
                "text": text,
                "characters": calculate_text_length(text),
                "enabled": index in wanted,
            }
        )
    return payload


def normalize(text: str) -> str:
    from abogen.kokoro_text_normalization import normalize_for_pipeline

    return normalize_for_pipeline(text)


def spoken_title(title: str) -> str:
    """'I: How Many Kinds...' -> 'Chapter 1. How Many Kinds...'"""
    from abogen.kokoro_text_normalization import normalize_roman_numeral_titles

    # normalize_roman_numeral_titles takes a Sequence[str] and returns List[str];
    # passing a bare string iterates it per-character.
    cleaned = normalize_roman_numeral_titles([str(title or "").strip()])[0]
    match = re.match(r"^\s*(\d+)\s*[:.]\s*(.+)$", cleaned)
    if match:
        cleaned = f"Chapter {match.group(1)}. {match.group(2)}"
    if cleaned and not cleaned.endswith((".", "!", "?")):
        cleaned += "."
    return cleaned


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(SAMPLE_RATE * seconds), dtype=np.float32)


def write_wav(path: Path, audio: np.ndarray) -> None:
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())


def to_m4b(wav_path: Path, m4b_path: Path, title: str, author: str, chapters: list[dict]) -> None:
    meta = [";FFMETADATA1", f"title={title}", f"artist={author}"]
    for entry in chapters:
        meta += [
            "[CHAPTER]",
            "TIMEBASE=1/1000",
            f"START={int(entry['start'] * 1000)}",
            f"END={int(entry['end'] * 1000)}",
            f"title={entry['title']}",
        ]
    meta_path = m4b_path.with_suffix(".ffmeta")
    meta_path.write_text("\n".join(meta) + "\n", encoding="utf-8")
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(wav_path),
            "-f", "ffmetadata", "-i", str(meta_path),
            "-map", "0:a", "-map_metadata", "1", "-map_chapters", "1",
            "-c:a", "aac", "-q:a", "2",
            "-movflags", "+faststart",
            "-f", "mp4", str(m4b_path),
        ],
        check=True,
    )
    meta_path.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("epub", type=Path)
    ap.add_argument("--chapter", type=int, action="append", default=[])
    ap.add_argument("--voice", default="bm_george")
    ap.add_argument("--lang", default="b", help="Kokoro lang_code: a=US, b=UK")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--out-dir", type=Path, default=Path("out"))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--no-title", action="store_true", help="skip spoken chapter title")
    args = ap.parse_args()

    chapters, texts = load_book(args.epub)

    if args.list or not args.chapter:
        print(f"{'idx':>4}  {'chars':>7}  title")
        print("-" * 78)
        for index, (href, title) in enumerate(chapters):
            n = len(texts.get(href) or "")
            print(f"{index:>4}  {n:>7}  {str(title)[:60]}")
        if not args.chapter:
            print("\nPass --chapter IDX (repeatable) to render.")
        return 0

    wanted = set(args.chapter)
    payload = build_payload(chapters, texts, wanted)
    selected = [c for c in payload if c["enabled"]]
    if not selected:
        print(f"error: no chapter matched {sorted(wanted)}", file=sys.stderr)
        return 1

    from abogen.chunking import build_chunks_for_chapters
    from kokoro import KPipeline

    print(f"voice={args.voice} lang={args.lang} speed={args.speed}")
    pipeline = KPipeline(lang_code=args.lang)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_audio: list[np.ndarray] = []
    marks: list[dict] = []
    elapsed_audio = 0.0
    started = time.time()

    for chapter in selected:
        chunks = build_chunks_for_chapters([chapter], level="paragraph")
        total_chars = sum(len(c.get("text") or "") for c in chunks)
        print(
            f"\n[{chapter['id']}] {str(chapter['title'])[:56]}\n"
            f"  {chapter['characters']} chars -> {len(chunks)} paragraph chunks "
            f"({total_chars} chars chunked)"
        )
        if total_chars < chapter["characters"] - 40:
            print("  WARNING: chunk chars < chapter chars (content loss)")

        chapter_audio: list[np.ndarray] = []
        if not args.no_title:
            title_text = spoken_title(chapter["title"])
            for result in pipeline(normalize(title_text), voice=args.voice, speed=args.speed):
                chapter_audio.append(np.asarray(result.audio, dtype=np.float32))
            chapter_audio.append(silence(TITLE_GAP_S))

        done = 0
        for chunk in chunks:
            raw = (chunk.get("text") or "").strip()
            if not raw:
                continue
            for result in pipeline(normalize(raw), voice=args.voice, speed=args.speed):
                chapter_audio.append(np.asarray(result.audio, dtype=np.float32))
            chapter_audio.append(silence(PARAGRAPH_GAP_S))
            done += len(raw)
            print(f"  {done}/{total_chars} chars", end="\r", flush=True)

        joined = np.concatenate(chapter_audio) if chapter_audio else silence(0.1)
        duration = len(joined) / SAMPLE_RATE
        marks.append(
            {
                "title": str(chapter["title"]),
                "start": elapsed_audio,
                "end": elapsed_audio + duration,
            }
        )
        elapsed_audio += duration
        all_audio.append(joined)
        rate = chapter["characters"] / max(time.time() - started, 1e-6)
        print(f"  -> {duration:.1f}s audio   ({rate:.0f} chars/sec compute)")

    audio = np.concatenate(all_audio)
    stem = f"{args.epub.stem}_ch{'-'.join(str(i) for i in sorted(wanted))}_{args.voice}"
    wav_path = args.out_dir / f"{stem}.wav"
    m4b_path = args.out_dir / f"{stem}.m4b"
    write_wav(wav_path, audio)

    from abogen.book_parser import get_book_parser

    parser = get_book_parser(str(args.epub))
    parser.load()
    meta = parser.get_metadata() or {}
    title = str(meta.get("title") or args.epub.stem)
    author = str(meta.get("creator") or meta.get("author") or "Unknown")

    to_m4b(wav_path, m4b_path, title, author, marks)

    total = len(audio) / SAMPLE_RATE
    print(
        f"\nwrote {wav_path} and {m4b_path}\n"
        f"total audio {total:.1f}s ({total / 60:.2f} min) in {time.time() - started:.0f}s wall"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
