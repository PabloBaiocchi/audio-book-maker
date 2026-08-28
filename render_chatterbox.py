#!/usr/bin/env python
"""Render pre-extracted chapter JSON to audio with Chatterbox TTS.

Input is the engine-agnostic JSON written by the abogen-side dump
(out/text/chNN.json: {"index", "title", "paragraphs": [...]}), so Chatterbox
and Kokoro receive byte-identical text.

Chatterbox degrades on long inputs, so paragraphs are split into
sentence groups of <= --max-chars before each generate() call.

Usage:
    render_chatterbox.py out/text/ch09.json [out/text/ch10.json] \
        [--exaggeration 0.5] [--cfg-weight 0.5] [--temperature 0.8] \
        [--device mps] [--seed 0] [--out-dir out]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
import wave
from pathlib import Path

import numpy as np
import torch

PARAGRAPH_GAP_S = 0.35
TITLE_GAP_S = 0.6
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def split_for_tts(paragraph: str, max_chars: int) -> list[str]:
    """Group whole sentences into segments of at most max_chars."""
    if len(paragraph) <= max_chars:
        return [paragraph]
    segments: list[str] = []
    current = ""
    for sentence in SENT_SPLIT.split(paragraph):
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > max_chars:
            # single over-long sentence: break on commas, then hard-wrap
            if current:
                segments.append(current)
                current = ""
            piece = ""
            for part in re.split(r"(?<=,)\s+", sentence):
                if len(piece) + len(part) + 1 <= max_chars:
                    piece = f"{piece} {part}".strip()
                else:
                    if piece:
                        segments.append(piece)
                    piece = part if len(part) <= max_chars else ""
                    if not piece:
                        for i in range(0, len(part), max_chars):
                            segments.append(part[i : i + max_chars])
            if piece:
                segments.append(piece)
            continue
        if len(current) + len(sentence) + 1 <= max_chars:
            current = f"{current} {sentence}".strip()
        else:
            if current:
                segments.append(current)
            current = sentence
    if current:
        segments.append(current)
    return segments


def spoken_title(title: str) -> str:
    cleaned = str(title or "").strip()
    match = re.match(r"^\s*([IVXLCDM]+|\d+)\s*[:.]\s*(.+)$", cleaned)
    if match:
        head = match.group(1)
        if not head.isdigit():
            vals = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
            total, prev = 0, 0
            for ch in reversed(head.upper()):
                v = vals[ch]
                total += v if v >= prev else -v
                prev = max(prev, v)
            head = str(total)
        cleaned = f"Chapter {head}. {match.group(2)}"
    if cleaned and not cleaned.endswith((".", "!", "?")):
        cleaned += "."
    return cleaned


def write_wav(path: Path, audio: np.ndarray, sr: int, peak_dbfs: float = -3.0) -> None:
    """Peak-normalize to peak_dbfs before quantizing.

    Chatterbox routinely emits samples beyond +/-1.0; hard-clipping them
    produced a 0.0 dBFS (clipped) master on the first run.
    """
    target = 10.0 ** (peak_dbfs / 20.0)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0:
        audio = audio * (target / peak)
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(pcm.tobytes())


def to_m4b(wav_path: Path, m4b_path: Path, title: str, author: str, marks: list[dict]) -> None:
    meta = [";FFMETADATA1", f"title={title}", f"artist={author}"]
    for m in marks:
        meta += [
            "[CHAPTER]",
            "TIMEBASE=1/1000",
            f"START={int(m['start'] * 1000)}",
            f"END={int(m['end'] * 1000)}",
            f"title={m['title']}",
        ]
    meta_path = m4b_path.with_suffix(".ffmeta")
    meta_path.write_text("\n".join(meta) + "\n", encoding="utf-8")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_path),
         "-f", "ffmetadata", "-i", str(meta_path),
         "-map", "0:a", "-map_metadata", "1", "-map_chapters", "1",
         "-c:a", "aac", "-q:a", "2", "-movflags", "+faststart",
         "-f", "mp4", str(m4b_path)],
        check=True,
    )
    meta_path.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("chapters", nargs="+", type=Path)
    ap.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    ap.add_argument("--exaggeration", type=float, default=0.5)
    ap.add_argument("--cfg-weight", type=float, default=0.5)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-chars", type=int, default=280)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--audio-prompt", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("out"))
    args = ap.parse_args()

    device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        print("mps unavailable, falling back to cpu")
        device = "cpu"

    from chatterbox.tts import ChatterboxTTS

    print(f"loading chatterbox on {device} ...")
    t_load = time.time()
    model = ChatterboxTTS.from_pretrained(device=device)
    sr = model.sr
    print(f"loaded in {time.time() - t_load:.0f}s  sr={sr}")
    print(
        f"exaggeration={args.exaggeration} cfg_weight={args.cfg_weight} "
        f"temperature={args.temperature} max_chars={args.max_chars} seed={args.seed}"
    )

    gen_kwargs = dict(
        exaggeration=args.exaggeration,
        cfg_weight=args.cfg_weight,
        temperature=args.temperature,
    )
    if args.audio_prompt:
        gen_kwargs["audio_prompt_path"] = str(args.audio_prompt)

    def gen(text: str) -> np.ndarray:
        torch.manual_seed(args.seed)
        wav = model.generate(text, **gen_kwargs)
        return wav.squeeze(0).detach().cpu().numpy().astype(np.float32)

    def silence(seconds: float) -> np.ndarray:
        return np.zeros(int(sr * seconds), dtype=np.float32)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_audio: list[np.ndarray] = []
    marks: list[dict] = []
    clock = 0.0
    started = time.time()
    indices: list[int] = []

    for path in args.chapters:
        data = json.loads(path.read_text(encoding="utf-8"))
        idx, title = data["index"], data["title"]
        paragraphs = data["paragraphs"]
        indices.append(idx)
        total_chars = sum(len(p) for p in paragraphs)
        print(f"\n[ch{idx:02d}] {str(title)[:56]}\n  {len(paragraphs)} paragraphs, {total_chars} chars")

        chapter_audio = [gen(spoken_title(title)), silence(TITLE_GAP_S)]
        done = 0
        for para in paragraphs:
            for seg in split_for_tts(para, args.max_chars):
                chapter_audio.append(gen(seg))
            chapter_audio.append(silence(PARAGRAPH_GAP_S))
            done += len(para)
            print(f"  {done}/{total_chars} chars  ({time.time() - started:.0f}s)", end="\r", flush=True)

        joined = np.concatenate(chapter_audio)
        dur = len(joined) / sr
        marks.append({"title": str(title), "start": clock, "end": clock + dur})
        clock += dur
        all_audio.append(joined)
        print(f"  -> {dur:.1f}s audio   ({total_chars / max(time.time() - started, 1e-6):.1f} chars/sec compute)")

    audio = np.concatenate(all_audio)
    stem = f"the-prince_ch{'-'.join(str(i) for i in indices)}_chatterbox"
    wav_path = args.out_dir / f"{stem}.wav"
    m4b_path = args.out_dir / f"{stem}.m4b"
    write_wav(wav_path, audio, sr)
    to_m4b(wav_path, m4b_path, "The Prince", "Niccolò Machiavelli", marks)

    total = len(audio) / sr
    print(
        f"\nwrote {wav_path} and {m4b_path}\n"
        f"total audio {total:.1f}s ({total / 60:.2f} min) in {time.time() - started:.0f}s wall"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
