#!/usr/bin/env python
"""Resumable EPUB/PDF-to-M4B rendering with atomic checkpoints, via Kokoro or ElevenLabs."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import soundfile as sf

SAMPLE_RATE = 24_000
PARAGRAPH_GAP_FRAMES = 8_400
TITLE_GAP_FRAMES = 14_400
# The plan schema versions the plan document; the unit schema versions what a
# single synthesis unit depends on. They are separate so the plan can gain
# fields without invalidating committed audio.
PLAN_SCHEMA_VERSION = 2
UNIT_SCHEMA_VERSION = 1
MARKER_SCHEMA_VERSION = 1
SEGMENTER_VERSION = "kokoro-phonemes-v1"
# ElevenLabs takes text, not phonemes: a paragraph is one request unless it is
# longer than the limit, in which case it is split at sentence ends. The limit
# sits well under every model's per-request cap and keeps one request short
# enough that a regeneration does not redo much audio.
ELEVENLABS_SEGMENTER_VERSION = "sentences-v1"
ELEVENLABS_MAX_UNIT_CHARACTERS = 2_000
ELEVENLABS_API = "https://api.elevenlabs.io"
ELEVENLABS_DEFAULT_MODEL = "eleven_v4_turbo"
ELEVENLABS_DEFAULT_VOICE = "JBFqnCBsd6RMkjVDRZzb"  # George, premade British narrator
# Raw 16-bit PCM at the pipeline rate: no resampling, no lossy decode.
ELEVENLABS_OUTPUT_FORMAT = f"pcm_{SAMPLE_RATE}"
# Best-effort deterministic sampling, so a regenerated unit keeps its delivery.
ELEVENLABS_SEED = 0
ELEVENLABS_SPEED_RANGE = (0.7, 1.2)
# An ElevenLabs paragraph voice still has its text normalized per Kokoro
# language code; the EPUB lang tag names that language.
KOKORO_LANGUAGE_BY_TAG = {"en": "a", "es": "e", "fr": "f", "hi": "h", "it": "i", "ja": "j", "pt": "p", "zh": "z"}
PDF_EXTRACTOR_VERSION = "pymupdf-line-fit-v1"
AAC_OPTIONS = ["-c:a", "aac", "-q:a", "2", "-movflags", "+faststart"]

Json = dict[str, object]
Synthesizer = Callable[[Json], np.ndarray]


def canonical_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_value(value: object) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def part_path(target: Path) -> Path:
    return target.with_name(f"{target.name}.part.{os.getpid()}.{uuid.uuid4().hex}")


def atomic_write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = part_path(path)
    try:
        with temporary.open("xb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_json(path: Path, value: object) -> None:
    content = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8") + b"\n"
    atomic_write_bytes(path, content)


def read_json(path: Path) -> Json | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def run_checked(command: list[str], *, stdout: int | None = subprocess.PIPE) -> subprocess.CompletedProcess:
    result = subprocess.run(command, stdout=stdout, stderr=subprocess.PIPE, check=False)
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"command failed ({result.returncode}): {' '.join(command)}\n{detail}")
    return result


def ffmpeg_version() -> str:
    result = run_checked(["ffmpeg", "-version"])
    return result.stdout.decode("utf-8", errors="replace").splitlines()[0]


def parse_chapters(specification: str) -> list[int]:
    values: list[int] = []
    for item in specification.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            start_text, end_text = item.split(":", 1)
            start, end = int(start_text), int(end_text)
            if end < start:
                raise ValueError(f"descending chapter range is invalid: {item}")
            values.extend(range(start, end + 1))
        else:
            values.append(int(item))
    if not values:
        raise ValueError("at least one chapter index is required")
    if len(values) != len(set(values)):
        raise ValueError("chapter selection contains duplicates")
    return values


def parse_chapter_map(path: Path) -> list[Json]:
    """Explicit chapter groups: [{"title": str, "sections": "2:4" | [2, 3, 4]}].

    A PDF has one section per page, so several sections have to become one
    chapter. Titles come from the operator because a page carries none.
    """
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"chapter map must be a non-empty list: {path}")
    groups: list[Json] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"chapter map entries must be objects: {entry!r}")
        specification = entry.get("sections")
        sections = (
            parse_chapters(specification)
            if isinstance(specification, str)
            else [int(value) for value in (specification or [])]
        )
        if not sections:
            raise ValueError(f"chapter map entry selects no sections: {entry!r}")
        title = entry.get("title")
        groups.append({"title": str(title) if title else None, "sections": sections})
    return groups


# Kokoro language codes whose text is English. Everything else needs the
# English-only rewrites switched off: abogen speaks numbers, currency, titles
# and contractions as English words, and its footnote stripper eats the digit
# in units like "m2". espeak-ng already reads numerals in the target language.
ENGLISH_LANGS = frozenset({"a", "b"})
ENGLISH_ONLY_NORMALIZATION = (
    "numbers",
    "currency",
    "titles",
    "footnotes",
    "phoneme_hints",
    "slang",
    "apostrophe",
    "contraction",
)
CHAPTER_WORD = {"e": "Capítulo", "f": "Chapitre", "i": "Capitolo", "p": "Capítulo"}

# Spanish numerals and units, spoken.
#
# Neither abogen nor espeak reads Spanish figures correctly on its own: abogen
# speaks them as English words, and espeak treats "1.635" as "uno punto
# seiscientos…" and "0,75" as two numbers split by a pause. Units fare worse —
# "2 m2" becomes "eme dos" and "0,75 kg/a/d" becomes "kilogramo barra a barra
# de". Technical prose is mostly figures, so both are expanded to words here,
# before any other normalization runs.
#
# Longest key first: "kg/a/d" must win over "kg". A unit is only expanded when
# a number introduces it, so prose words are never touched.
SPANISH_UNITS = [
    ("kg/a/día", "kilos por animal por día"),
    ("kg/a/d", "kilos por animal por día"),
    ("kg MS/kg PV", "kilos de materia seca por kilo de peso vivo"),
    ("kg N/ha", "kilos de nitrógeno por hectárea"),
    ("kg PV/ha", "kilos de peso vivo por hectárea"),
    ("kg PV", "kilos de peso vivo"),
    ("kg MS/d", "kilos de materia seca por día"),
    ("kg MS", "kilos de materia seca"),
    ("kg/ha", "kilos por hectárea"),
    ("kg/d", "kilos por día"),
    ("novillos/ha", "novillos por hectárea"),
    ("animales/ha", "animales por hectárea"),
    ("UG/ha", "unidades ganaderas por hectárea"),
    ("USD/animal", "dólares por animal"),
    ("USD", "dólares"),
    ("% PV", "por ciento del peso vivo"),
    ("% PC", "por ciento de proteína cruda"),
    ("% MS", "por ciento de materia seca"),
    ("% FDN", "por ciento de fibra detergente neutro"),
    ("% FDA", "por ciento de fibra detergente ácido"),
    ("% HR", "por ciento de humedad relativa"),
    ("x/día", "veces por día"),
    ("Mcal", "megacalorías"),
    ("MJ", "megajulios"),
    ("°C", "grados"),
    ("m2", "metros cuadrados"),
    ("m3", "metros cúbicos"),
    ("cm", "centímetros"),
    ("mm", "milímetros"),
    ("kg", "kilos"),
    ("ha", "hectáreas"),
    ("h", "horas"),
    ("g", "gramos"),
    ("%", "por ciento"),
]
SPANISH_UNIT_RX = re.compile(
    r"(\d)\s?(" + "|".join(re.escape(unit) for unit, _ in SPANISH_UNITS) + r")(?![\w/])"
)
SPANISH_UNIT_WORDS = {unit: words for unit, words in SPANISH_UNITS}
# A figure: never part of an identifier such as "T1", "P2O5" or "INIA 1095a".
SPANISH_NUMBER_RX = re.compile(r"(?<![\w,.])(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d+))?(?![\w.])")
# A range or a ratio spoken as "a": "2-4 m", "0,9–5,2", "80:20".
SPANISH_RANGE_RX = re.compile(r"(?<=\d)\s?[–—:-]\s?(?=\d)")
# Abbreviations a Spanish voice would otherwise spell out letter by letter.
SPANISH_ABBREVIATIONS = [
    (re.compile(r"\bp\.\s?ej\.", re.I), "por ejemplo"),
    (re.compile(r"\bvs\.?(?=\s)"), "versus"),
    (re.compile(r"\bmáx\."), "máximo"),
    (re.compile(r"\bmín\."), "mínimo"),
    (re.compile(r"\betc\."), "etcétera"),
]


def spanish_number_words(integer: str, fraction: str | None) -> str:
    from num2words import num2words

    words = num2words(int(integer.replace(".", "")), lang="es")
    if fraction:
        words += " coma " + num2words(int(fraction), lang="es")
    return words


def normalize_spanish(text: str) -> str:
    for pattern, replacement in SPANISH_ABBREVIATIONS:
        text = pattern.sub(replacement, text)
    text = SPANISH_UNIT_RX.sub(lambda m: f"{m.group(1)} {SPANISH_UNIT_WORDS[m.group(2)]}", text)
    text = SPANISH_RANGE_RX.sub(" a ", text)
    return SPANISH_NUMBER_RX.sub(lambda m: spanish_number_words(m.group(1), m.group(2)), text)


# Applied before abogen, per Kokoro language code.
LANGUAGE_PRENORMALIZERS = {"e": normalize_spanish}


def prenormalize(text: str, language: str) -> str:
    handler = LANGUAGE_PRENORMALIZERS.get(language)
    return handler(text) if handler else text


# abogen reads any pair of adjacent numerals as a range, so "10-9" becomes
# "ten to nine" and "2-3-4" becomes "2-three to four". In a book where
# hyphenated numerals are pairs rather than ranges — card ranks, scores — the
# numbers are spoken here, before abogen can see a figure. Opt-in per book:
# "pages 10-20" really is a range.
HYPHENATED_NUMBERS_RX = re.compile(r"(?<![\w.$])\d{1,2}(?:-\d{1,2})+(?![\w.])")


def separate_hyphenated_numbers(text: str) -> str:
    from num2words import num2words

    return HYPHENATED_NUMBERS_RX.sub(
        lambda match: " ".join(num2words(int(part)) for part in match.group(0).split("-")),
        text,
    )


def spoken_title(title: str, language: str = "b") -> str:
    from abogen.kokoro_text_normalization import normalize_roman_numeral_titles

    cleaned = normalize_roman_numeral_titles([str(title or "").strip()])[0]
    match = re.match(r"^\s*(\d+)\s*[:.]\s*(.+)$", cleaned)
    if match:
        word = CHAPTER_WORD.get(language, "Chapter")
        cleaned = f"{word} {match.group(1)}. {match.group(2)}"
    if cleaned and not cleaned.endswith((".", "!", "?")):
        cleaned += "."
    return cleaned


def normalization_settings(language: str = "b") -> Json:
    from abogen.normalization_settings import get_runtime_settings

    settings = {
        key: value
        for key, value in get_runtime_settings().items()
        if key.startswith("normalization_")
    }
    if language in ENGLISH_LANGS:
        return settings
    for key, value in settings.items():
        if isinstance(value, bool) and any(part in key for part in ENGLISH_ONLY_NORMALIZATION):
            settings[key] = False
    return settings


# Kokoro maps one espeak voice per language code ('e' -> 'es', Castilian).
# A book in another dialect needs a different espeak voice: es-419 gives the
# Latin American seseo/yeísmo instead of the peninsular /θ/ and /ʎ/. The
# override is recorded in the engine identity, so it is part of the immutable
# plan and a resume can never silently switch dialect.
def apply_espeak_override(engine: Json) -> None:
    override = engine.get("espeak_language")
    if not override:
        return
    from kokoro import pipeline as kokoro_pipeline

    kokoro_pipeline.LANG_CODES[str(engine["language"])] = str(override)


# abogen 1.3.1 speaks a paragraph twice from an unclosed opening quote to its
# end: the scan for the closing mark appends the remainder and breaks without
# consuming it, so the tail block appends it again. Multi-paragraph quotations
# leave every paragraph but the last unclosed, so whole speeches were doubled.
# Fixed on abogen main (#196) but unreleased; drop this once a release ships it.
# The patch changes normalized text, so it is named in the plan's extraction.
NORMALIZER_PATCHES = ["abogen-196-unclosed-quote"]


def normalize_all_caps_quotes(text: str) -> str:
    from abogen import kokoro_text_normalization as abogen_normalization

    builder: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        closing = abogen_normalization._QUOTE_PAIRS.get(char)
        if not closing:
            builder.append(char)
            index += 1
            continue
        cursor = text.find(closing, index + 1)
        if cursor < 0:
            break
        body = text[index + 1 : cursor]
        if abogen_normalization._should_normalize_caps_segment(body):
            builder.append(char + abogen_normalization._normalize_caps_segment(body) + closing)
        else:
            builder.append(text[index : cursor + 1])
        index = cursor + 1
    builder.append(text[index:])
    return "".join(builder)


def normalize_text(text: str, settings: Json) -> str:
    from abogen import kokoro_text_normalization as abogen_normalization

    abogen_normalization._normalize_all_caps_quotes = normalize_all_caps_quotes
    return abogen_normalization.normalize_for_pipeline(text, settings=settings)


def kokoro_identity(
    repo_id: str,
    voice: str,
    language: str,
    speed: float,
    device: str,
    espeak_language: str | None = None,
) -> Json:
    from huggingface_hub import hf_hub_download
    from kokoro.model import KModel

    if repo_id not in KModel.MODEL_NAMES:
        raise ValueError(f"unsupported Kokoro repository: {repo_id}")
    model_path = Path(hf_hub_download(repo_id=repo_id, filename=KModel.MODEL_NAMES[repo_id]))
    revision = model_path.parent.name
    config_path = Path(hf_hub_download(repo_id=repo_id, filename="config.json", revision=revision))
    voice_path = Path(hf_hub_download(repo_id=repo_id, filename=f"voices/{voice}.pt", revision=revision))
    identity: Json = {
        "name": "kokoro",
        "repo_id": repo_id,
        "revision": revision,
        "model_sha256": sha256_file(model_path),
        "config_sha256": sha256_file(config_path),
        "voice": voice,
        "voice_sha256": sha256_file(voice_path),
        "language": language,
        "speed": speed,
        "device": device,
        "dtype": "float32",
        "packages": {
            "kokoro": package_version("kokoro"),
            "torch": package_version("torch"),
            "misaki": package_version("misaki"),
        },
    }
    if espeak_language:
        identity["espeak_language"] = espeak_language
    return identity


def elevenlabs_identity(model_id: str, voice: str, language: str, speed: float) -> Json:
    """Everything that shapes ElevenLabs audio; the API key is deliberately absent."""
    low, high = ELEVENLABS_SPEED_RANGE
    if not low <= speed <= high:
        raise ValueError(f"ElevenLabs --speed must be within {low}-{high}, got {speed}")
    return {
        "name": "elevenlabs",
        "model_id": model_id,
        "voice": voice,
        # Selects text normalization and the spoken chapter word, as for Kokoro.
        "language": language,
        "speed": speed,
        "output_format": ELEVENLABS_OUTPUT_FORMAT,
        "seed": ELEVENLABS_SEED,
    }


def extract_cover(parser: object) -> tuple[Json | None, bytes | None]:
    import ebooklib

    candidates = [item for item in parser.book.get_items() if item.get_type() == ebooklib.ITEM_COVER]
    if not candidates:
        candidates = [
            item
            for item in parser.book.get_items()
            if item.get_type() == ebooklib.ITEM_IMAGE and "cover" in item.get_name().lower()
        ]
    if not candidates:
        return None, None
    item = candidates[0]
    content = bytes(item.get_content())
    suffix = Path(item.get_name()).suffix.lower() or ".jpg"
    return {
        "href": item.get_name(),
        "extension": suffix,
        "media_type": item.media_type,
        "sha256": hashlib.sha256(content).hexdigest(),
        "byte_size": len(content),
    }, content


def unit_address(chapter_index: int, role: str, paragraph_index: int | None, segment_index: int) -> str:
    if role == "title":
        return f"ch{chapter_index:04d}/title/s{segment_index:04d}"
    return f"ch{chapter_index:04d}/p{paragraph_index:04d}/s{segment_index:04d}"


def freeze_units(
    quiet_pipeline: object,
    normalized: str,
    chapter_index: int,
    role: str,
    paragraph_index: int | None,
    engine: Json,
) -> list[Json]:
    frozen: list[Json] = []
    for segment_index, result in enumerate(quiet_pipeline(normalized, split_pattern=r"\n+")):
        phonemes = str(result.phonemes or "")
        if not phonemes:
            continue
        address = unit_address(chapter_index, role, paragraph_index, segment_index)
        dependency = {
            "schema_version": UNIT_SCHEMA_VERSION,
            "engine": engine,
            "role": role,
            "text": str(result.graphemes),
            "phonemes": phonemes,
            "sample_rate": SAMPLE_RATE,
        }
        frozen.append(
            {
                "address": address,
                "role": role,
                "paragraph_index": paragraph_index,
                "segment_index": segment_index,
                "text": str(result.graphemes),
                "phonemes": phonemes,
                "dependency_sha256": sha256_value(dependency),
            }
        )
    return frozen


# A sentence ends at terminal punctuation, any closing quotes or brackets, and
# whitespace.
SENTENCE_BREAK_RX = re.compile("[.!?\u2026]+[\"')\\]\u2019\u201d]*\\s+")


def split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    start = 0
    for match in SENTENCE_BREAK_RX.finditer(text):
        sentences.append(text[start : match.end()].strip())
        start = match.end()
    sentences.append(text[start:].strip())
    return [sentence for sentence in sentences if sentence]


def split_words(text: str, limit: int) -> list[str]:
    """An over-long sentence, cut between words; a word over the limit is cut hard."""
    pieces: list[str] = []
    current = ""
    for word in text.split():
        while len(word) > limit:
            if current:
                pieces.append(current)
                current = ""
            pieces.append(word[:limit])
            word = word[limit:]
        candidate = f"{current} {word}" if current else word
        if len(candidate) <= limit:
            current = candidate
        else:
            pieces.append(current)
            current = word
    if current:
        pieces.append(current)
    return pieces


def pack_sentences(text: str, limit: int) -> list[str]:
    """Whole sentences packed greedily into segments of at most limit characters."""
    pieces: list[str] = []
    for sentence in split_sentences(text):
        pieces.extend([sentence] if len(sentence) <= limit else split_words(sentence, limit))
    segments: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current} {piece}" if current else piece
        if len(candidate) <= limit:
            current = candidate
        else:
            segments.append(current)
            current = piece
    if current:
        segments.append(current)
    return segments


def freeze_text_units(
    normalized: str,
    chapter_index: int,
    role: str,
    paragraph_index: int | None,
    engine: Json,
) -> list[Json]:
    """Text units for an engine that reads text, with in-paragraph context.

    The neighbouring segments of the same paragraph go with each request so the
    delivery carries across a split; they shape the audio, so they are part of
    the dependency. A segment with nothing to pronounce is dropped, as Kokoro
    drops a segment without phonemes.
    """
    segments = [
        segment
        for line in re.split(r"\n+", normalized)
        for segment in pack_sentences(line.strip(), ELEVENLABS_MAX_UNIT_CHARACTERS)
        if any(character.isalnum() for character in segment)
    ]
    frozen: list[Json] = []
    for segment_index, text in enumerate(segments):
        previous_text = segments[segment_index - 1] if segment_index else None
        next_text = segments[segment_index + 1] if segment_index + 1 < len(segments) else None
        dependency = {
            "schema_version": UNIT_SCHEMA_VERSION,
            "engine": engine,
            "role": role,
            "text": text,
            "previous_text": previous_text,
            "next_text": next_text,
            "sample_rate": SAMPLE_RATE,
        }
        frozen.append(
            {
                "address": unit_address(chapter_index, role, paragraph_index, segment_index),
                "role": role,
                "paragraph_index": paragraph_index,
                "segment_index": segment_index,
                "text": text,
                "previous_text": previous_text,
                "next_text": next_text,
                "dependency_sha256": sha256_value(dependency),
            }
        )
    return frozen


# A PDF carries no paragraph markup. PyMuPDF returns one record per rendered
# line, and body text here has no indentation and no blank line between
# paragraphs, so three signals delimit a paragraph: the following line starts
# a new text block, extra leading precedes it, or the ragged right edge shows
# that its first word would still have fitted on the current line. A line that
# is nothing but a numeral is a page footer, and dot runs are index leaders.
PDF_FOOTER_RX = re.compile(r"^\d+$")
PDF_SENTENCE_END_RX = re.compile("[.!?][\"')\u2019\u201d]*$")
DOT_LEADER_RX = re.compile(r"\.{3,}")
# The suit glyphs in this book have no Unicode mapping, so every extractor
# emits a placeholder: "A? K?" is really "A<diamond> K<diamond>". The suit is
# unrecoverable, and a placeholder read aloud ("A question mark") is worse than
# no suit at all, so a placeholder glued to a card rank is dropped.
PDF_SUIT_MARKER_RX = re.compile("(?<![\\w-])(10|[2-9AKQJ])[?\u2122\u00ae\u00b4\u00a9\u00a2]")
PDF_WORD_GAP_POINTS = 4.0
PDF_LEADING_SLACK_POINTS = 3.0
PDF_PAGE_BREAK_SLACK_POINTS = 20.0


def join_wrapped(lines: list[str]) -> str:
    """One paragraph out of hard-wrapped lines."""
    joined = ""
    for line in lines:
        piece = str(line).strip()
        if not piece:
            continue
        if not joined:
            joined = piece
        elif joined.endswith("-") and (piece[:1].islower() or piece[:1].isdigit()):
            joined = joined[:-1] + piece
        else:
            joined = f"{joined} {piece}"
    return PDF_SUIT_MARKER_RX.sub(r"\1", DOT_LEADER_RX.sub(". ", joined)).strip()


def pdf_page_lines(page: object) -> list[Json]:
    """Body lines of one page, in reading order, footers dropped."""
    words: dict[tuple[int, int], list[tuple[float, float, str]]] = {}
    spans: dict[tuple[int, int], tuple[float, float]] = {}
    for x0, y0, x1, y1, word, block_number, line_number, _word_number in page.get_text("words"):
        key = (int(block_number), int(line_number))
        words.setdefault(key, []).append((float(x0), float(x1), str(word)))
        top, bottom = spans.get(key, (float(y0), float(y1)))
        spans[key] = (min(top, float(y0)), max(bottom, float(y1)))
    lines: list[Json] = []
    for key in sorted(words, key=lambda key: (round(spans[key][0], 1), min(word[0] for word in words[key]))):
        ordered = sorted(words[key], key=lambda word: word[0])
        text = " ".join(word for _x0, _x1, word in ordered)
        if PDF_FOOTER_RX.match(text.strip()):
            continue
        lines.append(
            {
                "text": text,
                "block": key[0],
                "top": spans[key][0],
                "bottom": spans[key][1],
                "right_edge": max(x1 for _x0, x1, _word in ordered),
                "first_word_width": ordered[0][1] - ordered[0][0],
            }
        )
    return lines


def pdf_page_paragraphs(page: object) -> tuple[list[str], bool]:
    """Paragraphs on one page, and whether the last of them ends on it."""
    lines = pdf_page_lines(page)
    if not lines:
        return [], True
    right_margin = max(float(line["right_edge"]) for line in lines)
    paragraphs: list[str] = []
    pending: list[str] = []
    for position, line in enumerate(lines):
        pending.append(str(line["text"]))
        if position + 1 == len(lines):
            continue
        following = lines[position + 1]
        breaks = (
            following["block"] != line["block"]
            or float(following["top"]) - float(line["bottom"]) > PDF_LEADING_SLACK_POINTS
            or float(line["right_edge"]) + PDF_WORD_GAP_POINTS + float(following["first_word_width"])
            <= right_margin
        )
        # A paragraph never ends mid-sentence in front of a lowercase word, so
        # a block or fit signal there is layout noise, not a paragraph break.
        continuation = (
            PDF_SENTENCE_END_RX.search(str(line["text"]).rstrip()) is None
            and str(following["text"])[:1].islower()
        )
        if breaks and not continuation:
            paragraphs.append(join_wrapped(pending))
            pending = []
    tail = join_wrapped(pending)
    paragraphs.append(tail)
    ends_paragraph = (
        float(lines[-1]["right_edge"]) + PDF_PAGE_BREAK_SLACK_POINTS <= right_margin
        and PDF_SENTENCE_END_RX.search(tail) is not None
    )
    return [paragraph for paragraph in paragraphs if paragraph], ends_paragraph


def pdf_source(path: Path) -> Json:
    """One section per page, with the paragraph structure recovered."""
    import pymupdf

    document = pymupdf.open(path)
    try:
        sections: list[Json] = []
        for number in range(document.page_count):
            paragraphs, ends_paragraph = pdf_page_paragraphs(document[number])
            sections.append(
                {
                    "href": f"page_{number + 1}",
                    "title": f"Page {number + 1}",
                    "paragraphs": paragraphs,
                    "ends_paragraph": ends_paragraph,
                    "text": "\n\n".join(paragraphs),
                }
            )
        metadata = dict(document.metadata or {})
    finally:
        document.close()
    return {
        "sections": sections,
        "metadata": {
            "title": str(metadata.get("title") or ""),
            "author": str(metadata.get("author") or ""),
            "language": "",
        },
        "cover": None,
        "cover_bytes": None,
        "extraction": {
            "parser": "audiobook.pdf_source",
            "pdf_extractor": PDF_EXTRACTOR_VERSION,
            "word_gap_points": PDF_WORD_GAP_POINTS,
            "page_break_slack_points": PDF_PAGE_BREAK_SLACK_POINTS,
            "packages": {
                "abogen": package_version("abogen"),
                "PyMuPDF": package_version("PyMuPDF"),
                "numpy": package_version("numpy"),
                "spacy": package_version("spacy"),
                "spacy_model": package_version(os.environ.get("ABOGEN_SPACY_MODEL", "en_core_web_sm")),
            },
        },
    }


# abogen ends a paragraph only after <p> and <div>, and its text cleaner joins
# single newlines with a space whatever process_content is told (the value
# comes from abogen's own config), so a heading ran straight into the sentence
# after it: "Chapter 1: A Brief Childhood Dónde estará…". A blank line at the
# end of every heading makes it a paragraph of its own; it goes inside the
# element because the parser drops whitespace-only text between elements.
EPUB_HEADING_END_RX = re.compile(r"(</h[1-6]\s*>)", re.IGNORECASE)
# A paragraph in another language (<p lang="es">) is read by the voice that
# --paragraph-voice maps to that language. abogen flattens the markup, so the
# language travels through extraction as a private-use marker at the start of
# the paragraph text; build_plan strips it again.
EPUB_LANG_PARAGRAPH_RX = re.compile(
    r"(<p\b[^>]*?\blang=[\"']([A-Za-z]{2,3})(?:-[A-Za-z0-9]+)*[\"'][^>]*>)", re.IGNORECASE
)
PARAGRAPH_LANG_MARK_RX = re.compile("\ue000([a-z]{2,3})\ue001")


def epub_source(path: Path) -> Json:
    """One section per EPUB document, text and paragraphs taken from markup."""
    import ebooklib
    from abogen.book_parser import get_book_parser
    from abogen.utils import load_config

    replace_single_newlines = bool(load_config().get("replace_single_newlines", True))
    parser = get_book_parser(str(path))
    for item in parser.book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        markup = item.get_content().decode("utf-8", errors="ignore")
        markup = EPUB_HEADING_END_RX.sub("\n\n\\1", markup)
        markup = EPUB_LANG_PARAGRAPH_RX.sub(
            lambda match: f"{match.group(1)}\ue000{match.group(2).lower()}\ue001", markup
        )
        item.set_content(markup.encode("utf-8"))
    parser.process_content(replace_single_newlines=replace_single_newlines)
    cover, cover_bytes = extract_cover(parser)
    metadata = parser.get_metadata() or {}
    sections: list[Json] = [
        {
            "href": href,
            "title": str(title or ""),
            "paragraphs": None,
            "ends_paragraph": True,
            "text": str(parser.content_texts.get(href) or ""),
        }
        for href, title in parser.get_chapters()
    ]
    return {
        "sections": sections,
        "metadata": {
            "title": str(metadata.get("title") or ""),
            "author": str(metadata.get("author") or metadata.get("creator") or ""),
            "language": str(metadata.get("language") or ""),
        },
        "cover": cover,
        "cover_bytes": cover_bytes,
        "extraction": {
            "parser": "abogen.book_parser.EpubParser",
            "replace_single_newlines": replace_single_newlines,
            "heading_paragraphs": True,
            "packages": {
                "abogen": package_version("abogen"),
                "EbookLib": package_version("EbookLib"),
                "numpy": package_version("numpy"),
                "spacy": package_version("spacy"),
                "spacy_model": package_version(os.environ.get("ABOGEN_SPACY_MODEL", "en_core_web_sm")),
            },
        },
    }


def load_source(path: Path) -> Json:
    if not path.is_file():
        raise FileNotFoundError(path)
    return pdf_source(path) if path.suffix.lower() == ".pdf" else epub_source(path)


def chapter_text(sections: list[Json], indices: list[int]) -> str:
    """One chapter's text, rejoining paragraphs that run across a page break."""
    if all(sections[index].get("paragraphs") is None for index in indices):
        return "\n\n".join(str(sections[index]["text"]) for index in indices)
    paragraphs: list[str] = []
    continued = False
    for index in indices:
        section = sections[index]
        page = [str(paragraph) for paragraph in (section["paragraphs"] or [])]
        if not page:
            continue
        if continued and paragraphs:
            paragraphs[-1] = join_wrapped([paragraphs[-1], page.pop(0)])
        paragraphs.extend(page)
        continued = not bool(section["ends_paragraph"])
    return "\n\n".join(paragraphs)


def build_plan(
    source_path: Path,
    groups: list[Json],
    engine: Json,
    *,
    include_spoken_titles: bool,
    hyphenated_numbers: str = "range",
    title: str | None = None,
    author: str | None = None,
    paragraph_voices: dict[str, Json] | None = None,
) -> tuple[Json, bytes | None]:
    from abogen.chunking import chunk_text
    from abogen.utils import calculate_text_length

    kokoro_engine = engine["name"] == "kokoro"
    if kokoro_engine:
        from kokoro import KPipeline

    source_path = source_path.resolve()
    source = load_source(source_path)
    sections = list(source["sections"])
    requested = sorted({int(index) for group in groups for index in list(group["sections"])})
    missing = [index for index in requested if not 0 <= index < len(sections)]
    if missing:
        raise ValueError(f"section indices do not exist: {missing}; source has {len(sections)} sections")

    metadata = dict(source["metadata"])
    language = str(engine["language"])
    if kokoro_engine:
        apply_espeak_override(engine)
    effective_normalization = normalization_settings(language)

    def prepare(text: str, voice_engine: Json) -> str:
        prepared = prenormalize(text, str(voice_engine["language"]))
        if hyphenated_numbers == "separate" and voice_engine is engine:
            return separate_hyphenated_numbers(prepared)
        return prepared

    quiet = KPipeline(lang_code=language, repo_id=str(engine["repo_id"]), model=False) if kokoro_engine else None
    # Kokoro keeps one espeak voice per language code, so a paragraph voice
    # may share the narrator's language only with the same espeak override.
    paragraph_voices = dict(paragraph_voices or {})
    espeak_by_language: dict[str, object] = {language: engine.get("espeak_language")}
    voices: dict[str, tuple[Json, object, Json]] = {}
    for tag, voice_engine in sorted(paragraph_voices.items()):
        voice_language = str(voice_engine["language"])
        voice_quiet = None
        if kokoro_engine:
            espeak = voice_engine.get("espeak_language")
            if espeak_by_language.setdefault(voice_language, espeak) != espeak:
                raise ValueError(
                    f"paragraph voice '{tag}' needs another espeak voice for Kokoro language '{voice_language}'"
                )
            apply_espeak_override(voice_engine)
            voice_quiet = KPipeline(lang_code=voice_language, repo_id=str(voice_engine["repo_id"]), model=False)
        voices[tag] = (voice_engine, voice_quiet, normalization_settings(voice_language))

    def segment(
        normalized: str,
        chapter_index: int,
        role: str,
        paragraph_index: int | None,
        voice_engine: Json,
        voice_quiet: object,
    ) -> list[Json]:
        if kokoro_engine:
            return freeze_units(voice_quiet, normalized, chapter_index, role, paragraph_index, voice_engine)
        return freeze_text_units(normalized, chapter_index, role, paragraph_index, voice_engine)

    chapters: list[Json] = []
    units: list[Json] = []

    for group in groups:
        indices = [int(index) for index in list(group["sections"])]
        index = indices[0]
        section = sections[index]
        chapter_title = str(group["title"] or section["title"] or f"Chapter {index}")
        marked = chapter_text(sections, indices)
        extracted = PARAGRAPH_LANG_MARK_RX.sub("", marked)
        paragraph_chunks = chunk_text(
            chapter_index=index,
            chapter_title=chapter_title,
            text=marked,
            level="paragraph",
            chunk_prefix=f"{index:04d}",
        )
        events: list[Json] = []
        paragraph_records: list[Json] = []

        if include_spoken_titles:
            spoken = prepare(spoken_title(chapter_title, language), engine)
            normalized_title = normalize_text(spoken, effective_normalization)
            title_units = segment(normalized_title, index, "title", None, engine, quiet)
            units.extend(title_units)
            for position, unit in enumerate(title_units):
                events.append(
                    {
                        "unit_sha256": unit["dependency_sha256"],
                        "gap_frames_after": TITLE_GAP_FRAMES if position == len(title_units) - 1 else 0,
                    }
                )
        else:
            normalized_title = None

        for paragraph_index, chunk in enumerate(paragraph_chunks):
            raw = str(chunk.get("text") or "").strip()
            tags = PARAGRAPH_LANG_MARK_RX.findall(raw)
            if tags and (len(set(tags)) > 1 or not raw.startswith("\ue000")):
                raise ValueError(f"chapter {index} paragraph {paragraph_index} mixes languages: {raw[:80]!r}")
            raw = PARAGRAPH_LANG_MARK_RX.sub("", raw).strip()
            if not raw:
                continue
            voice_engine, voice_quiet, voice_normalization = voices.get(
                tags[0] if tags else "", (engine, quiet, effective_normalization)
            )
            normalized = normalize_text(prepare(raw, voice_engine), voice_normalization)
            paragraph_units = segment(normalized, index, "body", paragraph_index, voice_engine, voice_quiet)
            record: Json = {
                "index": paragraph_index,
                "raw_text": raw,
                "normalized_text": normalized,
                "unit_sha256s": [str(unit["dependency_sha256"]) for unit in paragraph_units],
            }
            if voice_engine is not engine:
                record["voice"] = str(voice_engine["voice"])
                for unit in paragraph_units:
                    unit["voice"] = str(voice_engine["voice"])
            units.extend(paragraph_units)
            paragraph_records.append(record)
            for position, unit in enumerate(paragraph_units):
                events.append(
                    {
                        "unit_sha256": unit["dependency_sha256"],
                        "gap_frames_after": PARAGRAPH_GAP_FRAMES if position == len(paragraph_units) - 1 else 0,
                    }
                )

        if not events:
            raise ValueError(f"selected chapter {index} produced no synthesis units")
        chapters.append(
            {
                "index": index,
                "href": str(section["href"]),
                "sections": indices,
                "title": chapter_title,
                "extracted_text": extracted,
                "character_count": calculate_text_length(extracted),
                "spoken_title_text": normalized_title,
                "paragraphs": paragraph_records,
                "assembly": events,
            }
        )

    plan_core: Json = {
        "schema_version": PLAN_SCHEMA_VERSION,
        "source": {"sha256": sha256_file(source_path), "byte_size": source_path.stat().st_size},
        "book": {
            "title": str(title or metadata.get("title") or source_path.stem),
            "author": str(author or metadata.get("author") or "Unknown Author"),
            "language": str(metadata.get("language") or ""),
            "cover": source["cover"],
        },
        "selection": [chapter["index"] for chapter in chapters],
        "extraction": {
            **dict(source["extraction"]),
            "normalizer": "abogen.kokoro_text_normalization.normalize_for_pipeline",
            "normalizer_patches": NORMALIZER_PATCHES,
            "normalization_settings": effective_normalization,
            "spacy_model": os.environ.get("ABOGEN_SPACY_MODEL", "en_core_web_sm"),
            "segmenter": SEGMENTER_VERSION if kokoro_engine else ELEVENLABS_SEGMENTER_VERSION,
            "split_pattern": "\\n+",
            **({} if kokoro_engine else {"max_unit_characters": ELEVENLABS_MAX_UNIT_CHARACTERS}),
            "hyphenated_numbers": hyphenated_numbers,
            **(
                {"prenormalizer": f"audiobook.{LANGUAGE_PRENORMALIZERS[language].__name__}"}
                if language in LANGUAGE_PRENORMALIZERS
                else {}
            ),
        },
        "synthesis": engine,
        **({"paragraph_voices": paragraph_voices} if paragraph_voices else {}),
        "sample_rate": SAMPLE_RATE,
        "spoken_titles": include_spoken_titles,
        "title_gap_frames": TITLE_GAP_FRAMES,
        "paragraph_gap_frames": PARAGRAPH_GAP_FRAMES,
        "chapters": chapters,
        "units": units,
    }
    plan_sha256 = sha256_value(plan_core)
    plan = dict(plan_core)
    plan["plan_sha256"] = plan_sha256
    return plan, source["cover_bytes"]


def ensure_plan(runs_dir: Path, plan: Json, cover_bytes: bytes | None) -> Path:
    plan_sha256 = str(plan["plan_sha256"])
    run_dir = runs_dir / plan_sha256
    run_dir.mkdir(parents=True, exist_ok=True)
    plan_path = run_dir / "plan.json"
    existing = read_json(plan_path) if plan_path.exists() else None
    if existing is None:
        atomic_write_json(plan_path, plan)
    elif canonical_bytes(existing) != canonical_bytes(plan):
        raise RuntimeError(f"immutable plan mismatch in {run_dir}")

    cover = plan["book"].get("cover")
    if cover and cover_bytes is not None:
        cover_path = run_dir / "assembly" / f"cover{cover['extension']}"
        if not cover_path.exists() or sha256_file(cover_path) != cover["sha256"]:
            atomic_write_bytes(cover_path, cover_bytes)
    return run_dir


@contextlib.contextmanager
def run_lock(run_dir: Path) -> Iterator[None]:
    lock_path = run_dir / ".lock"
    with lock_path.open("a+b") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another renderer is using {run_dir}") from error
        yield


def remove_orphan_parts(run_dir: Path) -> None:
    for path in run_dir.rglob("*.part.*"):
        if path.is_file():
            path.unlink()


def unit_paths(run_dir: Path, unit: Json) -> tuple[Path, Path]:
    base = run_dir / "units" / f"{unit['address']}-{unit['dependency_sha256']}"
    return Path(f"{base}.f32.wav"), Path(f"{base}.complete.json")


def validate_riff_sizes(path: Path) -> None:
    size = path.stat().st_size
    with path.open("rb") as handle:
        header = handle.read(12)
        if len(header) != 12 or header[:4] != b"RIFF" or header[8:] != b"WAVE":
            raise ValueError(f"invalid RIFF/WAVE header: {path}")
        declared = int.from_bytes(header[4:8], "little") + 8
        if declared != size:
            raise ValueError(f"RIFF size mismatch: declared {declared}, actual {size}")
        offset = 12
        while offset < size:
            chunk_header = handle.read(8)
            if len(chunk_header) != 8:
                raise ValueError(f"truncated RIFF chunk header: {path}")
            chunk_size = int.from_bytes(chunk_header[4:8], "little")
            handle.seek(chunk_size + (chunk_size & 1), os.SEEK_CUR)
            offset += 8 + chunk_size + (chunk_size & 1)
        if offset != size:
            raise ValueError(f"RIFF chunks exceed file size: {path}")


def validate_float_wav(path: Path, *, expected_sha256: str | None = None) -> Json:
    if not path.is_file():
        raise ValueError(f"missing WAV: {path}")
    validate_riff_sizes(path)
    info = sf.info(str(path))
    if info.format != "WAV" or info.subtype != "FLOAT":
        raise ValueError(f"expected float WAV, got {info.format}/{info.subtype}: {path}")
    if info.samplerate != SAMPLE_RATE or info.channels != 1 or info.frames <= 0:
        raise ValueError(
            f"invalid media properties sr={info.samplerate} channels={info.channels} frames={info.frames}: {path}"
        )
    counted = 0
    with sf.SoundFile(str(path), "r") as handle:
        for block in handle.blocks(blocksize=65_536, dtype="float32", always_2d=True):
            if not np.isfinite(block).all():
                raise ValueError(f"non-finite sample in {path}")
            counted += len(block)
    if counted != info.frames:
        raise ValueError(f"decoded frame mismatch {counted} != {info.frames}: {path}")
    run_checked(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-f", "null", "-"])
    artifact_sha256 = sha256_file(path)
    if expected_sha256 is not None and artifact_sha256 != expected_sha256:
        raise ValueError(f"artifact hash mismatch: {path}")
    return {
        "artifact_sha256": artifact_sha256,
        "byte_size": path.stat().st_size,
        "frames": info.frames,
        "duration_seconds": info.frames / SAMPLE_RATE,
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "subtype": info.subtype,
    }


def committed_wav(path: Path, marker_path: Path, dependency_sha256: str) -> Json | None:
    marker = read_json(marker_path)
    if not marker or marker.get("dependency_sha256") != dependency_sha256:
        return None
    try:
        media = validate_float_wav(path, expected_sha256=str(marker["artifact_sha256"]))
    except (KeyError, OSError, RuntimeError, ValueError):
        return None
    if int(marker.get("frames", -1)) != int(media["frames"]):
        return None
    return marker
def cache_paths(run_dir: Path, dependency_sha256: str) -> tuple[Path, Path, Path]:
    directory = run_dir.parent / "_unit-cache" / dependency_sha256[:2]
    base = directory / dependency_sha256
    return (
        Path(f"{base}.f32.wav"),
        Path(f"{base}.complete.json"),
        Path(f"{base}.lock"),
    )


def copy_committed_wav(
    source_path: Path,
    source_marker: Json,
    target_path: Path,
    target_marker_path: Path,
    dependency_sha256: str,
    extra_marker: Json | None = None,
) -> Json:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = part_path(target_path)
    try:
        try:
            os.link(source_path, temporary)
        except OSError:
            with source_path.open("rb") as source, temporary.open("xb") as destination:
                shutil.copyfileobj(source, destination, length=1024 * 1024)
                destination.flush()
                os.fsync(destination.fileno())
        media = validate_float_wav(
            temporary,
            expected_sha256=str(source_marker["artifact_sha256"]),
        )
        os.replace(temporary, target_path)
        fsync_directory(target_path.parent)
        marker = {
            "schema_version": MARKER_SCHEMA_VERSION,
            "dependency_sha256": dependency_sha256,
            **media,
        }
        if extra_marker:
            marker.update(extra_marker)
        atomic_write_json(target_marker_path, marker)
        return marker
    finally:
        temporary.unlink(missing_ok=True)


def restore_cached_unit(run_dir: Path, unit: Json, audio_path: Path, marker_path: Path) -> Json | None:
    dependency_sha256 = str(unit["dependency_sha256"])
    cache_path, cache_marker_path, lock_path = cache_paths(run_dir, dependency_sha256)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        cached = committed_wav(cache_path, cache_marker_path, dependency_sha256)
        if cached is None:
            return None
        return copy_committed_wav(
            cache_path,
            cached,
            audio_path,
            marker_path,
            dependency_sha256,
            {"unit_address": unit["address"]},
        )


def cache_committed_unit(run_dir: Path, unit: Json, audio_path: Path, marker: Json) -> None:
    dependency_sha256 = str(unit["dependency_sha256"])
    cache_path, cache_marker_path, lock_path = cache_paths(run_dir, dependency_sha256)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if committed_wav(cache_path, cache_marker_path, dependency_sha256) is not None:
            return
        copy_committed_wav(
            audio_path,
            marker,
            cache_path,
            cache_marker_path,
            dependency_sha256,
        )




def commit_float_wav(
    path: Path,
    marker_path: Path,
    dependency_sha256: str,
    writer: Callable[[Path], None],
    extra_marker: Json | None = None,
) -> Json:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = part_path(path)
    try:
        writer(temporary)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        media = validate_float_wav(temporary)
        os.replace(temporary, path)
        fsync_directory(path.parent)
        marker: Json = {
            "schema_version": MARKER_SCHEMA_VERSION,
            "dependency_sha256": dependency_sha256,
            **media,
        }
        if extra_marker:
            marker.update(extra_marker)
        atomic_write_json(marker_path, marker)
        return marker
    finally:
        temporary.unlink(missing_ok=True)


def write_samples(path: Path, samples: np.ndarray) -> None:
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        raise ValueError("synthesizer returned empty audio")
    if not np.isfinite(audio).all():
        raise ValueError("synthesizer returned non-finite audio")
    sf.write(str(path), audio, SAMPLE_RATE, format="WAV", subtype="FLOAT")


def record_attempt(run_dir: Path, unit: Json, attempt_number: int, error: Exception) -> None:
    name = str(unit["address"]).replace("/", "-")
    path = run_dir / "attempts" / f"{name}-attempt-{attempt_number}.json"
    record = {
        "schema_version": MARKER_SCHEMA_VERSION,
        "unit_address": unit["address"],
        "dependency_sha256": unit["dependency_sha256"],
        "attempt": attempt_number,
        "error_type": type(error).__name__,
        "error": str(error),
    }
    atomic_write_json(path, record)


def prior_attempts(run_dir: Path, unit: Json) -> int:
    name = str(unit["address"]).replace("/", "-")
    return len(list((run_dir / "attempts").glob(f"{name}-attempt-*.json"))) if (run_dir / "attempts").exists() else 0


def render_units(plan: Json, run_dir: Path, synthesize: Synthesizer, *, max_attempts: int = 3) -> dict[str, Json]:
    states: dict[str, Json] = {}
    units = list(plan["units"])
    for ordinal, unit_value in enumerate(units, start=1):
        unit = dict(unit_value)
        dependency_sha256 = str(unit["dependency_sha256"])
        audio_path, marker_path = unit_paths(run_dir, unit)
        marker = committed_wav(audio_path, marker_path, dependency_sha256)
        if marker is not None:
            print(f"REUSE unit {ordinal}/{len(units)} {unit['address']}")
            states[dependency_sha256] = marker
            continue
        try:
            marker = restore_cached_unit(run_dir, unit, audio_path, marker_path)
        except (OSError, RuntimeError, ValueError) as error:
            print(f"WARNING: unit cache import failed for {unit['address']}: {error}", file=sys.stderr)
            marker = None
        if marker is not None:
            print(f"IMPORT unit {ordinal}/{len(units)} {unit['address']}")
            states[dependency_sha256] = marker
            continue

        failures = prior_attempts(run_dir, unit)
        while failures < max_attempts:
            try:
                print(f"SYNTH unit {ordinal}/{len(units)} {unit['address']}")
                samples = synthesize(unit)
                marker = commit_float_wav(
                    audio_path,
                    marker_path,
                    dependency_sha256,
                    lambda path, value=samples: write_samples(path, value),
                    {"unit_address": unit["address"]},
                )
                states[dependency_sha256] = marker
                break
            except Exception as error:
                failures += 1
                record_attempt(run_dir, unit, failures, error)
                if failures >= max_attempts:
                    raise RuntimeError(
                        f"unit {unit['address']} failed {failures}/{max_attempts} attempts: {error}"
                    ) from error
                print(f"RETRY unit {unit['address']} after {type(error).__name__}: {error}", file=sys.stderr)
        else:
            raise RuntimeError(f"unit {unit['address']} exhausted {max_attempts} attempts")
        try:
            cache_committed_unit(run_dir, unit, audio_path, marker)
        except (OSError, RuntimeError, ValueError) as error:
            print(f"WARNING: unit cache update failed for {unit['address']}: {error}", file=sys.stderr)
    return states


def assemble_chapters(plan: Json, run_dir: Path, unit_states: dict[str, Json]) -> list[Json]:
    chapter_states: list[Json] = []
    units_by_hash = {str(unit["dependency_sha256"]): dict(unit) for unit in plan["units"]}
    zero_block = np.zeros(65_536, dtype=np.float32)

    for chapter_value in plan["chapters"]:
        chapter = dict(chapter_value)
        resolved_events: list[Json] = []
        expected_frames = 0
        for event_value in chapter["assembly"]:
            event = dict(event_value)
            dependency_sha256 = str(event["unit_sha256"])
            marker = unit_states[dependency_sha256]
            frames = int(marker["frames"])
            gap_frames = int(event["gap_frames_after"])
            resolved_events.append(
                {
                    "unit_sha256": dependency_sha256,
                    "unit_frames": frames,
                    "gap_frames_after": gap_frames,
                }
            )
            expected_frames += frames + gap_frames

        dependency = {
            "schema_version": MARKER_SCHEMA_VERSION,
            "chapter_index": chapter["index"],
            "title": chapter["title"],
            "sample_rate": SAMPLE_RATE,
            "channels": 1,
            "subtype": "FLOAT",
            "spoken_titles": plan["spoken_titles"],
            "events": resolved_events,
        }
        dependency_sha256 = sha256_value(dependency)
        base = run_dir / "chapters" / f"ch{int(chapter['index']):04d}-{dependency_sha256}"
        audio_path = Path(f"{base}.f32.wav")
        marker_path = Path(f"{base}.complete.json")
        marker = committed_wav(audio_path, marker_path, dependency_sha256)
        if marker is not None and marker.get("title") == chapter["title"] and int(marker["frames"]) == expected_frames:
            print(f"REUSE chapter {chapter['index']} {chapter['title']}")
        else:
            print(f"ASSEMBLE chapter {chapter['index']} {chapter['title']}")

            def writer(target: Path) -> None:
                with sf.SoundFile(str(target), "w", SAMPLE_RATE, 1, format="WAV", subtype="FLOAT") as output:
                    for event in resolved_events:
                        unit = units_by_hash[str(event["unit_sha256"])]
                        unit_path, _ = unit_paths(run_dir, unit)
                        with sf.SoundFile(str(unit_path), "r") as source:
                            while True:
                                block = source.read(65_536, dtype="float32", always_2d=False)
                                if len(block) == 0:
                                    break
                                output.write(block)
                        remaining = int(event["gap_frames_after"])
                        while remaining:
                            count = min(remaining, len(zero_block))
                            output.write(zero_block[:count])
                            remaining -= count

            marker = commit_float_wav(
                audio_path,
                marker_path,
                dependency_sha256,
                writer,
                {
                    "chapter_index": chapter["index"],
                    "title": chapter["title"],
                    "expected_frames": expected_frames,
                },
            )
            if int(marker["frames"]) != expected_frames:
                raise RuntimeError(
                    f"chapter {chapter['index']} frame mismatch: {marker['frames']} != {expected_frames}"
                )
        chapter_states.append(
            {
                "index": chapter["index"],
                "title": chapter["title"],
                "dependency_sha256": dependency_sha256,
                "artifact_sha256": marker["artifact_sha256"],
                "frames": marker["frames"],
                "audio_path": str(audio_path),
            }
        )
    return chapter_states


def ffmeta_escape(value: str) -> str:
    return str(value).replace("\\", "\\\\").replace("\n", "\\n").replace("=", "\\=").replace(";", "\\;").replace("#", "\\#")


def concat_escape(path: Path) -> str:
    return str(path.resolve()).replace("'", "'\\''")


def probe_json(path: Path) -> Json:
    result = run_checked(
        ["ffprobe", "-v", "error", "-show_streams", "-show_chapters", "-show_format", "-of", "json", str(path)]
    )
    value = json.loads(result.stdout.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"invalid ffprobe output for {path}")
    return value


def validate_m4b(path: Path, final_dependency: Json, *, expected_sha256: str | None = None) -> Json:
    probe = probe_json(path)
    streams = list(probe.get("streams", []))
    audio_streams = [stream for stream in streams if stream.get("codec_type") == "audio"]
    if len(audio_streams) != 1 or audio_streams[0].get("codec_name") != "aac":
        raise ValueError(f"expected exactly one AAC stream: {path}")
    run_checked(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-f", "null", "-"])

    expected_chapters = list(final_dependency["chapters"])
    chapters = list(probe.get("chapters", []))
    if len(chapters) != len(expected_chapters):
        raise ValueError(f"chapter count mismatch {len(chapters)} != {len(expected_chapters)}")
    boundary_tolerance = 0.0011
    prior_end = 0.0
    expected_clock = 0
    for actual, expected in zip(chapters, expected_chapters):
        start = float(actual["start_time"])
        end = float(actual["end_time"])
        expected_start = expected_clock / SAMPLE_RATE
        expected_clock += int(expected["frames"])
        expected_end = expected_clock / SAMPLE_RATE
        if abs(start - prior_end) > boundary_tolerance or end <= start:
            raise ValueError(f"non-contiguous chapter boundary at {actual}")
        if abs(start - expected_start) > boundary_tolerance or abs(end - expected_end) > boundary_tolerance:
            raise ValueError(
                f"chapter boundary differs from plan: actual={start}:{end} expected={expected_start}:{expected_end}"
            )
        if str(actual.get("tags", {}).get("title", "")) != str(expected["title"]):
            raise ValueError(f"chapter title mismatch: {actual}")
        prior_end = end
    if abs(float(chapters[0]["start_time"])) > boundary_tolerance:
        raise ValueError("first chapter does not start at zero")

    tags = probe.get("format", {}).get("tags", {})
    if str(tags.get("title", "")) != str(final_dependency["title"]):
        raise ValueError("M4B title metadata mismatch")
    if str(tags.get("artist", "")) != str(final_dependency["author"]):
        raise ValueError("M4B author metadata mismatch")
    media_duration = float(probe.get("format", {}).get("duration", 0.0))
    expected_duration = int(final_dependency["total_frames"]) / SAMPLE_RATE
    if abs(media_duration - expected_duration) > 1024 / SAMPLE_RATE + 0.002:
        raise ValueError(f"M4B duration mismatch {media_duration} != {expected_duration}")
    if abs(prior_end - media_duration) > 1024 / SAMPLE_RATE + 0.002:
        raise ValueError(f"final chapter end mismatch {prior_end} != {media_duration}")

    cover = final_dependency.get("cover")
    video_streams = [stream for stream in streams if stream.get("codec_type") == "video"]
    if cover:
        if len(video_streams) != 1 or int(video_streams[0].get("disposition", {}).get("attached_pic", 0)) != 1:
            raise ValueError("embedded cover is missing or is not attached artwork")
        extracted = run_checked(
            ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-c", "copy", "-f", "image2pipe", "-"]
        ).stdout
        if hashlib.sha256(extracted).hexdigest() != cover["sha256"]:
            raise ValueError("embedded cover content hash mismatch")
    elif video_streams:
        raise ValueError("unexpected video stream in coverless M4B")

    artifact_sha256 = sha256_file(path)
    if expected_sha256 is not None and artifact_sha256 != expected_sha256:
        raise ValueError("M4B artifact hash mismatch")
    return {
        "artifact_sha256": artifact_sha256,
        "byte_size": path.stat().st_size,
        "duration_seconds": media_duration,
        "chapter_count": len(chapters),
    }


def package_m4b(plan: Json, run_dir: Path, chapter_states: list[Json]) -> tuple[Path, Json]:
    book = dict(plan["book"])
    cover = book.get("cover")
    final_dependency: Json = {
        "schema_version": MARKER_SCHEMA_VERSION,
        "chapters": [
            {
                "index": chapter["index"],
                "title": chapter["title"],
                "dependency_sha256": chapter["dependency_sha256"],
                "artifact_sha256": chapter["artifact_sha256"],
                "frames": chapter["frames"],
            }
            for chapter in chapter_states
        ],
        "total_frames": sum(int(chapter["frames"]) for chapter in chapter_states),
        "sample_rate": SAMPLE_RATE,
        "title": book["title"],
        "author": book["author"],
        "cover": cover,
        "ffmpeg_version": ffmpeg_version(),
        "aac_options": AAC_OPTIONS,
    }
    dependency_sha256 = sha256_value(final_dependency)
    safe_stem = safe_filename(f"{book['title']} - {book['author']}")
    final_dir = run_dir / "final"
    final_path = final_dir / f"{safe_stem}-{dependency_sha256}.m4b"
    marker_path = final_dir / f"{safe_stem}-{dependency_sha256}.complete.json"
    marker = read_json(marker_path)
    if marker and marker.get("dependency_sha256") == dependency_sha256:
        try:
            media = validate_m4b(final_path, final_dependency, expected_sha256=str(marker["artifact_sha256"]))
            print(f"REUSE final {final_path}")
            return final_path, marker
        except (KeyError, OSError, RuntimeError, ValueError):
            pass

    assembly_dir = run_dir / "assembly"
    assembly_dir.mkdir(parents=True, exist_ok=True)
    concat_path = assembly_dir / f"chapters-{dependency_sha256}.ffconcat"
    concat_content = "ffconcat version 1.0\n" + "".join(
        f"file '{concat_escape(Path(str(chapter['audio_path'])))}'\n" for chapter in chapter_states
    )
    atomic_write_bytes(concat_path, concat_content.encode("utf-8"))

    clock = 0
    metadata_lines = [
        ";FFMETADATA1",
        f"title={ffmeta_escape(str(book['title']))}",
        f"artist={ffmeta_escape(str(book['author']))}",
    ]
    for chapter in chapter_states:
        end = clock + int(chapter["frames"])
        metadata_lines.extend(
            [
                "[CHAPTER]",
                f"TIMEBASE=1/{SAMPLE_RATE}",
                f"START={clock}",
                f"END={end}",
                f"title={ffmeta_escape(str(chapter['title']))}",
            ]
        )
        clock = end
    metadata_path = assembly_dir / f"chapters-{dependency_sha256}.ffmeta"
    atomic_write_bytes(metadata_path, ("\n".join(metadata_lines) + "\n").encode("utf-8"))

    final_dir.mkdir(parents=True, exist_ok=True)
    temporary = part_path(final_path)
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_path),
        "-f",
        "ffmetadata",
        "-i",
        str(metadata_path),
    ]
    if cover:
        cover_path = assembly_dir / f"cover{cover['extension']}"
        if not cover_path.is_file() or sha256_file(cover_path) != cover["sha256"]:
            raise RuntimeError("verified cover artifact is unavailable")
        command.extend(["-i", str(cover_path)])
    command.extend(["-map", "0:a:0", "-map_metadata", "1", "-map_chapters", "1"])
    if cover:
        command.extend(
            [
                "-map",
                "2:v:0",
                "-c:v",
                "copy",
                "-disposition:v:0",
                "attached_pic",
                "-metadata:s:v:0",
                "title=Cover",
                "-metadata:s:v:0",
                "comment=Cover (front)",
            ]
        )
    command.extend([*AAC_OPTIONS, "-metadata", "media_type=2", "-f", "mp4", str(temporary)])
    try:
        print(f"PACKAGE final {final_path}")
        run_checked(command)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        media = validate_m4b(temporary, final_dependency)
        os.replace(temporary, final_path)
        fsync_directory(final_dir)
        marker = {
            "schema_version": MARKER_SCHEMA_VERSION,
            "dependency_sha256": dependency_sha256,
            **media,
        }
        atomic_write_json(marker_path, marker)
        return final_path, marker
    finally:
        temporary.unlink(missing_ok=True)


def safe_filename(value: str) -> str:
    ascii_value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    cleaned = re.sub(r"[^A-Za-z0-9 ._()-]+", "", ascii_value)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned or "audiobook"


def publish(final_path: Path, output_path: Path, artifact_sha256: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.is_file() and sha256_file(output_path) == artifact_sha256:
        print(f"REUSE published {output_path}")
        return
    temporary = part_path(output_path)
    try:
        with final_path.open("rb") as source, temporary.open("xb") as destination:
            shutil.copyfileobj(source, destination, length=1024 * 1024)
            destination.flush()
            os.fsync(destination.fileno())
        if sha256_file(temporary) != artifact_sha256:
            raise RuntimeError("published temporary copy hash mismatch")
        os.replace(temporary, output_path)
        fsync_directory(output_path.parent)
        print(f"PUBLISHED {output_path}")
    finally:
        temporary.unlink(missing_ok=True)


def make_kokoro_synthesizer(engine: Json, paragraph_engines: list[Json] | None = None) -> Synthesizer:
    """One model; the narrator voice, or the paragraph voice a unit names."""
    from huggingface_hub import hf_hub_download
    from kokoro import KModel, KPipeline

    engines = [engine, *(paragraph_engines or [])]
    shared = ("repo_id", "revision", "model_sha256", "config_sha256", "speed", "device", "dtype")
    for other in engines[1:]:
        if any(other[key] != engine[key] for key in shared):
            raise ValueError(f"paragraph voice {other['voice']} needs another Kokoro model or speed than the narrator")
    repo_id = str(engine["repo_id"])
    revision = str(engine["revision"])
    model_name = KModel.MODEL_NAMES[repo_id]
    model_path = Path(hf_hub_download(repo_id=repo_id, filename=model_name, revision=revision))
    config_path = Path(hf_hub_download(repo_id=repo_id, filename="config.json", revision=revision))
    voice_paths = {
        str(voice_engine["voice"]): Path(
            hf_hub_download(repo_id=repo_id, filename=f"voices/{voice_engine['voice']}.pt", revision=revision)
        )
        for voice_engine in engines
    }
    expected_hashes = {
        model_path: str(engine["model_sha256"]),
        config_path: str(engine["config_sha256"]),
        **{voice_paths[str(voice_engine["voice"])]: str(voice_engine["voice_sha256"]) for voice_engine in engines},
    }
    for path, expected in expected_hashes.items():
        if sha256_file(path) != expected:
            raise RuntimeError(f"Kokoro dependency hash changed: {path}")
    device = str(engine["device"])
    model = KModel(repo_id=repo_id, config=str(config_path), model=str(model_path)).to(device).eval()
    apply_espeak_override(engine)
    pipeline = KPipeline(
        lang_code=str(engine["language"]),
        repo_id=repo_id,
        model=model,
    )
    narrator = str(engine["voice"])
    speed = float(engine["speed"])

    def synthesize(unit: Json) -> np.ndarray:
        voice = str(voice_paths[str(unit.get("voice", narrator))])
        results = list(pipeline.generate_from_tokens(str(unit["phonemes"]), voice=voice, speed=speed))
        if len(results) != 1 or results[0].audio is None:
            raise RuntimeError(f"Kokoro returned {len(results)} results for {unit['address']}")
        audio = results[0].audio
        if hasattr(audio, "detach"):
            audio = audio.detach().cpu().numpy()
        return np.asarray(audio, dtype=np.float32).reshape(-1)

    return synthesize


def make_elevenlabs_synthesizer(
    engine: Json,
    paragraph_engines: list[Json] | None = None,
    *,
    api_key: str,
    base_url: str = ELEVENLABS_API,
) -> Synthesizer:
    """One model and speed; the narrator voice, or the paragraph voice a unit names."""
    shared = ("model_id", "speed", "output_format", "seed")
    for other in paragraph_engines or []:
        if any(other[key] != engine[key] for key in shared):
            raise ValueError(f"paragraph voice {other['voice']} needs another ElevenLabs model or speed than the narrator")
    narrator = str(engine["voice"])
    speed = float(engine["speed"])
    query = urllib.parse.urlencode({"output_format": str(engine["output_format"])})

    def synthesize(unit: Json) -> np.ndarray:
        voice = urllib.parse.quote(str(unit.get("voice", narrator)), safe="")
        body: Json = {"text": str(unit["text"]), "model_id": str(engine["model_id"]), "seed": int(engine["seed"])}
        for key in ("previous_text", "next_text"):
            if unit.get(key):
                body[key] = str(unit[key])
        if speed != 1.0:
            body["voice_settings"] = {"speed": speed}
        request = urllib.request.Request(
            f"{base_url}/v1/text-to-speech/{voice}?{query}",
            data=json.dumps(body).encode("utf-8"),
            headers={"xi-api-key": api_key, "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                pcm = response.read()
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:500]
            # Rate limits and server errors clear up; back off before the retry.
            if error.code == 429 or error.code >= 500:
                time.sleep(float(error.headers.get("Retry-After") or 5))
            raise RuntimeError(f"ElevenLabs HTTP {error.code} for {unit['address']}: {detail}") from None
        if len(pcm) % 2:
            raise RuntimeError(f"ElevenLabs returned {len(pcm)} bytes, not 16-bit PCM, for {unit['address']}")
        return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0

    return synthesize


def execute_run(
    plan: Json,
    run_dir: Path,
    synthesize: Synthesizer,
    output_path: Path,
    *,
    max_attempts: int = 3,
) -> Path:
    with run_lock(run_dir):
        remove_orphan_parts(run_dir)
        unit_states = render_units(plan, run_dir, synthesize, max_attempts=max_attempts)
        chapter_states = assemble_chapters(plan, run_dir, unit_states)
        final_path, final_marker = package_m4b(plan, run_dir, chapter_states)
        publish(final_path, output_path, str(final_marker["artifact_sha256"]))
        return output_path


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    render = subparsers.add_parser("render", help="render or resume an EPUB or PDF")
    render.add_argument("source", type=Path, help="EPUB or PDF")
    scope = render.add_mutually_exclusive_group(required=True)
    scope.add_argument("--chapters", help="one chapter per source section, for example 9:34 or 9,10")
    scope.add_argument(
        "--chapter-map",
        type=Path,
        help='JSON groups of sections into chapters: [{"title": "Foreword", "sections": "2:4"}]',
    )
    render.add_argument("--title", default=None, help="override the book title")
    render.add_argument("--author", default=None, help="override the book author")
    render.add_argument(
        "--hyphenated-numbers",
        choices=["range", "separate"],
        default="range",
        help="how to speak 10-9: 'ten to nine' (range) or 'ten nine' (separate, for card ranks)",
    )
    render.add_argument(
        "--engine",
        choices=["kokoro", "elevenlabs"],
        default="kokoro",
        help="kokoro renders locally; elevenlabs calls the ElevenLabs API and needs ELEVENLABS_API_KEY",
    )
    render.add_argument(
        "--voice",
        default=None,
        help=f"Kokoro voice name (default bm_george) or ElevenLabs voice ID (default {ELEVENLABS_DEFAULT_VOICE}, George)",
    )
    render.add_argument(
        "--elevenlabs-model",
        default=ELEVENLABS_DEFAULT_MODEL,
        help="ElevenLabs model ID, for example eleven_v4_turbo or eleven_v4",
    )
    render.add_argument(
        "--lang",
        default="b",
        help="Kokoro language code; with either engine it also selects text normalization and the spoken chapter word",
    )
    render.add_argument(
        "--espeak-language",
        default=None,
        help="espeak-ng voice override for the G2P, e.g. es-419 for Latin American Spanish",
    )
    render.add_argument("--speed", type=float, default=1.0)
    render.add_argument(
        "--paragraph-voice",
        action="append",
        default=[],
        metavar="LANG=VOICE[:ESPEAK]",
        help=(
            "voice for EPUB paragraphs marked lang=LANG, e.g. es=ef_dora:es-419; the voice prefix sets the Kokoro "
            "language. With elevenlabs: LANG=VOICE_ID"
        ),
    )
    render.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="Kokoro only")
    render.add_argument("--repo-id", default="hexgrad/Kokoro-82M", help="Kokoro only")
    render.add_argument("--runs-dir", type=Path, default=Path("out/work/runs"))
    render.add_argument("--output", type=Path)
    render.add_argument("--no-title", action="store_true", help="do not speak chapter titles")
    render.add_argument("--max-attempts", type=int, default=3)
    render.add_argument("--resume", action="store_true", help="explicit marker; rendering is always resumable")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    if args.command != "render":
        raise AssertionError(args.command)
    if args.speed <= 0:
        raise ValueError("--speed must be positive")
    if args.max_attempts < 1:
        raise ValueError("--max-attempts must be at least one")
    groups = (
        [{"title": None, "sections": [index]} for index in parse_chapters(args.chapters)]
        if args.chapters
        else parse_chapter_map(args.chapter_map)
    )
    paragraph_voices: dict[str, Json] = {}
    if args.engine == "kokoro":
        engine = kokoro_identity(
            args.repo_id, args.voice or "bm_george", args.lang, args.speed, args.device, args.espeak_language
        )
        for specification in args.paragraph_voice:
            match = re.fullmatch(r"([a-z]{2,3})=([a-z][a-z]_[a-z]+)(?::([A-Za-z0-9-]+))?", specification)
            if not match or match.group(1) in paragraph_voices:
                raise ValueError(
                    f"--paragraph-voice expects one LANG=VOICE[:ESPEAK] per language, got {specification!r}"
                )
            tag, voice, espeak = match.groups()
            paragraph_voices[tag] = kokoro_identity(args.repo_id, voice, voice[0], args.speed, args.device, espeak)
    else:
        # Checked before extraction so a missing key fails in seconds, not after planning.
        api_key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
        if not api_key:
            raise SystemExit("--engine elevenlabs needs ELEVENLABS_API_KEY in the environment")
        if args.espeak_language:
            raise ValueError("--espeak-language applies only to --engine kokoro")
        engine = elevenlabs_identity(
            args.elevenlabs_model, args.voice or ELEVENLABS_DEFAULT_VOICE, args.lang, args.speed
        )
        for specification in args.paragraph_voice:
            match = re.fullmatch(r"([a-z]{2,3})=([A-Za-z0-9]+)", specification)
            if not match or match.group(1) in paragraph_voices:
                raise ValueError(f"--paragraph-voice expects one LANG=VOICE_ID per language, got {specification!r}")
            tag, voice = match.groups()
            if tag not in KOKORO_LANGUAGE_BY_TAG:
                raise ValueError(f"--paragraph-voice language {tag!r} is not one of {sorted(KOKORO_LANGUAGE_BY_TAG)}")
            paragraph_voices[tag] = {**engine, "voice": voice, "language": KOKORO_LANGUAGE_BY_TAG[tag]}
    plan, cover_bytes = build_plan(
        args.source,
        groups,
        engine,
        include_spoken_titles=not args.no_title,
        hyphenated_numbers=args.hyphenated_numbers,
        title=args.title,
        author=args.author,
        paragraph_voices=paragraph_voices,
    )
    runs_dir = args.runs_dir.resolve()
    run_dir = ensure_plan(runs_dir, plan, cover_bytes)
    book = dict(plan["book"])
    # A default ElevenLabs output never replaces the Kokoro book of the same title.
    engine_suffix = " - ElevenLabs" if args.engine == "elevenlabs" else ""
    output_stem = safe_filename(f"{book['title']} - {book['author']}{engine_suffix}")
    output = args.output or (Path("out/books") / f"{output_stem}.m4b")
    print(f"PLAN {plan['plan_sha256']} ({len(plan['units'])} units, {len(plan['chapters'])} chapters)")
    synthesizer = (
        make_kokoro_synthesizer(engine, list(paragraph_voices.values()))
        if args.engine == "kokoro"
        else make_elevenlabs_synthesizer(engine, list(paragraph_voices.values()), api_key=api_key)
    )
    execute_run(plan, run_dir, synthesizer, output.resolve(), max_attempts=args.max_attempts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
