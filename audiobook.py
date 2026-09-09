#!/usr/bin/env python
"""Resumable EPUB-to-M4B rendering with atomic Kokoro checkpoints."""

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
import unicodedata
import uuid
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import soundfile as sf

SAMPLE_RATE = 24_000
PARAGRAPH_GAP_FRAMES = 8_400
TITLE_GAP_FRAMES = 14_400
PLAN_SCHEMA_VERSION = 1
MARKER_SCHEMA_VERSION = 1
SEGMENTER_VERSION = "kokoro-phonemes-v1"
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


def normalize_text(text: str, settings: Json) -> str:
    from abogen.kokoro_text_normalization import normalize_for_pipeline

    return normalize_for_pipeline(text, settings=settings)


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
        address = (
            f"ch{chapter_index:04d}/title/s{segment_index:04d}"
            if role == "title"
            else f"ch{chapter_index:04d}/p{paragraph_index:04d}/s{segment_index:04d}"
        )
        dependency = {
            "schema_version": PLAN_SCHEMA_VERSION,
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


def build_plan(
    epub: Path,
    chapter_indices: list[int],
    engine: Json,
    *,
    include_spoken_titles: bool,
) -> tuple[Json, bytes | None]:
    from abogen.book_parser import get_book_parser
    from abogen.chunking import chunk_text
    from abogen.utils import calculate_text_length
    from kokoro import KPipeline

    epub = epub.resolve()
    if not epub.is_file():
        raise FileNotFoundError(epub)
    parser = get_book_parser(str(epub))
    parser.process_content(replace_single_newlines=False)
    available = parser.get_chapters()
    missing = sorted(set(chapter_indices) - set(range(len(available))))
    if missing:
        raise ValueError(f"chapter indices do not exist: {missing}; EPUB has {len(available)} sections")

    metadata = parser.get_metadata() or {}
    cover, cover_bytes = extract_cover(parser)
    language = str(engine["language"])
    apply_espeak_override(engine)
    effective_normalization = normalization_settings(language)
    quiet = KPipeline(lang_code=language, repo_id=str(engine["repo_id"]), model=False)
    chapters: list[Json] = []
    units: list[Json] = []

    for index in chapter_indices:
        href, title_value = available[index]
        title = str(title_value or f"Chapter {index}")
        extracted = str(parser.content_texts.get(href) or "")
        paragraph_chunks = chunk_text(
            chapter_index=index,
            chapter_title=title,
            text=extracted,
            level="paragraph",
            chunk_prefix=f"{index:04d}",
        )
        events: list[Json] = []
        paragraph_records: list[Json] = []

        if include_spoken_titles:
            spoken = prenormalize(spoken_title(title, language), language)
            normalized_title = normalize_text(spoken, effective_normalization)
            title_units = freeze_units(quiet, normalized_title, index, "title", None, engine)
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
            if not raw:
                continue
            normalized = normalize_text(prenormalize(raw, language), effective_normalization)
            paragraph_units = freeze_units(quiet, normalized, index, "body", paragraph_index, engine)
            units.extend(paragraph_units)
            unit_hashes = [str(unit["dependency_sha256"]) for unit in paragraph_units]
            paragraph_records.append(
                {
                    "index": paragraph_index,
                    "raw_text": raw,
                    "normalized_text": normalized,
                    "unit_sha256s": unit_hashes,
                }
            )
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
                "href": href,
                "title": title,
                "extracted_text": extracted,
                "character_count": calculate_text_length(extracted),
                "spoken_title_text": normalized_title,
                "paragraphs": paragraph_records,
                "assembly": events,
            }
        )

    plan_core: Json = {
        "schema_version": PLAN_SCHEMA_VERSION,
        "source": {"sha256": sha256_file(epub), "byte_size": epub.stat().st_size},
        "book": {
            "title": str(metadata.get("title") or epub.stem),
            "author": str(metadata.get("author") or metadata.get("creator") or "Unknown Author"),
            "language": str(metadata.get("language") or ""),
            "cover": cover,
        },
        "selection": [chapter["index"] for chapter in chapters],
        "extraction": {
            "parser": "abogen.book_parser.EpubParser",
            "packages": {
                "abogen": package_version("abogen"),
                "EbookLib": package_version("EbookLib"),
                "numpy": package_version("numpy"),
                "spacy": package_version("spacy"),
                "spacy_model": package_version(os.environ.get("ABOGEN_SPACY_MODEL", "en_core_web_sm")),
            },
            "normalizer": "abogen.kokoro_text_normalization.normalize_for_pipeline",
            "normalization_settings": effective_normalization,
            "spacy_model": os.environ.get("ABOGEN_SPACY_MODEL", "en_core_web_sm"),
            "segmenter": SEGMENTER_VERSION,
            "split_pattern": "\\n+",
            "replace_single_newlines": False,
            **(
                {"prenormalizer": f"audiobook.{LANGUAGE_PRENORMALIZERS[language].__name__}"}
                if language in LANGUAGE_PRENORMALIZERS
                else {}
            ),
        },
        "synthesis": engine,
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
    return plan, cover_bytes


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


def make_kokoro_synthesizer(engine: Json) -> Synthesizer:
    from huggingface_hub import hf_hub_download
    from kokoro import KModel, KPipeline

    repo_id = str(engine["repo_id"])
    revision = str(engine["revision"])
    model_name = KModel.MODEL_NAMES[repo_id]
    model_path = Path(hf_hub_download(repo_id=repo_id, filename=model_name, revision=revision))
    config_path = Path(hf_hub_download(repo_id=repo_id, filename="config.json", revision=revision))
    voice_path = Path(
        hf_hub_download(repo_id=repo_id, filename=f"voices/{engine['voice']}.pt", revision=revision)
    )
    expected_hashes = {
        model_path: str(engine["model_sha256"]),
        config_path: str(engine["config_sha256"]),
        voice_path: str(engine["voice_sha256"]),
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
    voice = str(voice_path)
    speed = float(engine["speed"])

    def synthesize(unit: Json) -> np.ndarray:
        results = list(pipeline.generate_from_tokens(str(unit["phonemes"]), voice=voice, speed=speed))
        if len(results) != 1 or results[0].audio is None:
            raise RuntimeError(f"Kokoro returned {len(results)} results for {unit['address']}")
        audio = results[0].audio
        if hasattr(audio, "detach"):
            audio = audio.detach().cpu().numpy()
        return np.asarray(audio, dtype=np.float32).reshape(-1)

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
    render = subparsers.add_parser("render", help="render or resume an EPUB")
    render.add_argument("epub", type=Path)
    render.add_argument("--chapters", required=True, help="inclusive range/list, for example 9:34 or 9,10")
    render.add_argument("--engine", choices=["kokoro"], default="kokoro")
    render.add_argument("--voice", default="bm_george")
    render.add_argument("--lang", default="b", help="Kokoro language code")
    render.add_argument(
        "--espeak-language",
        default=None,
        help="espeak-ng voice override for the G2P, e.g. es-419 for Latin American Spanish",
    )
    render.add_argument("--speed", type=float, default=1.0)
    render.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    render.add_argument("--repo-id", default="hexgrad/Kokoro-82M")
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
    selected = parse_chapters(args.chapters)
    engine = kokoro_identity(
        args.repo_id, args.voice, args.lang, args.speed, args.device, args.espeak_language
    )
    plan, cover_bytes = build_plan(
        args.epub,
        selected,
        engine,
        include_spoken_titles=not args.no_title,
    )
    runs_dir = args.runs_dir.resolve()
    run_dir = ensure_plan(runs_dir, plan, cover_bytes)
    book = dict(plan["book"])
    output_stem = safe_filename(f"{book['title']} - {book['author']}")
    output = args.output or (Path("out/books") / f"{output_stem}.m4b")
    print(f"PLAN {plan['plan_sha256']} ({len(plan['units'])} units, {len(plan['chapters'])} chapters)")
    execute_run(
        plan,
        run_dir,
        make_kokoro_synthesizer(engine),
        output.resolve(),
        max_attempts=args.max_attempts,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
