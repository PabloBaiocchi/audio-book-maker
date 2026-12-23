from __future__ import annotations

import copy
import http.server
import json
import multiprocessing
import os
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

import numpy as np

import audiobook
def test_samples(unit: dict[str, object]) -> np.ndarray:
    number = int(str(unit["address"]).split("/p", 1)[1].split("/", 1)[0])
    frames = 1_200 + number * 20
    phase = np.arange(frames, dtype=np.float32)
    return (0.05 * np.sin(phase * (0.01 + number * 0.001))).astype(np.float32)


def append_call(path: Path, address: str) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(address + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def render_child(
    plan: dict[str, object],
    run_dir_text: str,
    output_text: str,
    mode: str,
    signal_text: str,
    calls_text: str,
) -> None:
    run_dir = Path(run_dir_text)
    signal = Path(signal_text)
    calls = Path(calls_text)

    def synthesize(unit: dict[str, object]) -> np.ndarray:
        address = str(unit["address"])
        append_call(calls, address)
        if mode == "hang" and "/p0003/" in address:
            audio_path, _ = audiobook.unit_paths(run_dir, unit)
            audio_path.parent.mkdir(parents=True, exist_ok=True)
            orphan = audiobook.part_path(audio_path)
            with orphan.open("xb") as handle:
                handle.write(b"incomplete unit")
                handle.flush()
                os.fsync(handle.fileno())
            audiobook.atomic_write_bytes(signal, b"unit 4 in progress\n")
            while True:
                time.sleep(1)
        if mode == "fail":
            raise AssertionError("a completed unit was synthesized again")
        return test_samples(unit)

    audiobook.execute_run(plan, run_dir, synthesize, Path(output_text))




class ResumableRenderTest(unittest.TestCase):
    def make_plan(self) -> dict[str, object]:
        units: list[dict[str, object]] = []
        assembly: list[dict[str, object]] = []
        for index in range(5):
            dependency = audiobook.sha256_value({"unit": index, "text": f"unit {index}"})
            units.append(
                {
                    "address": f"ch0000/p{index:04d}/s0000",
                    "role": "body",
                    "paragraph_index": index,
                    "segment_index": 0,
                    "text": f"unit {index}",
                    "phonemes": f"unit {index}",
                    "dependency_sha256": dependency,
                }
            )
            assembly.append({"unit_sha256": dependency, "gap_frames_after": 24})
        core: dict[str, object] = {
            "schema_version": audiobook.PLAN_SCHEMA_VERSION,
            "source": {"sha256": "fake-source", "byte_size": 0},
            "book": {
                "title": "Recovery Test",
                "author": "Test Author",
                "language": "en",
                "cover": None,
            },
            "selection": [0, 1],
            "extraction": {"segmenter": "test"},
            "synthesis": {"name": "deterministic-test"},
            "sample_rate": audiobook.SAMPLE_RATE,
            "spoken_titles": False,
            "title_gap_frames": audiobook.TITLE_GAP_FRAMES,
            "paragraph_gap_frames": audiobook.PARAGRAPH_GAP_FRAMES,
            "chapters": [
                {
                    "index": 0,
                    "href": "chapter-1.xhtml",
                    "title": "Chapter One",
                    "extracted_text": "three units",
                    "character_count": 11,
                    "spoken_title_text": None,
                    "paragraphs": [],
                    "assembly": assembly[:3],
                },
                {
                    "index": 1,
                    "href": "chapter-2.xhtml",
                    "title": "Chapter Two",
                    "extracted_text": "two units",
                    "character_count": 9,
                    "spoken_title_text": None,
                    "paragraphs": [],
                    "assembly": assembly[3:],
                },
            ],
            "units": units,
        }
        plan = dict(core)
        plan["plan_sha256"] = audiobook.sha256_value(core)
        return plan

    def run_process(
        self,
        context: multiprocessing.context.BaseContext,
        plan: dict[str, object],
        run_dir: Path,
        output: Path,
        mode: str,
        signal: Path,
        calls: Path,
    ) -> multiprocessing.Process:
        process = context.Process(
            target=render_child,
            args=(plan, str(run_dir), str(output), mode, str(signal), str(calls)),
        )
        process.start()
        return process

    def test_process_kill_resume_and_zero_synthesis_rerun(self) -> None:
        plan = self.make_plan()
        context = multiprocessing.get_context("spawn")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs_dir = root / "runs"
            run_dir = audiobook.ensure_plan(runs_dir, plan, None)
            output = root / "Recovery Test.m4b"
            signal = root / "unit-4.started"
            first_calls_path = root / "first.calls"
            first = self.run_process(context, plan, run_dir, output, "hang", signal, first_calls_path)
            deadline = time.monotonic() + 30
            while first.is_alive() and not signal.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            if not signal.exists():
                first.kill()
                first.join(10)
                self.fail("child did not reach unit 4")
            first.kill()
            first.join(10)
            self.assertNotEqual(0, first.exitcode)
            self.assertEqual(4, len(first_calls_path.read_text(encoding="utf-8").splitlines()))

            committed_hashes: dict[str, str] = {}
            for unit_value in list(plan["units"])[:3]:
                unit = dict(unit_value)
                path, marker_path = audiobook.unit_paths(run_dir, unit)
                marker = audiobook.committed_wav(path, marker_path, str(unit["dependency_sha256"]))
                self.assertIsNotNone(marker)
                committed_hashes[str(unit["address"])] = audiobook.sha256_file(path)
            fourth_path, fourth_marker = audiobook.unit_paths(run_dir, dict(list(plan["units"])[3]))
            self.assertFalse(fourth_marker.exists())
            self.assertFalse(fourth_path.exists())
            self.assertTrue(list(run_dir.rglob("*.part.*")))

            second_calls_path = root / "second.calls"
            second = self.run_process(context, plan, run_dir, output, "finish", signal, second_calls_path)
            second.join(60)
            self.assertEqual(0, second.exitcode)
            self.assertEqual(
                ["ch0000/p0003/s0000", "ch0000/p0004/s0000"],
                second_calls_path.read_text(encoding="utf-8").splitlines(),
            )
            self.assertFalse(list(run_dir.rglob("*.part.*")))
            for unit_value in list(plan["units"])[:3]:
                unit = dict(unit_value)
                path, _ = audiobook.unit_paths(run_dir, unit)
                self.assertEqual(committed_hashes[str(unit["address"])], audiobook.sha256_file(path))

            published_hash = audiobook.sha256_file(output)
            third_calls_path = root / "third.calls"
            third = self.run_process(context, plan, run_dir, output, "fail", signal, third_calls_path)
            third.join(60)
            self.assertEqual(0, third.exitcode)
            self.assertFalse(third_calls_path.exists())
            self.assertEqual(published_hash, audiobook.sha256_file(output))

            probe = audiobook.probe_json(output)
            self.assertEqual(2, len(probe["chapters"]))
            self.assertEqual(
                ["Chapter One", "Chapter Two"],
                [chapter["tags"]["title"] for chapter in probe["chapters"]],
            )
            self.assertEqual(
                "aac",
                [stream for stream in probe["streams"] if stream["codec_type"] == "audio"][0]["codec_name"],
            )

            metadata_plan = copy.deepcopy(plan)
            metadata_plan["book"]["title"] = "Renamed Recovery Test"
            metadata_plan.pop("plan_sha256")
            metadata_plan["plan_sha256"] = audiobook.sha256_value(metadata_plan)
            metadata_run = audiobook.ensure_plan(runs_dir, metadata_plan, None)
            metadata_calls: list[str] = []

            def must_import_from_cache(unit: dict[str, object]) -> np.ndarray:
                metadata_calls.append(str(unit["address"]))
                raise AssertionError("metadata-only change repeated synthesis")

            audiobook.execute_run(
                metadata_plan,
                metadata_run,
                must_import_from_cache,
                root / "Renamed Recovery Test.m4b",
            )
            self.assertEqual([], metadata_calls)


def write_one_chapter_epub(path: Path, title: str, body: str) -> None:
    from ebooklib import epub

    book = epub.EpubBook()
    book.set_identifier(path.stem)
    book.set_title(path.stem)
    book.set_language("en")
    chapter = epub.EpubHtml(title=title, file_name="chapter-1.xhtml", lang="en")
    chapter.content = f"<html><body>\n<h1>{title}</h1>\n{body}\n</body></html>"
    book.add_item(chapter)
    book.toc = [chapter]
    book.add_item(epub.EpubNav())
    book.spine = ["nav", chapter]
    epub.write_epub(str(path), book)


class EpubExtractionTest(unittest.TestCase):
    def test_heading_is_its_own_paragraph(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "heading-test.epub"
            write_one_chapter_epub(
                path,
                "Chapter 1: A Brief Childhood",
                "<p>Where has my old neighbourhood gone?</p>\n"
                "<h2>Tinta roja (tango)</h2>\n<p>Founded in 1802, the town of Lobos grew.</p>",
            )
            sections = audiobook.epub_source(path)["sections"]
        text = next(section["text"] for section in sections if section["title"] == "Chapter 1: A Brief Childhood")
        self.assertEqual(
            [
                "Chapter 1: A Brief Childhood",
                "Where has my old neighbourhood gone?",
                "Tinta roja (tango)",
                "Founded in 1802, the town of Lobos grew.",
            ],
            [paragraph.strip() for paragraph in text.split("\n\n") if paragraph.strip()],
        )

    def test_lang_paragraph_is_read_by_its_paragraph_voice(self) -> None:
        narrator = {"name": "kokoro", "repo_id": "hexgrad/Kokoro-82M", "voice": "bm_george", "language": "b"}
        spanish = {**narrator, "voice": "ef_dora", "language": "e", "espeak_language": "es-419"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lang-test.epub"
            write_one_chapter_epub(
                path,
                "Chapter 1",
                '<p lang="es" xml:lang="es">Dónde estará mi arrabal?</p>\n'
                "<p>Founded in 1802, the town of Lobos grew.</p>",
            )
            sections = audiobook.epub_source(path)["sections"]
            index = next(i for i, section in enumerate(sections) if section["title"] == "Chapter 1")
            plan, _ = audiobook.build_plan(
                path,
                [{"title": None, "sections": [index]}],
                narrator,
                include_spoken_titles=False,
                paragraph_voices={"es": spanish},
            )
        paragraphs = plan["chapters"][0]["paragraphs"]
        self.assertEqual(
            [
                ("Chapter 1", None),
                ("Dónde estará mi arrabal?", "ef_dora"),
                ("Founded in 1802, the town of Lobos grew.", None),
            ],
            [(paragraph["raw_text"], paragraph.get("voice")) for paragraph in paragraphs],
        )
        units = {unit["dependency_sha256"]: unit for unit in plan["units"]}
        spanish_unit = units[paragraphs[1]["unit_sha256s"][0]]
        self.assertEqual("ef_dora", spanish_unit["voice"])
        # Spanish G2P with seseo, not English letter-to-sound rules.
        self.assertIn("dˈonde", spanish_unit["phonemes"])
        self.assertNotIn("\ue000", plan["chapters"][0]["extracted_text"])

    def test_unclosed_quote_is_spoken_once(self) -> None:
        # A multi-paragraph quotation closes only its last paragraph.
        narrator = {"name": "kokoro", "repo_id": "hexgrad/Kokoro-82M", "voice": "bm_george", "language": "b"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "quote-test.epub"
            write_one_chapter_epub(
                path,
                "Chapter 1",
                "<p>He said “I see one-third of a nation ill-housed.</p>\n"
                "<p>“It is not in despair that I paint you that picture.”</p>\n"
                "<p>The crowd roared “WE WANT ROOSEVELT” for an hour.</p>",
            )
            sections = audiobook.epub_source(path)["sections"]
            index = next(i for i, section in enumerate(sections) if section["title"] == "Chapter 1")
            plan, _ = audiobook.build_plan(
                path,
                [{"title": None, "sections": [index]}],
                narrator,
                include_spoken_titles=False,
            )
        units = {unit["dependency_sha256"]: unit for unit in plan["units"]}
        spoken = [
            " ".join(units[sha]["text"] for sha in paragraph["unit_sha256s"])
            for paragraph in plan["chapters"][0]["paragraphs"][1:]
        ]
        self.assertEqual(
            [
                "He said “I see one-third of a nation ill-housed.",
                "“It is not in despair that I paint you that picture.”",
                "The crowd roared “We want roosevelt” for an hour.",
            ],
            spoken,
        )


class FakeElevenLabs:
    """A local stand-in for the text-to-speech endpoint: records requests, answers PCM or an error."""

    def __init__(self, status: int = 200) -> None:
        self.requests: list[dict[str, object]] = []
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                owner.requests.append({"path": self.path, "key": self.headers["xi-api-key"], "body": body})
                if status != 200:
                    payload = b'{"detail":{"status":"voice_not_found"}}'
                    self.send_response(status)
                else:
                    # A deterministic tone whose length depends on the text.
                    frames = 600 + 10 * len(body["text"])
                    payload = (np.sin(np.arange(frames) * 0.05) * 8_000).astype("<i2").tobytes()
                    self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args: object) -> None:
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class ElevenLabsTest(unittest.TestCase):
    engine = audiobook.elevenlabs_identity("eleven_v4_turbo", "narratorVoice", "b", 1.0)

    def plan_for(self, directory: Path, body: str, **options: object) -> dict[str, object]:
        path = directory / "eleven-test.epub"
        write_one_chapter_epub(path, "Chapter 1: Home", body)
        sections = audiobook.epub_source(path)["sections"]
        index = next(i for i, section in enumerate(sections) if section["title"] == "Chapter 1: Home")
        plan, _ = audiobook.build_plan(path, [{"title": None, "sections": [index]}], self.engine, **options)
        return plan

    def test_long_paragraph_is_split_at_sentences_with_context(self) -> None:
        sentence = "The village sat below the mountains, and every spring the river rose over the fields. "
        long_paragraph = sentence * 40
        with tempfile.TemporaryDirectory() as directory:
            plan = self.plan_for(
                Path(directory),
                f"<p>{long_paragraph}</p>\n<p>Short one.</p>",
                include_spoken_titles=True,
            )
        units = plan["units"]
        self.assertTrue(all("phonemes" not in unit for unit in units))
        self.assertEqual("sentences-v1", plan["extraction"]["segmenter"])
        self.assertEqual("title", units[0]["role"])
        paragraph = plan["chapters"][0]["paragraphs"][1]
        by_hash = {unit["dependency_sha256"]: unit for unit in units}
        pieces = [by_hash[sha] for sha in paragraph["unit_sha256s"]]
        self.assertEqual(2, len(pieces))
        self.assertTrue(all(len(piece["text"]) <= audiobook.ELEVENLABS_MAX_UNIT_CHARACTERS for piece in pieces))
        self.assertTrue(all(piece["text"].endswith("fields.") for piece in pieces))
        self.assertEqual(paragraph["normalized_text"].split(), " ".join(p["text"] for p in pieces).split())
        self.assertEqual((None, pieces[1]["text"]), (pieces[0]["previous_text"], pieces[0]["next_text"]))
        self.assertEqual((pieces[0]["text"], None), (pieces[1]["previous_text"], pieces[1]["next_text"]))
        # The chapter gap follows only the paragraph's last piece.
        gaps = {event["unit_sha256"]: event["gap_frames_after"] for event in plan["chapters"][0]["assembly"]}
        self.assertEqual([0, audiobook.PARAGRAPH_GAP_FRAMES], [gaps[p["dependency_sha256"]] for p in pieces])

    def test_word_longer_than_limit_is_cut(self) -> None:
        self.assertEqual(["abcdef", "ghij", "k. Ok."], audiobook.pack_sentences("abcdefghij k. Ok.", 6))

    def test_render_posts_text_and_packages_pcm(self) -> None:
        server = FakeElevenLabs()
        self.addCleanup(server.close)
        spanish = {**self.engine, "voice": "spanishVoice", "language": "e"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = self.plan_for(
                root,
                '<p>Founded in 1915, the town grew.</p>\n<p lang="es" xml:lang="es">Dónde estará mi arrabal?</p>',
                include_spoken_titles=False,
                paragraph_voices={"es": spanish},
            )
            run_dir = audiobook.ensure_plan(root / "runs", plan, None)
            synthesize = audiobook.make_elevenlabs_synthesizer(
                self.engine, [spanish], api_key="test-key", base_url=server.url
            )
            output = root / "book.m4b"
            with redirect_stdout(StringIO()):
                audiobook.execute_run(plan, run_dir, synthesize, output)
            probe = audiobook.probe_json(output)

        voices = [request["path"].split("?")[0].rsplit("/", 1)[1] for request in server.requests]
        self.assertEqual(["narratorVoice", "narratorVoice", "spanishVoice"], voices)
        self.assertTrue(all(r["path"].endswith("?output_format=pcm_24000") for r in server.requests))
        self.assertEqual({"test-key"}, {request["key"] for request in server.requests})
        self.assertEqual(
            {"text": plan["units"][1]["text"], "model_id": "eleven_v4_turbo", "seed": 0},
            server.requests[1]["body"],
        )
        self.assertIn("Founded in", plan["units"][1]["text"])
        self.assertNotIn("test-key", json.dumps(plan))
        self.assertEqual(["Chapter 1: Home"], [chapter["tags"]["title"] for chapter in probe["chapters"]])
        texts = [unit["text"] for unit in plan["units"]]
        expected_frames = sum(600 + 10 * len(text) for text in texts) + len(texts) * audiobook.PARAGRAPH_GAP_FRAMES
        self.assertAlmostEqual(expected_frames / audiobook.SAMPLE_RATE, float(probe["format"]["duration"]), delta=0.05)

    def test_client_error_names_status_and_unit(self) -> None:
        server = FakeElevenLabs(status=404)
        self.addCleanup(server.close)
        synthesize = audiobook.make_elevenlabs_synthesizer(self.engine, api_key="test-key", base_url=server.url)
        with mock.patch.object(audiobook.time, "sleep") as sleep:
            with self.assertRaisesRegex(RuntimeError, "HTTP 404 for ch0000/p0000/s0000: .*voice_not_found"):
                synthesize({"address": "ch0000/p0000/s0000", "text": "Hello."})
        sleep.assert_not_called()

    def test_missing_key_fails_before_planning(self) -> None:
        environment = {key: value for key, value in os.environ.items() if key != "ELEVENLABS_API_KEY"}
        with mock.patch.dict(os.environ, environment, clear=True):
            with self.assertRaisesRegex(SystemExit, "ELEVENLABS_API_KEY"):
                audiobook.main(["render", "missing.epub", "--chapters", "1", "--engine", "elevenlabs"])

    def test_kokoro_remains_the_default_engine(self) -> None:
        args = audiobook.build_argument_parser().parse_args(["render", "book.epub", "--chapters", "1"])
        self.assertEqual(("kokoro", None), (args.engine, args.voice))


if __name__ == "__main__":
    unittest.main()
