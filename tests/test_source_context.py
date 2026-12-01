"""Offline unit tests for on-demand source context and its wiring.

Nothing here calls a model, touches the network, or depends on the real files
under ``data/``: document stores are synthesized in temporary directories and
DSPy predictors are replaced with deterministic stubs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from dataclasses import replace
from unittest import mock

import dspy

from chatdku.agent import Agent
from chatdku.config import Settings
from chatdku.ingestion.document_store import (
    DOCUMENT_STORE_NAME,
    write_document_store,
)
from chatdku.ingestion.loader import SourceFile
from chatdku.ingestion.parser import DocumentUnit, ParsedSource
from chatdku.modules.conversation_memory import ConversationMemory
from chatdku.modules.planner import Planner
from chatdku.modules.tool_memory import ToolMemory
from chatdku.tools import DocumentReader
from chatdku.tools.document_reader import MAX_CHARS_PER_CALL, MAX_UNITS_PER_CALL
from chatdku.tools.retrieval import RetrievedDocument, format_documents


SECTIONS = (
    ("Overview", "Overview", "Overview body."),
    (
        "Declare or Change a Major",
        "Declare or Change a Major > When can I declare a major?",
        "You may declare a major in the spring term of your sophomore year.",
    ),
    ("Section 3", "", "Third section body."),
)
PAGE_COUNT = 8


def _environment_settings(**overrides: str) -> Settings:
    """Build validated settings without reading the repository's ``.env``."""
    environment = {
        # A local embedding configuration validates without any network access.
        "CHATDKU_EMBEDDING_PROVIDER": "local",
        "CHATDKU_LOCAL_EMBEDDING_MODEL": "test-embedding-model",
    }
    environment.update(overrides)
    missing_env_file = Path(tempfile.mkdtemp()) / "missing.env"
    with mock.patch.dict(os.environ, environment, clear=True):
        return Settings.from_environment(env_file=missing_env_file)


def _parsed(relative_path: str, unit_type: str, units: list[DocumentUnit]) -> ParsedSource:
    return ParsedSource(
        source=SourceFile(
            path=Path(relative_path),
            relative_path=relative_path,
            sha256="0" * 64,
            size_bytes=1,
        ),
        unit_type=unit_type,
        parser="test",
        has_structure=True,
        empty_units=0,
        units=tuple(units),
    )


def _page(index: int, text: str, heading_path: str = "") -> DocumentUnit:
    return DocumentUnit(
        source_path="bulletin.pdf",
        unit_type="page",
        unit_index=index,
        unit_label=str(index),
        heading_path=heading_path,
        text=text,
    )


def _section(index: int) -> DocumentUnit:
    label, heading_path, text = SECTIONS[index - 1]
    return DocumentUnit(
        source_path="faq.docx",
        unit_type="section",
        unit_index=index,
        unit_label=label,
        heading_path=heading_path,
        text=text,
    )


def _default_sources() -> list[ParsedSource]:
    pages = [
        _page(index, f"Bulletin page {index} body.\n\nRest of page {index}.")
        for index in range(1, PAGE_COUNT + 1)
    ]
    pages[2] = _page(3, "Majors listed in alphabetical order.", "Part 2: Majors > Alphabetical List")
    return [
        _parsed("bulletin.pdf", "page", pages),
        _parsed("faq.docx", "section", [_section(index) for index in (1, 2, 3)]),
    ]


class DocumentReaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.index_dir = Path(self._directory.name)
        write_document_store(self.index_dir, "chatdku", _default_sources())
        self.reader = DocumentReader(replace(_environment_settings(), index_dir=self.index_dir))

    def test_reads_a_single_page_when_end_is_omitted(self) -> None:
        output = self.reader.read("bulletin.pdf", 6)
        self.assertIn("Source: bulletin.pdf", output)
        self.assertIn("=== Page 6 of 8 ===", output)
        self.assertIn("Bulletin page 6 body.", output)
        self.assertNotIn("=== Page 7 of 8 ===", output)
        self.assertNotIn("[Note:", output)

    def test_reads_a_multi_page_range_with_clean_unprefixed_text(self) -> None:
        output = self.reader.read("bulletin.pdf", 6, 8)
        for index in (6, 7, 8):
            self.assertIn(f"=== Page {index} of 8 ===", output)
        self.assertLess(output.index("=== Page 6 of 8 ==="), output.index("=== Page 8 of 8 ==="))
        # Document-store text is clean: no ingestion's "[source | Page N]" prefix.
        self.assertNotIn("[bulletin.pdf", output)
        self.assertNotIn("[Note:", output)
        self.assertNotIn("[Truncated", output)

    def test_reads_sections_with_labels_and_heading_paths(self) -> None:
        output = self.reader.read("faq.docx", 2)
        self.assertIn("=== Section 2 of 3 — Declare or Change a Major ===", output)
        self.assertIn(
            "Heading: Declare or Change a Major > When can I declare a major?",
            output,
        )
        self.assertIn("You may declare a major in the spring term", output)

    def test_generated_section_labels_are_not_repeated_in_headers(self) -> None:
        output = self.reader.read("faq.docx", 3)
        self.assertIn("=== Section 3 of 3 ===", output)
        self.assertNotIn("— Section 3", output)

    def test_accepts_numeric_strings_from_tool_calls(self) -> None:
        output = self.reader.read("bulletin.pdf", "2", "3")
        self.assertIn("=== Page 2 of 8 ===", output)
        self.assertIn("=== Page 3 of 8 ===", output)
        self.assertNotIn("=== Page 4 of 8 ===", output)

    def test_rejects_booleans_and_non_numeric_values(self) -> None:
        self.assertIn("start must be a whole number", self.reader.read("bulletin.pdf", "two"))
        self.assertIn("end must be a whole number", self.reader.read("bulletin.pdf", 1, "three"))
        self.assertIn("start must be a whole number", self.reader.read("bulletin.pdf", True))
        self.assertIn("end must be a whole number", self.reader.read("bulletin.pdf", 1, True))
        self.assertIn("start must be a whole number", self.reader.read("bulletin.pdf", None))
        self.assertIn("end must be a whole number", self.reader.read("bulletin.pdf", 1, 2.5))

    def test_clamps_long_ranges_to_the_unit_limit(self) -> None:
        output = self.reader.read("bulletin.pdf", 1, 8)
        for index in range(1, MAX_UNITS_PER_CALL + 1):
            self.assertIn(f"=== Page {index} of 8 ===", output)
        self.assertNotIn("=== Page 6 of 8 ===", output)
        self.assertIn(f"at most {MAX_UNITS_PER_CALL} pages are read per call", output)
        self.assertIn("start=6, end=8 to continue", output)

    def test_stops_at_the_character_limit_and_points_to_the_remaining_units(self) -> None:
        store_dir = Path(tempfile.mkdtemp())
        pages = [_page(1, "a" * 5_000), _page(2, "b" * 5_000)]
        write_document_store(store_dir, "chatdku", [_parsed("bulletin.pdf", "page", pages)])
        reader = DocumentReader(replace(_environment_settings(), index_dir=store_dir))

        output = reader.read("bulletin.pdf", 1, 2)
        self.assertIn("=== Page 1 of 2 ===", output)
        self.assertNotIn("=== Page 2 of 2 ===", output)
        self.assertIn("the character limit (8,000) was reached", output)
        self.assertIn("so pages 2-2 were not included", output)
        self.assertIn("start=2", output)
        self.assertLessEqual(len(output), MAX_CHARS_PER_CALL)

    def test_truncates_a_single_unit_that_alone_exceeds_the_character_limit(self) -> None:
        store_dir = Path(tempfile.mkdtemp())
        pages = [_page(1, "c" * 9_000)]
        write_document_store(store_dir, "chatdku", [_parsed("bulletin.pdf", "page", pages)])
        reader = DocumentReader(replace(_environment_settings(), index_dir=store_dir))

        output = reader.read("bulletin.pdf", 1)
        self.assertIn("=== Page 1 of 1 ===", output)
        self.assertIn("[Truncated: this page is longer than the 8,000-character read limit", output)
        self.assertIn("c" * 100, output)
        self.assertLessEqual(len(output), MAX_CHARS_PER_CALL)

    def test_rejects_out_of_bounds_positions_with_actionable_ranges(self) -> None:
        self.assertIn("start must be at least 1", self.reader.read("bulletin.pdf", 0))
        self.assertIn("start must be at least 1", self.reader.read("bulletin.pdf", -3))
        self.assertIn(
            "start 9 is past the last available page (8)",
            self.reader.read("bulletin.pdf", 9),
        )
        self.assertIn(
            "end 2 must be greater than or equal to start 5",
            self.reader.read("bulletin.pdf", 5, 2),
        )

    def test_clamps_end_beyond_the_last_unit_and_notes_it(self) -> None:
        output = self.reader.read("faq.docx", 2, 99)
        self.assertIn("end 99 was clamped to the last available section (3)", output)
        self.assertIn("=== Section 3 of 3 ===", output)

    def test_blocks_path_traversal_and_lists_valid_sources(self) -> None:
        for source_path in ("../.env", "/etc/passwd", "C:\\Windows\\win.ini"):
            output = self.reader.read(source_path, 1)
            self.assertIn("Unknown source_path", output)
            self.assertIn("cannot open arbitrary file paths", output)
            self.assertIn("- bulletin.pdf (8 pages)", output)
            self.assertIn("- faq.docx (3 sections)", output)

    def test_misspelled_source_lists_valid_sources_to_self_correct(self) -> None:
        output = self.reader.read("bulliten.pdf", 1)
        self.assertIn("Unknown source_path 'bulliten.pdf'", output)
        self.assertIn("Valid source_path values:", output)
        self.assertIn("- bulletin.pdf (8 pages)", output)
        self.assertIn("- faq.docx (3 sections)", output)

    def test_missing_store_returns_rebuild_instructions(self) -> None:
        empty_dir = Path(tempfile.mkdtemp())
        reader = DocumentReader(replace(_environment_settings(), index_dir=empty_dir))
        output = reader.read("bulletin.pdf", 1)
        self.assertIn("document store could not be loaded", output)
        self.assertIn("uv run chatdku-ingest --replace", output)

    def test_invalid_store_returns_rebuild_instructions(self) -> None:
        invalid_dir = Path(tempfile.mkdtemp())
        (invalid_dir / DOCUMENT_STORE_NAME).write_text(
            json.dumps({"version": 99, "documents": {}}), encoding="utf-8"
        )
        reader = DocumentReader(replace(_environment_settings(), index_dir=invalid_dir))
        output = reader.read("bulletin.pdf", 1)
        self.assertIn("Unsupported document store version 99", output)
        self.assertIn("uv run chatdku-ingest --replace", output)


class FormatDocumentsTests(unittest.TestCase):
    def _format(self, metadata: dict[str, object], text: str = "Retrieved body text.") -> str:
        return format_documents(
            [RetrievedDocument(node_id="n1", text=text, metadata=metadata, score=0.12345)]
        )

    def test_pdf_chunk_shows_page_location_and_section_heading(self) -> None:
        output = self._format(
            {
                "source_path": "ug_bulletin_2025-2026.pdf",
                "unit_type": "page",
                "unit_index": 6,
                "unit_label": "6",
                "total_units": 435,
                "section_heading": "Part 2: Majors > Alphabetical List",
            }
        )
        self.assertIn("Source: ug_bulletin_2025-2026.pdf", output)
        self.assertIn("Location: Page 6 of 435", output)
        self.assertIn("Section: Part 2: Majors > Alphabetical List", output)
        self.assertIn("Score: 0.1235", output)
        self.assertTrue(output.endswith("\n\nRetrieved body text."))

    def test_docx_chunk_shows_section_location_with_label(self) -> None:
        output = self._format(
            {
                "source_path": "Advising FAQ (12-19-24 Update).docx",
                "unit_type": "section",
                "unit_index": 2,
                "unit_label": "Declare or Change a Major",
                "total_units": 20,
                "section_heading": "Declare or Change a Major > When can I declare a major?",
            }
        )
        self.assertIn("Location: Section 2 of 20 (Declare or Change a Major)", output)
        self.assertIn("Section: Declare or Change a Major > When can I declare a major?", output)

    def test_section_label_identical_to_the_index_is_not_repeated(self) -> None:
        output = self._format(
            {
                "source_path": "faq.docx",
                "unit_type": "section",
                "unit_index": 2,
                "unit_label": "Section 2",
                "total_units": 20,
            }
        )
        self.assertIn("Location: Section 2 of 20", output)
        self.assertNotIn("(Section 2)", output)

    def test_legacy_page_label_still_produces_a_location(self) -> None:
        output = self._format(
            {"source_path": "old.pdf", "file_name": "old.pdf", "page_label": "12"}
        )
        self.assertIn("Location: Page 12", output)
        self.assertNotIn("Section:", output)

    def test_absent_url_is_omitted_instead_of_no_url_placeholder(self) -> None:
        output = self._format({"source_path": "faq.docx", "page_label": 4})
        self.assertNotIn("URL:", output)
        self.assertNotIn("No URL", output)

    def test_present_url_is_preserved(self) -> None:
        output = self._format(
            {"source_path": "faq.docx", "url": "https://example.edu/faq", "unit_type": "section", "unit_index": 1}
        )
        self.assertIn("URL: https://example.edu/faq", output)

    def test_missing_source_falls_back_to_unknown_source(self) -> None:
        output = self._format({})
        self.assertIn("Source: Unknown source", output)
        self.assertNotIn("Location:", output)


class _StubPredict:
    """Return a scripted sequence of planner decisions without an LLM."""

    def __init__(self, tool_names: list[str]) -> None:
        self._tool_names = list(tool_names)
        self.calls = 0

    def __call__(self, **kwargs: object) -> types.SimpleNamespace:
        self.calls += 1
        name = self._tool_names.pop(0) if self._tool_names else "finish"
        return types.SimpleNamespace(
            next_thought="scripted thought", next_tool_name=name, next_tool_args={}
        )


class _StubSummarizer:
    def __init__(self, summary: str) -> None:
        self._summary = summary
        self.calls = 0

    def __call__(self, **kwargs: object) -> types.SimpleNamespace:
        self.calls += 1
        return types.SimpleNamespace(new_summary=self._summary)


def bulky_tool() -> str:
    """Return an observation large enough to force trajectory truncation."""
    return "x" * 20_000


class PlannerStateIsolationTests(unittest.TestCase):
    def test_truncated_turn_summary_does_not_leak_into_the_next_turn(self) -> None:
        planner = Planner([bulky_tool], max_iterations=4)
        # Two bulky calls fill the trajectory past 16,000 characters; the second
        # one triggers the truncation path that writes ``trajectory_summary``.
        planner.predict = _StubPredict(["bulky_tool", "bulky_tool", "finish"])
        summarizer = _StubSummarizer("SUMMARY FROM TURN 1")
        planner.summarizer = summarizer
        memory = ConversationMemory()

        first = planner("first question", memory)
        self.assertEqual(first.summary, "SUMMARY FROM TURN 1")
        # The 16,000-character trajectory budget forces at least one eviction.
        self.assertGreaterEqual(summarizer.calls, 1)
        calls_after_first_turn = summarizer.calls
        self.assertEqual(planner.trajectory_summary, "SUMMARY FROM TURN 1")

        # A short, unrelated follow-up never truncates, so it must not inherit
        # turn 1's summary as stale "evidence".
        planner.predict = _StubPredict([])
        second = planner("unrelated second question", memory)
        self.assertEqual(second.summary, "")
        self.assertEqual(planner.trajectory_summary, "")
        self.assertEqual(summarizer.calls, calls_after_first_turn)


class MemoryDspyHistoryCollisionTests(unittest.TestCase):
    def test_tool_memory_survives_dspy_history_recording_during_compression(self) -> None:
        memory = ToolMemory(max_history_chars=120)
        conversation = ConversationMemory()

        def fake_compressor(**kwargs: object) -> types.SimpleNamespace:
            # Simulate DSPy 3.4's record_history() appending an LM-trace dict
            # to every active caller module's ``.history`` attribute.
            memory.history.append({"prompt": "trace", "outputs": ["summary"]})
            return types.SimpleNamespace(current_summary="compressed tool summary")

        memory.compressor = fake_compressor
        memory("q1", conversation, "keyword_search", {"keyword_query": "a"}, "x" * 100)
        memory("q1", conversation, "keyword_search", {"keyword_query": "b"}, "y" * 100)

        self.assertEqual(memory.summary, "compressed tool summary")
        rendered = memory.history_str()
        self.assertIn('"keyword_search"', rendered)
        self.assertNotIn('"prompt"', rendered)

    def test_conversation_memory_survives_dspy_history_recording_during_compression(self) -> None:
        memory = ConversationMemory(max_history_chars=80)

        def fake_compressor(**kwargs: object) -> types.SimpleNamespace:
            memory.history.append({"prompt": "trace", "outputs": ["summary"]})
            return types.SimpleNamespace(current_summary="compressed convo summary")

        memory.compressor = fake_compressor
        memory("user", "u" * 60)
        memory("assistant", "a" * 60)

        self.assertEqual(memory.summary, "compressed convo summary")
        rendered = memory.history_str()
        self.assertIn('"assistant"', rendered)
        self.assertNotIn('"prompt"', rendered)


class SettingsAndAgentWiringTests(unittest.TestCase):
    def test_max_iterations_defaults_to_four(self) -> None:
        settings = _environment_settings()
        self.assertEqual(settings.max_iterations, 4)
        self.assertEqual(settings.public_values()["max_iterations"], 4)

    def test_max_iterations_reads_the_environment_override(self) -> None:
        settings = _environment_settings(CHATDKU_MAX_ITERATIONS="7")
        self.assertEqual(settings.max_iterations, 7)

    def test_max_iterations_must_be_positive(self) -> None:
        with self.assertRaisesRegex(ValueError, "CHATDKU_MAX_ITERATIONS must be at least 1"):
            _environment_settings(CHATDKU_MAX_ITERATIONS="0")
        with self.assertRaisesRegex(ValueError, "CHATDKU_MAX_ITERATIONS must be an integer"):
            _environment_settings(CHATDKU_MAX_ITERATIONS="four")

    def test_agent_registers_read_document_and_uses_settings_budget(self) -> None:
        settings = replace(_environment_settings(CHATDKU_MAX_ITERATIONS="6"), index_dir=Path("."))
        with mock.patch("chatdku.agent.configure_dspy", return_value=settings):
            agent = Agent(harness_settings=settings)

        self.assertIn("read_document", agent.planner.tools)
        self.assertIn("vector_search", agent.planner.tools)
        self.assertIn("keyword_search", agent.planner.tools)
        self.assertEqual(agent.planner.max_iterations, 6)

        tool = dspy.Tool(agent.read_document)
        self.assertEqual(tool.name, "read_document")
        self.assertEqual(set(tool.args), {"source_path", "start", "end"})
        self.assertIn("Args:", agent.read_document.__doc__ or "")

    def test_agent_honors_an_explicit_max_iterations_override(self) -> None:
        settings = replace(_environment_settings(CHATDKU_MAX_ITERATIONS="6"), index_dir=Path("."))
        with mock.patch("chatdku.agent.configure_dspy", return_value=settings):
            agent = Agent(harness_settings=settings, max_iterations=3)
        self.assertEqual(agent.planner.max_iterations, 3)

    def test_agent_reset_clears_planner_trajectory_summary(self) -> None:
        settings = replace(_environment_settings(), index_dir=Path("."))
        with mock.patch("chatdku.agent.configure_dspy", return_value=settings):
            agent = Agent(harness_settings=settings)
        agent.planner.trajectory_summary = "stale summary"
        agent.reset()
        self.assertEqual(agent.planner.trajectory_summary, "")


if __name__ == "__main__":
    unittest.main()
