"""Offline unit tests for deterministic source cataloging and citations."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

import dspy

from chatdku.agent import Agent
from chatdku.config import Settings
from chatdku.modules.citations import (
    SourceReference,
    extract_sources,
    format_source_catalog,
    validate_and_append_sources,
)
from chatdku.modules.conversation_memory import ConversationMemory
from chatdku.modules.planner import Planner


SEARCH_OBSERVATION = (
    "Source: ug_bulletin_2025-2026.pdf\n"
    "Location: Page 117 of 435\n"
    "Section: Part 10: Majors and Courses > Behavioral Science / Neuroscience\n"
    "Score: 0.6535\n\n"
    "Divisional Foundation Courses...\n\n"
    "---\n\n"
    "Source: Advising FAQ (12-19-24 Update).docx\n"
    "Location: Section 18 of 20 (Academic Recognition and Honors)\n"
    "Section: Academic Recognition and Honors: > How do I get on the Dean's List?\n"
    "Score: 0.6985\n\n"
    "Earn a term GPA in the highest one-third."
)

READ_OBSERVATION = (
    "Source: ug_bulletin_2025-2026.pdf\n\n"
    "=== Page 117 of 435 ===\n"
    "Heading: Part 10: Majors and Courses > Behavioral Science / Neuroscience\n\n"
    "Full page 117 text.\n\n"
    "=== Page 118 of 435 ===\n"
    "Heading: Part 10: Majors and Courses > Behavioral Science / Neuroscience > Electives\n\n"
    "Full page 118 text."
)

READ_SECTION_OBSERVATION = (
    "Source: Advising FAQ (12-19-24 Update).docx\n\n"
    "=== Section 3 of 20 — Declare or Change a Major ===\n"
    "Heading: Declare or Change a Major:\n\n"
    "You may declare a major in the spring term of your sophomore year."
)


def _offline_settings() -> Settings:
    env = {
        "CHATDKU_EMBEDDING_PROVIDER": "local",
        "CHATDKU_LOCAL_EMBEDDING_MODEL": "test-embedding-model",
    }
    missing_env = Path(tempfile.mkdtemp()) / "missing.env"
    with mock.patch.dict(os.environ, env, clear=True):
        return Settings.from_environment(env_file=missing_env)


class SourceExtractionTests(unittest.TestCase):
    def test_extracts_and_deduplicates_across_search_and_read_document(self) -> None:
        events = [
            {"tool_name": "vector_search", "tool_args": {}, "observation": SEARCH_OBSERVATION},
            {"tool_name": "read_document", "tool_args": {}, "observation": READ_OBSERVATION},
            {"tool_name": "finish", "tool_args": {}, "observation": "Completed."},
        ]
        sources = extract_sources(events)
        # Page 117 appeared in both vector_search and read_document, so it must
        # merge into one entry rather than duplicating in the catalog.
        self.assertEqual(len(sources), 3)
        self.assertEqual(sources[0].index, 1)
        self.assertEqual(sources[0].source_path, "ug_bulletin_2025-2026.pdf")
        self.assertEqual(sources[0].location, "Page 117 of 435")
        self.assertEqual(sources[1].source_path, "Advising FAQ (12-19-24 Update).docx")
        self.assertEqual(sources[1].location, "Section 18 of 20 (Academic Recognition and Honors)")
        self.assertEqual(sources[2].source_path, "ug_bulletin_2025-2026.pdf")
        self.assertEqual(sources[2].location, "Page 118 of 435")

    def test_accepts_json_trajectory_string_and_ignores_errors(self) -> None:
        trajectory = json.dumps(
            [
                {
                    "tool_name": "read_document",
                    "observation": "Unknown source_path 'bad.pdf'. Valid source_path values:\n- a.pdf",
                },
                {"tool_name": "read_document", "observation": READ_SECTION_OBSERVATION},
            ]
        )
        sources = extract_sources(trajectory)
        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0].location, "Section 3 of 20 (Declare or Change a Major)")
        # Heading equals the section label (ignoring trailing colon), so format_entry
        # should not repeat "(Declare or Change a Major:)" redundantly.
        rendered = sources[0].format_entry()
        self.assertEqual(
            rendered,
            "[1] Advising FAQ (12-19-24 Update).docx — Section 3 of 20 (Declare or Change a Major)",
        )

    def test_formats_empty_catalog_cleanly(self) -> None:
        self.assertEqual(format_source_catalog([]), "No indexed sources available.")


class CitationValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = [
            SourceReference(1, "ug_bulletin_2025-2026.pdf", "Page 6 of 435"),
            SourceReference(2, "ug_bulletin_2025-2026.pdf", "Page 117 of 435", "Behavioral Science / Neuroscience"),
            SourceReference(3, "Advising FAQ (12-19-24 Update).docx", "Section 18 of 20 (Academic Recognition and Honors)"),
        ]

    def test_renumbers_valid_citations_and_appends_only_cited_sources(self) -> None:
        raw = "Dean's List requires a top-third GPA [3]. Neuroscience requires BIOL 110 [2]."
        result = validate_and_append_sources(raw, self.catalog)

        self.assertEqual(result.invalid_indices, ())
        self.assertEqual([s.source_path for s in result.cited_sources], [
            "Advising FAQ (12-19-24 Update).docx",
            "ug_bulletin_2025-2026.pdf",
        ])
        self.assertIn("top-third GPA [1].", result.response)
        self.assertIn("BIOL 110 [2].", result.response)
        self.assertIn("Sources:\n[1] Advising FAQ (12-19-24 Update).docx — Section 18 of 20", result.response)
        self.assertIn("[2] ug_bulletin_2025-2026.pdf — Page 117 of 435 (Behavioral Science / Neuroscience)", result.response)
        # Uncited source #1 (Page 6) must not leak into the Sources footer.
        self.assertNotIn("Page 6 of 435", result.response)

    def test_strips_hallucinated_indices_and_handles_combined_brackets(self) -> None:
        raw = "Requirements include BIOL 110 [2, 9] and extra credit [0]. See [DKU](https://dku.edu.cn)."
        result = validate_and_append_sources(raw, self.catalog)

        self.assertEqual(result.invalid_indices, (9, 0))
        self.assertIn("BIOL 110 [1] and extra credit.", result.response)
        # Markdown links must remain untouched.
        self.assertIn("[DKU](https://dku.edu.cn)", result.response)
        self.assertNotIn("[9]", result.response)
        self.assertNotIn("[0]", result.response)

    def test_strips_model_generated_trailing_sources_block_before_appending(self) -> None:
        raw = (
            "Complete 16 graded credits [3].\n\n"
            "**Sources:**\n"
            "- [3] Advising FAQ\n"
        )
        result = validate_and_append_sources(raw, self.catalog)
        self.assertEqual(result.response.count("Sources:"), 1)
        self.assertIn("Complete 16 graded credits [1].", result.response)
        self.assertIn("[1] Advising FAQ (12-19-24 Update).docx", result.response)

    def test_leaves_uncited_response_without_fabricated_footer(self) -> None:
        raw = "Please specify whether you mean undergraduate or graduate policies."
        result = validate_and_append_sources(raw, self.catalog)
        self.assertEqual(result.cited_sources, ())
        self.assertEqual(result.invalid_indices, ())
        self.assertEqual(result.response, raw)


class PlannerAndAgentCitationWiringTests(unittest.TestCase):
    def test_planner_preserves_evicted_tool_events_for_citation_extraction(self) -> None:
        big_search = SEARCH_OBSERVATION + "\n" + ("padding " * 2_200)

        def stub_search() -> str:
            return big_search

        def stub_read() -> str:
            return READ_OBSERVATION

        planner = Planner([stub_search, stub_read], max_iterations=4)
        decisions = ["stub_search", "stub_read", "finish"]
        planner.predict = lambda **kwargs: types.SimpleNamespace(
            next_thought="step",
            next_tool_name=decisions.pop(0) if decisions else "finish",
            next_tool_args={},
        )
        planner.summarizer = lambda **kwargs: types.SimpleNamespace(new_summary="summary")

        plan = planner("question", ConversationMemory())
        # ``stub_search`` was evicted from ``plan.trajectory`` because it exceeded
        # 16,000 chars, yet ``plan.tool_events`` preserves it so Advising FAQ is
        # still available as a verified citation source.
        sources = extract_sources(plan.tool_events)
        paths = {source.source_path for source in sources}
        self.assertIn("Advising FAQ (12-19-24 Update).docx", paths)
        self.assertIn("ug_bulletin_2025-2026.pdf", paths)

    def test_agent_appends_verified_citations_on_allow_and_omits_on_refusal(self) -> None:
        settings = replace(_offline_settings(), index_dir=Path("."))
        with mock.patch("chatdku.agent.configure_dspy", return_value=settings):
            agent = Agent(harness_settings=settings, rewrite_query=False)

        fake_events = [
            {"tool_name": "read_document", "tool_args": {"source_path": "ug_bulletin_2025-2026.pdf", "start": 117, "end": 118}, "observation": READ_OBSERVATION}
        ]
        agent.planner = lambda msg, mem: dspy.Prediction(
            trajectory=json.dumps(fake_events),
            summary="",
            tool_events=fake_events,
        )
        agent.program_gate = lambda q, t, s: types.SimpleNamespace(
            allow=True, decision="ALLOW", guardrail="Stay grounded.", safe_response=""
        )
        captured_sources: list[str] = []

        def fake_synthesizer(msg, **kwargs):
            captured_sources.append(kwargs["available_sources"])
            return dspy.Prediction(response="BIOL 110 is required [1] and electives follow [2][9].")

        agent.synthesizer = fake_synthesizer
        allowed = agent("What courses are required?")
        self.assertEqual(len(captured_sources), 1)
        self.assertIn("[1] ug_bulletin_2025-2026.pdf — Page 117 of 435", captured_sources[0])
        self.assertEqual(allowed.invalid_citations, [9])
        self.assertEqual(len(allowed.citations), 2)
        self.assertIn("Sources:\n[1] ug_bulletin_2025-2026.pdf — Page 117 of 435", allowed.response)
        self.assertNotIn("[9]", allowed.response)

        # Refusals must not attach a Sources footer.
        agent.program_gate = lambda q, t, s: types.SimpleNamespace(
            allow=False,
            decision="INSUFFICIENT",
            guardrail="",
            safe_response="I do not have enough evidence to answer.",
        )
        refused = agent("What is 2028 tuition?")
        self.assertEqual(refused.citations, [])
        self.assertEqual(refused.invalid_citations, [])
        self.assertNotIn("Sources:", refused.response)


if __name__ == "__main__":
    unittest.main()
