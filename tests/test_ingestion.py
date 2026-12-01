"""Offline unit tests for structured ingestion, cleaning, and chunking.

Every test here runs without a model, a network call, or the real documents in
``data/``: PDF pages and DOCX packages are synthesized so the assertions stay
deterministic and fast.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile

from llama_index.core.utils import get_tokenizer

from chatdku.ingestion.chunker import chunk_parsed_sources
from chatdku.ingestion.document_store import (
    DOCUMENT_STORE_NAME,
    load_document_store,
    write_document_store,
)
from chatdku.ingestion.loader import SourceFile
from chatdku.ingestion.manifest import MANIFEST_NAME, write_manifest
from chatdku.ingestion.parser import (
    DocumentUnit,
    ParsedSource,
    TextBlock,
    _looks_kerning_broken,
    _page_text,
    _fragment_pairs,
    _parse_docx,
    _parse_markdown,
    clean_text,
    parse_source,
)


DOCX_BODY = """    <w:p><w:pPr><w:pStyle w:val="Heading4"/></w:pPr><w:r><w:t>Declare or Change a Major:</w:t></w:r></w:p>
    <w:p><w:pPr><w:pStyle w:val="Heading6"/></w:pPr><w:r><w:t>When can I declare a major?</w:t></w:r></w:p>
    <w:p><w:r><w:t>You may declare a major in the Spring term of your sophomore year.</w:t></w:r></w:p>
    <w:p><w:pPr><w:pStyle w:val="Heading6"/></w:pPr><w:r><w:t>What is the process?</w:t></w:r></w:p>
    <w:p><w:r><w:t>Prepare to declare, then meet your advisor.</w:t></w:r></w:p>
    <w:tbl>
      <w:tr><w:tc><w:p><w:r><w:t>Deadline</w:t></w:r></w:p></w:tc>
            <w:tc><w:p><w:r><w:t>Spring semester</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>Form</w:t></w:r></w:p></w:tc>
            <w:tc><w:p><w:r><w:t>Major declaration form</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
    <w:p><w:pPr><w:pStyle w:val="Heading4"/></w:pPr><w:r><w:t>Graduation:</w:t></w:r></w:p>
    <w:p><w:r><w:t>Apply to graduate in your final year.</w:t></w:r></w:p>
"""

DOCX_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">\n'
    "  <w:body>\n"
    f"{DOCX_BODY}"
    "  </w:body>\n"
    "</w:document>\n"
)


def _source(path: Path, relative_path: str | None = None) -> SourceFile:
    return SourceFile(
        path=path,
        relative_path=relative_path or path.name,
        sha256="0" * 64,
        size_bytes=path.stat().st_size if path.exists() else 0,
    )


def _write_docx(path: Path, document_xml: str) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", document_xml)


class StubPage:
    """Minimal stand-in for a pypdf page with a controllable text mode."""

    def __init__(self, plain: str, layout: str | None = None, layout_error: Exception | None = None):
        self.plain = plain
        self.layout = layout
        self.layout_error = layout_error
        self.calls: list[str | None] = []

    def extract_text(self, extraction_mode: str | None = None) -> str:
        self.calls.append(extraction_mode)
        if extraction_mode == "layout":
            if self.layout_error:
                raise self.layout_error
            return self.layout or ""
        return self.plain


class CleanTextTests(unittest.TestCase):
    def test_normalizes_nbsp_and_control_characters(self) -> None:
        cleaned = clean_text("Credit\u00a0hours\u202frequired\x00.\nKeep\tthis.")
        self.assertEqual(cleaned, "Credit hours required.\nKeep\tthis.")

    def test_removes_standalone_back_to_toc_variants(self) -> None:
        text = "Course list\nBack to TOC\n1 1 7\nBacktoTOC\nBehavioral Science"
        cleaned = clean_text(text)
        self.assertNotIn("Back to TOC", cleaned)
        self.assertNotIn("BacktoTOC", cleaned.replace(" ", ""))
        self.assertIn("Course list", cleaned)
        self.assertIn("Behavioral Science", cleaned)

    def test_keeps_back_to_toc_when_not_standalone(self) -> None:
        cleaned = clean_text("Use Back to TOC links in the header.")
        self.assertIn("Back to TOC", cleaned)

    def test_folds_dot_leaders_but_preserves_decimals_and_ellipsis(self) -> None:
        cleaned = clean_text(
            "Behavioral Science / Neuroscience...........117\n"
            "Minimum GPA of 3.5 GPA required.\n"
            "Wait ... and see.\n"
            "Spaced . . . . . leaders 42"
        )
        self.assertNotRegex(cleaned, r"\.{5,}")
        self.assertIn("3.5 GPA", cleaned)
        self.assertIn("Wait ... and see.", cleaned)
        self.assertIn("42", cleaned)

    def test_collapses_excess_whitespace_and_blank_lines(self) -> None:
        cleaned = clean_text("A    b\n\n\n\nC")
        self.assertEqual(cleaned, "A b\n\nC")


class PdfExtractionTests(unittest.TestCase):
    def test_detects_kerning_broken_page(self) -> None:
        broken = "Beha vio ra l Science / Neuro scien ce ..... 1 1 7"
        self.assertTrue(_looks_kerning_broken(broken))
        self.assertFalse(_looks_kerning_broken("Behavioral Science / Neuroscience ..... 117"))
        self.assertFalse(_looks_kerning_broken("Courses begin on August 25, 2025."))

    def test_detects_a_single_split_word_using_corpus_vocabulary(self) -> None:
        # A body page can split just one word in the middle with both halves
        # long enough to look like words ("Dece mber"), so neither the digit
        # test nor the single-letter ratio fires. The fragment-pair signal has
        # to catch it, and only when the joined form is known vocabulary.
        text = "Dece mber 12 Friday. Extended requirements for Class of 2029 starts."
        self.assertFalse(_looks_kerning_broken(text))
        self.assertTrue(_looks_kerning_broken(text, frozenset({"december", "friday"})))

    def test_fragment_pairs_ignore_real_words_and_short_words(self) -> None:
        vocabulary = frozenset({"classes", "december", "the", "case"})
        # "case s" and "in a" must not count: one fragment is a real word, the
        # other is too short to be a split half.
        self.assertEqual(_fragment_pairs("In a case s study", vocabulary), 0)
        self.assertEqual(_fragment_pairs("Dece mber 12", vocabulary), 1)
        self.assertEqual(_fragment_pairs("Dece mber 12", frozenset()), 0)

    def test_uses_plain_text_when_it_is_clean(self) -> None:
        page = StubPage(plain="Courses begin on August 25, 2025 and end in December.")
        text, used_layout = _page_text(page, "doc.pdf", 118)
        self.assertFalse(used_layout)
        self.assertEqual(page.calls, [None])
        self.assertIn("Courses begin", text)

    def test_falls_back_to_layout_when_plain_is_kerning_broken(self) -> None:
        plain = "Beha vio ra l Science / Neuro scien ce ..... 1 1 7"
        layout = "Behavioral Science / Neuroscience.....117"
        page = StubPage(plain=plain, layout=layout)
        text, used_layout = _page_text(page, "doc.pdf", 7)
        self.assertTrue(used_layout)
        self.assertEqual(page.calls, [None, "layout"])
        self.assertIn("Behavioral Science", text)

    def test_rejects_layout_that_glues_words(self) -> None:
        plain = "Beha vio ra l Science / Neuro scien ce ..... 1 1 7"
        glued = "yearinwhichyoumatriculatedsomeofthecoursesbelowmaybe"
        page = StubPage(plain=plain, layout=glued)
        text, used_layout = _page_text(page, "doc.pdf", 118)
        self.assertFalse(used_layout)
        self.assertIn("Beha vio ra l", text)

    def test_returns_plain_text_when_layout_raises(self) -> None:
        plain = "Beha vio ra l Science / Neuro scien ce ..... 1 1 7"
        page = StubPage(plain=plain, layout_error=RuntimeError("boom"))
        text, used_layout = _page_text(page, "doc.pdf", 7)
        self.assertFalse(used_layout)
        self.assertIn("Beha vio ra l", text)


class DocxParsingTests(unittest.TestCase):
    def test_parses_headings_and_tables_in_document_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "faq.docx"
            _write_docx(path, DOCX_XML)
            parsed = _parse_docx(_source(path))

        self.assertEqual(parsed.unit_type, "section")
        self.assertEqual(parsed.parser, "docx-xml")
        self.assertTrue(parsed.has_structure)
        self.assertEqual([unit.unit_label for unit in parsed.units], ["Declare or Change a Major", "Graduation"])

        major = parsed.units[0]
        # Heading4 is the highest level present, so it becomes the section
        # boundary; Heading6 questions stay intact as blocks inside it.
        self.assertEqual(major.heading_path, "Declare or Change a Major:")
        self.assertEqual(
            [block.heading_path for block in major.blocks],
            [
                "Declare or Change a Major: > When can I declare a major?",
                "Declare or Change a Major: > What is the process?",
            ],
        )
        self.assertIn("Spring term of your sophomore year", major.text)
        # The table belongs to the section and keeps its row structure.
        self.assertIn("Deadline | Spring semester", major.text)
        self.assertIn("Form | Major declaration form", major.text)

    def test_treats_an_overlong_styled_paragraph_as_body_text(self) -> None:
        # Word files can carry a heading style on a closing sentence. A 144-char
        # paragraph styled Heading4 must not open a one-sentence section.
        note = (
            "For detailed academic policies or course information, please refer to the "
            "DKU Undergraduate Bulletin, located on the Registrar Office Website."
        )
        body = (
            DOCX_BODY
            + f'<w:p><w:pPr><w:pStyle w:val="Heading4"/></w:pPr><w:r><w:t>{note}</w:t></w:r></w:p>'
        )
        xml = DOCX_XML.split("<w:body>")[0] + f"<w:body>{body}</w:body></w:document>"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "faq.docx"
            _write_docx(path, xml)
            parsed = _parse_docx(_source(path))

        self.assertEqual(
            [unit.unit_label for unit in parsed.units],
            ["Declare or Change a Major", "Graduation"],
        )
        # The sentence still survives - it joins the preceding section's body.
        self.assertIn("For detailed academic policies", parsed.units[-1].text)

    def test_splits_oversized_sections_at_block_boundaries(self) -> None:
        blocks = "".join(
            f'<w:p><w:pPr><w:pStyle w:val="Heading6"/></w:pPr>'
            f"<w:r><w:t>Question {index}?</w:t></w:r></w:p>"
            f"<w:p><w:r><w:t>{'answer ' * 260}</w:t></w:r></w:p>"
            for index in range(3)
        )
        body = (
            '<w:p><w:pPr><w:pStyle w:val="Heading4"/></w:pPr><w:r><w:t>Long Section:</w:t></w:r></w:p>'
            + blocks
        )
        xml = DOCX_XML.split("<w:body>")[0] + f"<w:body>{body}</w:body></w:document>"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "long.docx"
            _write_docx(path, xml)
            parsed = _parse_docx(_source(path))

        self.assertGreater(len(parsed.units), 1)
        self.assertIn("(Part 1)", parsed.units[0].unit_label)
        self.assertIn("(Part 2)", parsed.units[1].unit_label)
        # Every split part keeps whole blocks and stays under the read budget.
        for unit in parsed.units:
            self.assertLessEqual(len(unit.text), 4_600)
            for block in unit.blocks:
                self.assertTrue(block.text.startswith("Question") or block.text.startswith("answer"))

    def test_falls_back_to_paragraph_grouping_without_headings(self) -> None:
        body = "".join(
            f"<w:p><w:r><w:t>Paragraph {index} {'text ' * 60}</w:t></w:r></w:p>" for index in range(12)
        )
        xml = DOCX_XML.split("<w:body>")[0] + f"<w:body>{body}</w:body></w:document>"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "flat.docx"
            _write_docx(path, xml)
            parsed = _parse_docx(_source(path))

        self.assertFalse(parsed.has_structure)
        self.assertEqual(parsed.parser, "docx-xml")
        self.assertGreater(len(parsed.units), 1)
        for unit in parsed.units:
            self.assertLessEqual(len(unit.text), 2_600)
            self.assertIn("Paragraph", unit.text)

    def test_falls_back_to_docx2txt_when_xml_is_malformed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.docx"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("word/document.xml", "this is not xml <<<")
            with mock.patch(
                "docx2txt.process",
                return_value="First paragraph.\n\nSecond paragraph.",
            ) as process:
                parsed = _parse_docx(_source(path))

        process.assert_called_once()
        self.assertEqual(parsed.parser, "docx2txt")
        self.assertFalse(parsed.has_structure)
        self.assertEqual(parsed.units[0].unit_label, "Section 1")
        self.assertIn("First paragraph.", parsed.units[0].text)


class MarkdownParsingTests(unittest.TestCase):
    def test_parses_heading_hierarchy_and_ignores_fenced_code(self) -> None:
        content = (
            "# Handbook\n\nIntro prose.\n\n"
            "## Registration\n\nRegister in week one.\n\n"
            "```bash\n# not a heading\n## also not a heading\n```\n\n"
            "### Deadlines\n\nAdd/drop closes on Friday.\n\n"
            "## Graduation\n\nApply in your final year.\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "guide.md"
            path.write_text(content, encoding="utf-8")
            parsed = _parse_markdown(_source(path))

        self.assertTrue(parsed.has_structure)
        self.assertEqual(parsed.parser, "markdown")
        self.assertEqual(
            [unit.unit_label for unit in parsed.units],
            ["Introduction", "Registration", "Graduation"],
        )
        blocks = {(block.heading_path, block.text[:24]) for unit in parsed.units for block in unit.blocks}
        # A sub-heading opens its own block, with the heading text kept inline so
        # the chunk reads as "Deadlines / Add/drop closes on Friday.".
        self.assertIn(("Handbook > Registration > Deadlines", "Deadlines\n\nAdd/drop clos"), blocks)
        # Fenced code stayed inside the Registration body and its "#" lines did
        # not become headings.
        registration = parsed.units[1]
        self.assertIn("# not a heading", registration.text)
        self.assertFalse(any("not a heading" in unit.heading_path for unit in parsed.units))

    def test_groups_paragraphs_when_markdown_has_no_headings(self) -> None:
        content = "\n\n".join(f"Paragraph {index} {'text ' * 400}" for index in range(5))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "flat.md"
            path.write_text(content, encoding="utf-8")
            parsed = _parse_markdown(_source(path))

        self.assertFalse(parsed.has_structure)
        self.assertGreater(len(parsed.units), 1)
        self.assertTrue(all(unit.unit_label.startswith("Section ") for unit in parsed.units))


class ChunkerTests(unittest.TestCase):
    def _parsed_source(self) -> ParsedSource:
        source = SourceFile(
            path=Path("faq.docx"),
            relative_path="faq.docx",
            sha256="a" * 64,
            size_bytes=1234,
        )
        units = (
            DocumentUnit(
                source_path=source.relative_path,
                unit_type="section",
                unit_index=1,
                unit_label="Declare or Change a Major",
                heading_path="Declare or Change a Major:",
                text="When can I declare a major?\n\nYou may declare in the spring.\n\nWhat is the process?\n\nMeet your advisor.",
                blocks=(
                    TextBlock("Declare or Change a Major: > When can I declare a major?", "When can I declare a major?\n\nYou may declare in the spring."),
                    TextBlock("Declare or Change a Major: > What is the process?", "What is the process?\n\nMeet your advisor."),
                ),
            ),
            DocumentUnit(
                source_path=source.relative_path,
                unit_type="section",
                unit_index=2,
                unit_label="Graduation",
                heading_path="Graduation:",
                text="Apply in your final year.\n\n12",
                blocks=(
                    TextBlock("Graduation:", "Apply in your final year."),
                    TextBlock("Graduation:", "12"),
                ),
            ),
        )
        return ParsedSource(
            source=source,
            unit_type="section",
            parser="docx-xml",
            has_structure=True,
            empty_units=0,
            units=units,
        )

    def test_keeps_cohesive_blocks_whole_and_labels_them(self) -> None:
        nodes, counts = chunk_parsed_sources([self._parsed_source()], chunk_size=512, chunk_overlap=64)
        self.assertEqual(counts, {"faq.docx": 3})
        question = [node for node in nodes if "When can I declare a major?" in node.text]
        self.assertEqual(len(question), 1)
        self.assertIn("You may declare in the spring.", question[0].text)
        self.assertEqual(
            question[0].metadata["section_heading"],
            "Declare or Change a Major: > When can I declare a major?",
        )

    def test_prepends_header_to_node_text_only(self) -> None:
        parsed = self._parsed_source()
        nodes, _ = chunk_parsed_sources([parsed], chunk_size=512, chunk_overlap=64)
        self.assertTrue(all(node.text.startswith("[faq.docx | Section ") for node in nodes))

        with tempfile.TemporaryDirectory() as directory:
            index_dir = Path(directory)
            write_document_store(index_dir, "chatdku", [parsed])
            stored = load_document_store(index_dir)["documents"]["faq.docx"]

        # The document store keeps the original, unprefixed unit text.
        self.assertEqual(stored["text"] if "text" in stored else stored["units"][0]["text"], parsed.units[0].text)
        self.assertNotIn("[faq.docx", stored["units"][0]["text"])
        self.assertEqual(stored["total_units"], 2)

    def test_attaches_unified_metadata_and_page_labels_only_for_pages(self) -> None:
        parsed = self._parsed_source()
        nodes, _ = chunk_parsed_sources([parsed], chunk_size=512, chunk_overlap=64)
        required = {
            "source_path",
            "source_sha256",
            "source_size_bytes",
            "file_name",
            "unit_type",
            "unit_index",
            "unit_label",
            "total_units",
            "section_heading",
        }
        for node in nodes:
            self.assertTrue(required.issubset(node.metadata))
            self.assertEqual(node.metadata["source_path"], "faq.docx")
            self.assertEqual(node.metadata["total_units"], 2)
            self.assertNotIn("page_label", node.metadata)

        page_source = SourceFile(
            path=Path("bulletin.pdf"),
            relative_path="bulletin.pdf",
            sha256="b" * 64,
            size_bytes=99,
        )
        page_parsed = ParsedSource(
            source=page_source,
            unit_type="page",
            parser="pypdf",
            has_structure=True,
            empty_units=0,
            units=(
                DocumentUnit(
                    source_path="bulletin.pdf",
                    unit_type="page",
                    unit_index=20,
                    unit_label="20",
                    heading_path="Part 3: The Curriculum > Degree Requirements",
                    text="Common Core courses require 12 credits.",
                    blocks=(TextBlock("Part 3: The Curriculum > Degree Requirements", "Common Core courses require 12 credits."),),
                ),
            ),
        )
        page_nodes, _ = chunk_parsed_sources([page_parsed], chunk_size=512, chunk_overlap=64)
        self.assertEqual(page_nodes[0].metadata["page_label"], "20")
        self.assertIn("Page 20/1", page_nodes[0].text)

    def test_drops_pure_noise_fragments(self) -> None:
        nodes, _ = chunk_parsed_sources([self._parsed_source()], chunk_size=512, chunk_overlap=64)
        # "12" is a page-number scrap too short to stand alone: it is absorbed
        # into the chunk before it, never emitted as its own node.
        self.assertEqual(len(nodes), 3)
        graduation = [node for node in nodes if "Apply in your final year." in node.text]
        self.assertEqual(len(graduation), 1)
        # Merged, not dropped: the scrap stays with its own unit's text.
        self.assertIn("\n\n12", graduation[0].text)

    def test_splits_oversized_block_within_token_budget(self) -> None:
        source = SourceFile(path=Path("big.txt"), relative_path="big.txt", sha256="c" * 64, size_bytes=10)
        long_text = " ".join(f"Sentence {index} explains the policy in detail." for index in range(400))
        parsed = ParsedSource(
            source=source,
            unit_type="section",
            parser="plain",
            has_structure=False,
            empty_units=0,
            units=(
                DocumentUnit(
                    source_path="big.txt",
                    unit_type="section",
                    unit_index=1,
                    unit_label="Section 1",
                    heading_path="",
                    text=long_text,
                    blocks=(TextBlock("", long_text),),
                ),
            ),
        )
        nodes, _ = chunk_parsed_sources([parsed], chunk_size=512, chunk_overlap=64)
        tokenizer = get_tokenizer()
        self.assertGreater(len(nodes), 1)
        for node in nodes:
            self.assertLessEqual(len(tokenizer(node.text)), 512)


class DocumentStoreAndManifestTests(unittest.TestCase):
    def _parsed_source(self) -> ParsedSource:
        source = _source(Path("faq.docx")) if Path("faq.docx").exists() else SourceFile(
            path=Path("faq.docx"),
            relative_path="faq.docx",
            sha256="d" * 64,
            size_bytes=42,
        )
        return ParsedSource(
            source=source,
            unit_type="section",
            parser="docx-xml",
            has_structure=True,
            empty_units=0,
            units=(
                DocumentUnit(
                    source_path="faq.docx",
                    unit_type="section",
                    unit_index=1,
                    unit_label="General Advising",
                    heading_path="General Advising:",
                    text="Prepare for your appointment.",
                    blocks=(TextBlock("General Advising:", "Prepare for your appointment."),),
                ),
            ),
        )

    def test_writes_and_loads_versioned_document_store(self) -> None:
        parsed = self._parsed_source()
        with tempfile.TemporaryDirectory() as directory:
            index_dir = Path(directory)
            path = write_document_store(index_dir, "chatdku", [parsed])
            self.assertEqual(path.name, DOCUMENT_STORE_NAME)
            self.assertFalse(path.with_suffix(".tmp").exists())
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["version"], 1)
            self.assertEqual(payload["collection"], "chatdku")
            document = payload["documents"]["faq.docx"]
            self.assertEqual(document["unit"], "section")
            self.assertEqual(document["total_units"], 1)
            self.assertEqual(document["units"][0]["label"], "General Advising")
            self.assertEqual(document["units"][0]["text"], "Prepare for your appointment.")
            self.assertEqual(load_document_store(index_dir)["version"], 1)

    def test_manifest_records_quality_fields(self) -> None:
        parsed = self._parsed_source()
        with tempfile.TemporaryDirectory() as directory:
            index_dir = Path(directory)
            path = write_manifest(
                index_dir,
                "chatdku",
                [parsed],
                {"faq.docx": 2},
                document_count=1,
                chunk_count=2,
            )
            self.assertEqual(path.name, MANIFEST_NAME)
            payload = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(payload["chunk_count"], 2)
        self.assertEqual(payload["document_store"], DOCUMENT_STORE_NAME)
        entry = payload["source_files"][0]
        self.assertEqual(entry["path"], "faq.docx")
        self.assertEqual(entry["unit_type"], "section")
        self.assertEqual(entry["unit_count"], 1)
        self.assertEqual(entry["chunk_count"], 2)
        self.assertEqual(entry["empty_units"], 0)
        self.assertTrue(entry["has_structure"])
        self.assertEqual(entry["parser"], "docx-xml")
        # Backwards-compatible fields survive for existing readers.
        self.assertIn("sha256", entry)
        self.assertIn("size_bytes", entry)
        self.assertIn("created_at", payload)
        self.assertIn("document_count", payload)


class ParseDispatchTests(unittest.TestCase):
    def test_dispatches_plain_text_through_paragraph_grouping(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "notes.txt"
            path.write_text("First paragraph.\n\nSecond paragraph.", encoding="utf-8")
            parsed = parse_source(_source(path))

        self.assertEqual(parsed.parser, "plain")
        self.assertFalse(parsed.has_structure)
        self.assertEqual(parsed.units[0].unit_type, "section")
        self.assertIn("First paragraph.", parsed.units[0].text)


if __name__ == "__main__":
    unittest.main()
