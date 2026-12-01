"""Format-aware parsing of source files into ordered, cleaned document units.

The original ingestion path handed raw files to LlamaIndex, which flattened Word
headings, ignored PDF bookmarks, and kept repeated layout noise (dot leaders,
"Back to TOC" running headers, kerning-split words). This module extracts the
structure the source already has - PDF bookmarks, Word heading styles, Markdown
headings - so the chunker can keep semantic boundaries and label every chunk
with a real page number or section heading.

Every parser degrades to a simple paragraph grouping when structure is missing:
an unreadable outline, a DOCX without heading styles, or a plain text file must
never fail ingestion outright.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections import Counter, defaultdict
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Iterable
import zipfile
from xml.etree import ElementTree

from llama_index.core import SimpleDirectoryReader
from pypdf import PdfReader

if TYPE_CHECKING:
    from .loader import SourceFile


logger = logging.getLogger(__name__)

# Character budgets are used by the parsers because they describe how much
# original text fits in one readable unit (see read_document's character cap),
# while the chunker works in LlamaIndex token budgets.
SECTION_CHAR_TARGET = 2_500
SECTION_CHAR_LIMIT = 4_500

# ``\xa0`` (NBSP) and ``\u202f`` (narrow NBSP) appear in PDF and Word output.
# Control characters other than tab/newline are layout artifacts; ``\ufeff`` is
# a stray BOM. ``\x0b``/``\x0c`` are vertical tab/form feed and behave like a
# line break for our purposes.
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufeff]")
_INVISIBLE_SPACES = re.compile(r"[\xa0\u202f]")
_NAVIGATION_HEADER = re.compile(r"(?im)^[ \t]*back[ \t]*to[ \t]*toc[ \t]*$")
# Five or more dots, optionally separated by spaces/tabs. Horizontal whitespace
# is used instead of ``\s`` so the fold never swallows a line break. Three dots
# ("...") and decimals ("3.5") stay untouched because both alternatives need at
# least five dots.
_DOT_LEADER = re.compile(r"\.{5,}|(?:\.(?:[ \t]*)){5,}")
_HORIZONTAL_SPACE = re.compile(r"[ \t]{2,}")
_EXCESS_NEWLINES = re.compile(r"\n{3,}")
_EMPTY_LINE_SPACE = re.compile(r"[ \t]+\n")

# Kerning-split text (pypdf's plain mode on some pages) shows up as single
# letters floating between words ("Beha vio ra l Science") or spaced-out digits
# ("1 1 7"). Both signals are measured empirically against the 435-page
# Bulletin: page 7 has 32 spaced digit groups and 117 single letters.
_SPACED_DIGITS = re.compile(r"\b\d(?:[ \t]\d){2,}\b")
_SINGLE_LETTER = re.compile(r"(?<![A-Za-z])([A-Za-z])(?![A-Za-z])")
_ALPHA_TOKENS = re.compile(r"[A-Za-z]+")
# pypdf's layout mode can remove spaces entirely ("yearinwhichyoumatriculated").
# A 25+ letter run is never a real word in these documents.
_GLUED_WORD = re.compile(r"[A-Za-z]{25,}")
# A word split by kerning shows up as two fragments that are not themselves
# words ("classe s", "Dece mber"). Page 433 of the Bulletin splits only 10% of
# its tokens that way, so the single-letter ratio above never fires there; the
# fragment pair test does.
_WORD = re.compile(r"[A-Za-z]{2,}")
_WORD_PAIR = re.compile(r"([A-Za-z]{2,})[ \t]+([A-Za-z]{2,})")
# A word must appear this often before it counts as vocabulary. Rare words are
# left out because a split fragment can be a legitimate rare word.
_VOCAB_MIN_COUNT = 4


@dataclass(frozen=True, slots=True)
class TextBlock:
    """A cohesive span of text inside a document unit.

    ``heading_path`` is the full heading trail that applies to the span, e.g.
    ``"Declare or Change a Major > When can I declare a major?"``. The chunker
    never splits inside a block unless the block itself is over budget.
    """

    heading_path: str
    text: str


@dataclass(frozen=True, slots=True)
class DocumentUnit:
    """One addressable unit: a PDF page or a section of another document."""

    source_path: str
    unit_type: str
    unit_index: int
    unit_label: str
    heading_path: str
    text: str
    blocks: tuple[TextBlock, ...] = ()


@dataclass(frozen=True, slots=True)
class ParsedSource:
    """The parsed, cleaned representation of one source file."""

    source: "SourceFile"
    unit_type: str
    parser: str
    has_structure: bool
    empty_units: int
    units: tuple[DocumentUnit, ...]


def clean_text(text: str) -> str:
    """Remove deterministic layout noise without touching real content.

    The cleaning steps are conservative on purpose: only five or more
    consecutive dots are folded (so ``3.5 GPA`` and ``...`` survive), and the
    navigation header must occupy a whole line.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _INVISIBLE_SPACES.sub(" ", text)
    text = _CONTROL_CHARS.sub("", text)
    text = _NAVIGATION_HEADER.sub("", text)
    text = _DOT_LEADER.sub(" ... ", text)
    text = _EMPTY_LINE_SPACE.sub("\n", text)
    text = _HORIZONTAL_SPACE.sub(" ", text)
    text = _EXCESS_NEWLINES.sub("\n\n", text)
    return text.strip()


def parse_source(source: "SourceFile") -> ParsedSource:
    """Parse one source file with the parser for its extension."""
    suffix = source.path.suffix.lower()
    if suffix == ".pdf":
        return _parse_pdf(source)
    if suffix == ".docx":
        return _parse_docx(source)
    if suffix == ".md":
        return _parse_markdown(source)
    return _parse_plain(source)


def _parsed(
    source: "SourceFile",
    unit_type: str,
    parser: str,
    has_structure: bool,
    units: Iterable[DocumentUnit],
    empty_units: int = 0,
) -> ParsedSource:
    ordered = tuple(units)
    return ParsedSource(
        source=source,
        unit_type=unit_type,
        parser=parser,
        has_structure=has_structure,
        empty_units=empty_units,
        units=ordered,
    )


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------


def _parse_pdf(source: "SourceFile") -> ParsedSource:
    reader = PdfReader(str(source.path))
    headings = _outline_headings(reader)

    # Plain extraction happens once for every page, because the fragment-pair
    # check below needs the corpus vocabulary before any page can be judged.
    # Two passes over the pages would double the ~35 s PDF parse, so the plain
    # text is kept in memory instead (about 1 MB for the 435-page Bulletin).
    plain_pages = [
        _plain_page_text(page, source.relative_path, page_number)
        for page_number, page in enumerate(reader.pages, start=1)
    ]
    vocabulary = _corpus_vocabulary(plain_pages)

    units: list[DocumentUnit] = []
    empty_units = 0
    layout_pages = 0
    for page_number, page in enumerate(reader.pages, start=1):
        text, layout = _page_text(
            page,
            source.relative_path,
            page_number,
            plain=plain_pages[page_number - 1],
            vocabulary=vocabulary,
        )
        layout_pages += int(layout)
        heading_path = headings.get(page_number, "")
        blocks: tuple[TextBlock, ...] = ()
        if text:
            blocks = (TextBlock(heading_path, text),)
        else:
            empty_units += 1
        # Empty pages are kept so ``unit_index`` stays equal to the physical
        # page number; read_document therefore never drifts by a page.
        units.append(
            DocumentUnit(
                source_path=source.relative_path,
                unit_type="page",
                unit_index=page_number,
                unit_label=str(page_number),
                heading_path=heading_path,
                text=text,
                blocks=blocks,
            )
        )

    logger.info(
        "Parsed PDF %s: %d page unit(s), %d empty, outline=%s, layout pages=%d",
        source.relative_path,
        len(units),
        empty_units,
        bool(headings),
        layout_pages,
    )
    return _parsed(
        source,
        unit_type="page",
        parser="pypdf-layout" if layout_pages else "pypdf",
        has_structure=bool(headings),
        units=units,
        empty_units=empty_units,
    )


def _plain_page_text(page, relative_path: str, page_number: int) -> str:
    """Extract one page in plain mode, tolerating an unreadable page."""
    try:
        return page.extract_text() or ""
    except Exception as exc:  # one unreadable page must not abort ingestion
        logger.warning("Plain PDF extraction failed for %s page %d: %s", relative_path, page_number, exc)
        return ""


def _corpus_vocabulary(pages: list[str]) -> frozenset[str]:
    """Collect the words that recur often enough to be treated as real words.

    Only pages that do not already look kerning-broken contribute, so split
    fragments cannot vote themselves into the vocabulary. The fragment-pair test
    then has a reference list of words that exist in this document, which is what
    lets it recognise "Dece mber" as a split "December" without a dictionary.
    """
    counts: Counter[str] = Counter()
    for text in pages:
        if not _looks_kerning_broken(text):
            counts.update(word.lower() for word in _WORD.findall(text))
    return frozenset(word for word, count in counts.items() if count >= _VOCAB_MIN_COUNT)


def _fragment_pairs(text: str, vocabulary: frozenset[str]) -> int:
    """Count adjacent word pairs that only make sense joined together.

    Both fragments must be at least four letters and must not be words in their
    own right, and the joined form must be a known word. That keeps normal text
    out: "in a" or "of the" fail the length test, and "case s" fails because
    "case" is a known word. The result is used as a signal, never as a rewrite.
    """
    hits = 0
    for match in _WORD_PAIR.finditer(text):
        first, second = match.group(1), match.group(2)
        if len(first) < 4 or len(second) < 4:
            continue
        left, right = first.lower(), second.lower()
        if left in vocabulary or right in vocabulary:
            continue
        if left + right in vocabulary:
            hits += 1
    return hits


def _page_text(
    page,
    relative_path: str,
    page_number: int,
    *,
    plain: str | None = None,
    vocabulary: frozenset[str] = frozenset(),
) -> tuple[str, bool]:
    """Extract one page, trying layout mode only when plain mode looks broken.

    On the Bulletin, plain mode splits TOC words ("Beha vio ra l") while layout
    mode fixes them; on other pages layout mode glues words together. So layout
    is a fallback guarded by a glued-word check, never the default.
    """
    if plain is None:
        plain = _plain_page_text(page, relative_path, page_number)

    if not _looks_kerning_broken(plain, vocabulary):
        return clean_text(plain), False

    try:
        layout = page.extract_text(extraction_mode="layout") or ""
    except Exception as exc:
        logger.debug("Layout PDF extraction failed for %s page %d: %s", relative_path, page_number, exc)
        return clean_text(plain), False

    if layout.strip() and not _GLUED_WORD.search(layout):
        return clean_text(layout), True

    logger.debug("Rejected layout extraction for %s page %d (glued words)", relative_path, page_number)
    return clean_text(plain), False


def _looks_kerning_broken(text: str, vocabulary: frozenset[str] = frozenset()) -> bool:
    """Detect the broken word/digit spacing produced by plain extraction.

    Two independent signals are combined because pages fail differently: the
    TOC pages split most words into single letters ("Beha vio ra l"), while a
    body page can split one or two words in place ("classe s begin") and still
    look normal by ratio. Digits are checked separately because a TOC entry
    ends in a page number written as "1 1 7".
    """
    if _SPACED_DIGITS.search(text):
        return True
    single_letters = len(_SINGLE_LETTER.findall(text))
    if single_letters >= 8:
        tokens = len(_ALPHA_TOKENS.findall(text))
        if single_letters / max(tokens, 1) >= 0.08:
            return True
    return bool(vocabulary) and _fragment_pairs(text, vocabulary) >= 1


def _outline_headings(reader: PdfReader) -> dict[int, str]:
    """Map 1-based physical page numbers to hierarchical heading paths.

    The outline is a nested list of destinations; a page inherits the path that
    is open at its start, and pages without their own entry keep carrying the
    previous path. When the outline is missing or unusable, an empty mapping is
    returned and pages simply have no section label.
    """
    try:
        outline = reader.outline
    except Exception as exc:
        logger.warning("Could not read PDF outline: %s", exc)
        return {}

    events: list[tuple[int, int, str]] = []
    _collect_outline(reader, outline, 0, events)
    if not events:
        return {}

    by_page: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for page_index, depth, title in events:
        by_page[page_index].append((depth, title))

    headings: dict[int, str] = {}
    stack: list[str] = []
    for page_index in range(len(reader.pages)):
        page_events = by_page.get(page_index, [])
        if page_events:
            # The first entry starting on a page describes what the page opens
            # with, which is a better page label than the deepest entry.
            depth, title = page_events[0]
            stack = stack[:depth] + [title]
            headings[page_index + 1] = " > ".join(stack)
            for depth, title in page_events[1:]:
                stack = stack[:depth] + [title]
        elif stack:
            headings[page_index + 1] = " > ".join(stack)
    return headings


def _collect_outline(
    reader: PdfReader,
    items: list,
    depth: int,
    events: list[tuple[int, int, str]],
) -> None:
    for item in items:
        if isinstance(item, list):
            _collect_outline(reader, item, depth + 1, events)
            continue
        title = _clean_heading(item.title or "")
        if not title:
            # Some PDFs carry an empty/control-character bookmark (the Bulletin
            # has "\x04" as its first destination).
            continue
        try:
            page_index = reader.get_destination_page_number(item)
        except Exception:
            continue
        if page_index is None or page_index < 0:
            continue
        events.append((page_index, depth, title))


def _clean_heading(raw: str) -> str:
    """Normalize a heading and drop control-character-only bookmarks."""
    text = _INVISIBLE_SPACES.sub(" ", raw)
    text = _CONTROL_CHARS.sub(" ", text)
    text = _HORIZONTAL_SPACE.sub(" ", text).strip()
    if not re.search(r"[A-Za-z0-9]", text):
        return ""
    return text


# ---------------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------------

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_DOCX_HEADING_STYLE = re.compile(r"(?i)heading[ _]*([1-6])")


def _parse_docx(source: "SourceFile") -> ParsedSource:
    try:
        flow = _docx_flow(source.path)
    except Exception as exc:
        logger.warning("Could not parse DOCX XML for %s (%s); using docx2txt", source.relative_path, exc)
        return _parse_docx_text(source)

    sections, has_structure = _flow_to_sections(flow)
    if not sections:
        return _parse_docx_text(source, parser="docx-xml")

    units = _sections_to_units(source, sections)
    logger.info(
        "Parsed DOCX %s: %d section unit(s) from %d heading section(s)",
        source.relative_path,
        len(units),
        len(sections),
    )
    return _parsed(
        source,
        unit_type="section",
        parser="docx-xml",
        has_structure=has_structure,
        units=units,
    )


def _parse_docx_text(source: "SourceFile", parser: str = "docx2txt") -> ParsedSource:
    """Fallback: flatten through docx2txt and group paragraphs by length."""
    import docx2txt

    text = docx2txt.process(str(source.path)) or ""
    units = _paragraph_units(source, text)
    logger.info(
        "Parsed DOCX %s with %s fallback: %d paragraph group(s)",
        source.relative_path,
        parser,
        len(units),
    )
    return _parsed(
        source,
        unit_type="section",
        parser=parser,
        has_structure=False,
        units=units,
    )


def _docx_flow(path: Path) -> list[tuple[str, int | None, str]]:
    """Read paragraphs and tables in document order.

    ``word/document.xml`` stores the body as a flat sequence, so walking its
    direct children keeps tables exactly where they appear instead of moving
    them to the end (which ``docx2txt`` does).
    """
    with zipfile.ZipFile(path) as archive:
        document_xml = archive.read("word/document.xml")
    root = ElementTree.fromstring(document_xml)
    body = root.find(f"{_W}body")
    if body is None:
        raise ValueError("word/document.xml has no body")

    flow: list[tuple[str, int | None, str]] = []
    for element in body:
        if element.tag == f"{_W}p":
            text = _paragraph_text(element)
            if not text.strip():
                continue
            style = _paragraph_style(element)
            level = _heading_level(style)
            if level and not _is_plausible_heading(text):
                # Word sometimes carries a heading style on a closing note. A
                # paragraph that long is a sentence, not a title, so it becomes
                # body text instead of creating a bogus one-sentence section.
                level = None
            flow.append(("heading" if level else "text", level, text))
        elif element.tag == f"{_W}tbl":
            text = _table_text(element)
            if text.strip():
                flow.append(("text", None, text))
    return flow


# Real section titles are short ("Declare or Change a Major:"); the longest in
# the Advising FAQ is well under this. The threshold only rejects outliers such
# as a 144-character sentence carrying a stray Heading4 style.
_MAX_HEADING_CHARS = 120


def _is_plausible_heading(text: str) -> bool:
    heading = _clean_heading(text)
    return bool(heading) and len(heading) <= _MAX_HEADING_CHARS


def _paragraph_text(paragraph: ElementTree.Element) -> str:
    """Concatenate run text, preserving tabs and explicit line breaks."""
    parts: list[str] = []
    for run in paragraph.iter(f"{_W}r"):
        for node in run:
            if node.tag == f"{_W}t":
                parts.append(node.text or "")
            elif node.tag == f"{_W}tab":
                parts.append("\t")
            elif node.tag in (f"{_W}br", f"{_W}cr"):
                parts.append("\n")
            elif node.tag == f"{_W}noBreakHyphen":
                parts.append("-")
    return "".join(parts)


def _paragraph_style(paragraph: ElementTree.Element) -> str | None:
    style = paragraph.find(f"{_W}pPr/{_W}pStyle")
    if style is None:
        return None
    return style.get(f"{_W}val")


def _heading_level(style: str | None) -> int | None:
    match = _DOCX_HEADING_STYLE.fullmatch(style or "")
    return int(match.group(1)) if match else None


def _table_text(table: ElementTree.Element) -> str:
    """Render a Word table as pipe-separated rows."""
    rows: list[str] = []
    for row in table.findall(f"./{_W}tr"):
        cells: list[str] = []
        for cell in row.findall(f"./{_W}tc"):
            pieces: list[str] = []
            for child in cell:
                if child.tag == f"{_W}p":
                    text = _paragraph_text(child).strip()
                    if text:
                        pieces.append(text)
                elif child.tag == f"{_W}tbl":
                    text = _table_text(child).strip()
                    if text:
                        pieces.append(text)
            cells.append(" ".join(pieces).strip())
        if any(cells):
            rows.append(" | ".join(cells).rstrip(" |"))
    return "\n".join(rows)


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

_ATX_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*$")
_FENCE = re.compile(r"^(`{3,}|~{3,})")


def _parse_markdown(source: "SourceFile") -> ParsedSource:
    text = source.path.read_text(encoding="utf-8", errors="replace")
    flow = _markdown_flow(text)
    sections, has_structure = _flow_to_sections(flow)
    if not sections:
        units = _paragraph_units(source, text)
        logger.info("Parsed Markdown %s without headings: %d paragraph group(s)", source.relative_path, len(units))
        return _parsed(source, "section", "markdown", False, units)

    units = _sections_to_units(source, sections)
    logger.info("Parsed Markdown %s: %d section unit(s)", source.relative_path, len(units))
    return _parsed(source, "section", "markdown", has_structure, units)


def _markdown_flow(text: str) -> list[tuple[str, int | None, str]]:
    """Split Markdown into heading and body entries, ignoring code fences."""
    flow: list[tuple[str, int | None, str]] = []
    buffer: list[str] = []
    fence: str | None = None

    def flush() -> None:
        body = "\n".join(buffer).strip()
        buffer.clear()
        if body:
            flow.append(("text", None, body))

    for line in text.splitlines():
        stripped = line.strip()
        if fence is not None:
            buffer.append(line)
            if stripped.startswith(fence):
                fence = None
            continue
        fence_match = _FENCE.match(stripped)
        if fence_match:
            fence = fence_match.group(1)[:3]
            buffer.append(line)
            continue
        heading_match = _ATX_HEADING.match(line)
        if heading_match:
            flush()
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip().rstrip("#").strip()
            flow.append(("heading", level, title))
        else:
            buffer.append(line)
    flush()
    return flow


# ---------------------------------------------------------------------------
# Shared section building
# ---------------------------------------------------------------------------


def _flow_to_sections(
    flow: list[tuple[str, int | None, str]],
) -> tuple[list[dict], bool]:
    """Group a heading/body flow into top-level sections with sub-blocks.

    Sections split on the level that actually structures the document. Usually
    that is the highest heading level present (H4/H6 in the Advising FAQ), but a
    document with a single title heading above many sections - a Markdown file
    starting with one ``# Title`` and several ``##`` sections - would otherwise
    become a single giant unit, so a level that occurs only once and has deeper
    headings below it is treated as the document title instead.
    """
    levels = [level for kind, level, _ in flow if kind == "heading" and level]
    if not levels:
        return [], False

    section_level = _section_level(levels)
    # The stack holds (level, title) so a new heading pops every open heading at
    # the same or deeper level. Without the levels, consecutive H6 questions
    # would nest inside each other instead of replacing one another.
    stack: list[tuple[int, str]] = []
    sections: list[dict] = []
    current: dict | None = None

    def open_preamble() -> dict:
        preamble = {"label": "Introduction", "heading_path": "", "blocks": []}
        sections.append(preamble)
        return preamble

    for kind, level, raw in flow:
        if kind == "heading":
            heading = _clean_heading(raw)
            if not heading:
                continue
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
            path = " > ".join(title for _, title in stack)
            if level < section_level:
                # A document title: it stays in the path of everything below it
                # but does not open a unit of its own.
                continue
            if level == section_level:
                # The section title is kept as a pending prefix and joined to
                # the section's first own body paragraph. It is not emitted as
                # its own block: a heading-only chunk would just repeat the
                # contextual header and carry no answer.
                current = {
                    "label": _display_label(heading),
                    "heading_path": path,
                    "prefix": heading,
                    "blocks": [],
                }
                sections.append(current)
            else:
                current = current or open_preamble()
                current["blocks"].append(TextBlock(path, heading))
            continue

        body = clean_text(raw)
        if not body:
            continue
        current = current or open_preamble()
        path = " > ".join(title for _, title in stack)
        # The section title becomes text only if the section opens with prose
        # directly (no sub-heading in between); if a question heading comes
        # first, the title stays a label instead of duplicating itself there.
        at_section_level = bool(stack) and stack[-1][0] == section_level
        prefix = current.pop("prefix", "") if at_section_level else ""
        if prefix:
            body = f"{prefix}\n\n{body}"
        blocks: list[TextBlock] = current["blocks"]
        if blocks and blocks[-1].heading_path == path and blocks[-1].text:
            blocks[-1] = TextBlock(path, f"{blocks[-1].text}\n\n{body}")
        else:
            blocks.append(TextBlock(path, body))

    # The section title is already carried by ``label``. Only a section with no
    # body at all needs a textual block so it is not silently dropped.
    for section in sections:
        prefix = section.pop("prefix", "")
        if prefix and not section["blocks"]:
            section["blocks"].append(TextBlock(section["heading_path"], prefix))

    return sections, True


def _section_level(levels: list[int]) -> int:
    """Pick the heading level that divides the document into sections.

    That is the highest heading level present, with one exception: a single
    top-level H1 above deeper headings is a document title (`# Handbook` over
    `## Registration`, `## Graduation`), not the document's only section. The
    promotion is restricted to H1 because a lone H2/H4 with sub-headings is a
    real section - the Advising FAQ has one Heading4 wrapping several Heading6
    questions.
    """
    candidate = min(levels)
    if candidate == 1 and levels.count(1) == 1 and any(level > 1 for level in levels):
        candidate = min(level for level in levels if level > 1)
    return candidate


def _display_label(heading: str) -> str:
    """Drop the trailing colon Word headings often carry ("Curriculum:")."""
    # Both the ASCII colon and the full-width colon used in the Advising FAQ
    # ("Incomplete Grade：") are stripped.
    label = heading.strip().rstrip(":：").strip()
    return label or heading.strip()


def _sections_to_units(
    source: "SourceFile",
    sections: list[dict],
) -> list[DocumentUnit]:
    """Turn sections into numbered units, splitting oversized ones into parts."""
    units: list[DocumentUnit] = []
    index = 0
    for section in sections:
        groups = _group_blocks(section["blocks"], SECTION_CHAR_LIMIT)
        for part, (block_group, text) in enumerate(groups, start=1):
            index += 1
            label = section["label"]
            if len(groups) > 1:
                label = f"{label} (Part {part})"
            units.append(
                DocumentUnit(
                    source_path=source.relative_path,
                    unit_type="section",
                    unit_index=index,
                    unit_label=label,
                    heading_path=section["heading_path"],
                    text=text,
                    blocks=tuple(block_group),
                )
            )
    return units


def _group_blocks(
    blocks: list[TextBlock],
    limit: int,
) -> list[tuple[list[TextBlock], str]]:
    """Pack blocks into groups under ``limit`` chars without cutting a block."""
    groups: list[tuple[list[TextBlock], str]] = []
    current: list[TextBlock] = []
    size = 0
    for block in blocks:
        block_size = len(block.text) + 2
        if current and size + block_size > limit:
            groups.append((current, "\n\n".join(item.text for item in current)))
            current = []
            size = 0
        current.append(block)
        size += block_size
    if current:
        groups.append((current, "\n\n".join(item.text for item in current)))
    return groups


# ---------------------------------------------------------------------------
# Plain text and structureless fallbacks
# ---------------------------------------------------------------------------


def _parse_plain(source: "SourceFile") -> ParsedSource:
    """Load .txt/.html/.json with the existing reader and group paragraphs."""
    documents = SimpleDirectoryReader(input_files=[str(source.path)]).load_data()
    text = "\n\n".join(document.text for document in documents)
    units = _paragraph_units(source, text)
    logger.info("Parsed %s as plain text: %d paragraph group(s)", source.relative_path, len(units))
    return _parsed(source, "section", "plain", False, units)


def _paragraph_units(source: "SourceFile", text: str) -> list[DocumentUnit]:
    """Group paragraphs into ~SECTION_CHAR_TARGET sections."""
    cleaned = clean_text(text)
    paragraphs = [paragraph.strip() for paragraph in re.split(r"\n\s*\n", cleaned) if paragraph.strip()]

    groups: list[str] = []
    current: list[str] = []
    size = 0
    for paragraph in paragraphs:
        for piece in _window_text(paragraph, SECTION_CHAR_TARGET):
            if current and size + len(piece) > SECTION_CHAR_TARGET:
                groups.append("\n\n".join(current))
                current = []
                size = 0
            current.append(piece)
            size += len(piece) + 2
    if current:
        groups.append("\n\n".join(current))

    units: list[DocumentUnit] = []
    for index, group in enumerate(groups, start=1):
        units.append(
            DocumentUnit(
                source_path=source.relative_path,
                unit_type="section",
                unit_index=index,
                unit_label=f"Section {index}",
                heading_path="",
                text=group,
                blocks=(TextBlock("", group),),
            )
        )
    return units


def _window_text(text: str, limit: int) -> list[str]:
    """Split an oversized paragraph at line breaks, then hard windows."""
    if len(text) <= limit:
        return [text]

    pieces: list[str] = []
    current: list[str] = []
    size = 0
    for line in text.splitlines():
        if len(line) > limit:
            if current:
                pieces.append("\n".join(current))
                current = []
                size = 0
            pieces.extend(line[start : start + limit] for start in range(0, len(line), limit))
            continue
        if current and size + len(line) + 1 > limit:
            pieces.append("\n".join(current))
            current = []
            size = 0
        current.append(line)
        size += len(line) + 1
    if current:
        pieces.append("\n".join(current))
    return [piece for piece in pieces if piece.strip()]
