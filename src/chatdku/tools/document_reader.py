"""On-demand reads of clean source text from the indexed document store.

Search returns retrieval-sized chunks. When an answer depends on a complete
list or a policy that spans pages, the planner needs to step back to the clean
original text. That text is stored in ``document_store.json`` during ingestion
(see ``chatdku.ingestion.document_store``), so this tool never opens source
files: a ``source_path`` is accepted only when it is an exact key in the store,
which also blocks path traversal and absolute paths.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from ..config import Settings, get_settings
from ..ingestion.document_store import load_document_store


logger = logging.getLogger(__name__)

# A single read must stay small enough to fit the planner's trajectory budget
# (16,000 characters) even when other search observations are present.
MAX_UNITS_PER_CALL = 5
MAX_CHARS_PER_CALL = 8_000
# Headroom kept free for continuation notices, so the total observation still
# respects ``MAX_CHARS_PER_CALL`` after those notices are appended.
_NOTE_RESERVE = 700


class DocumentReader:
    """Read consecutive pages or sections from an indexed source document."""

    def __init__(self, harness_settings: Settings | None = None) -> None:
        self.settings = harness_settings or get_settings()

    def read(self, source_path: str, start: int, end: int | None = None) -> str:
        """Read clean page or section text from the indexed document store."""
        # The store is loaded per call rather than cached, so a rebuilt index is
        # picked up immediately and stale text can never be returned.
        try:
            store = load_document_store(self.settings.index_dir)
        except (FileNotFoundError, ValueError, json.JSONDecodeError) as error:
            logger.warning("read_document could not load the document store: %s", error)
            return (
                "read_document is unavailable because the document store could not be "
                f"loaded ({error}). Rebuild the local index with "
                "`uv run chatdku-ingest --replace`, then try again."
            )

        documents = store.get("documents")
        if not isinstance(documents, dict):
            return (
                "read_document is unavailable because the document store is invalid: "
                "it has no 'documents' mapping. Rebuild the local index with "
                "`uv run chatdku-ingest --replace`."
            )

        document = documents.get(source_path) if isinstance(source_path, str) else None
        if not isinstance(document, dict):
            return _unknown_source_message(source_path, documents)

        raw_units = document.get("units")
        if not isinstance(raw_units, list):
            return (
                f"The document store entry for {source_path!r} is invalid (no unit list). "
                "Rebuild the local index with `uv run chatdku-ingest --replace`."
            )

        unit_type = str(document.get("unit") or "section")
        total_units = document.get("total_units")
        if not isinstance(total_units, int) or isinstance(total_units, bool):
            total_units = len(raw_units)
        noun = "page" if unit_type == "page" else "section"
        plural = f"{noun}s"

        if total_units < 1:
            return f"{source_path!r} contains no readable {plural}."

        parsed_start = _coerce_index(start)
        if parsed_start is None:
            return (
                "start must be a whole number (a 1-based page or section number); "
                f"received {start!r}. Valid range for {source_path!r} is 1..{total_units}."
            )
        parsed_end = parsed_start if end is None else _coerce_index(end)
        if parsed_end is None:
            return (
                "end must be a whole number (a 1-based page or section number); "
                f"received {end!r}. Valid range for {source_path!r} is 1..{total_units}."
            )
        if parsed_start < 1:
            return (
                f"start must be at least 1; received {parsed_start}. "
                f"Valid range for {source_path!r} is 1..{total_units}."
            )
        if parsed_start > total_units:
            return (
                f"start {parsed_start} is past the last available {noun} "
                f"({total_units}). Valid range for {source_path!r} is 1..{total_units}."
            )
        if parsed_end < parsed_start:
            return (
                f"end {parsed_end} must be greater than or equal to start {parsed_start}. "
                f"Valid range for {source_path!r} is 1..{total_units}."
            )

        notes: list[str] = []
        clamped_end = min(parsed_end, total_units)
        if parsed_end > total_units:
            notes.append(
                f"end {parsed_end} was clamped to the last available {noun} ({total_units})."
            )
        span_end = clamped_end
        if clamped_end - parsed_start + 1 > MAX_UNITS_PER_CALL:
            span_end = parsed_start + MAX_UNITS_PER_CALL - 1
            notes.append(
                f"at most {MAX_UNITS_PER_CALL} {plural} are read per call, so this result "
                f"covers {plural} {parsed_start}-{span_end} of the requested "
                f"{parsed_start}-{clamped_end}. Call read_document with "
                f"start={span_end + 1}, end={clamped_end} to continue."
            )

        units_by_index: dict[int, dict[str, Any]] = {}
        for unit in raw_units:
            if not isinstance(unit, dict):
                continue
            unit_index = _coerce_index(unit.get("index"))
            if unit_index is not None:
                units_by_index[unit_index] = unit

        preamble = f"Source: {source_path}"
        body_blocks: list[str] = []
        used = len(preamble)
        body_budget = MAX_CHARS_PER_CALL - _NOTE_RESERVE
        unread_from: int | None = None

        for unit_index in range(parsed_start, span_end + 1):
            unit = units_by_index.get(unit_index)
            header = _unit_header(unit_type, unit_index, total_units, unit)
            text = _unit_text(unit)
            block = f"{header}\n\n{text}"
            separator_length = 2  # the "\n\n" joining this block to the output
            if used + separator_length + len(block) <= body_budget:
                body_blocks.append(block)
                used += separator_length + len(block)
                continue
            if body_blocks:
                # Stop at a unit boundary; the notice below says how to resume.
                unread_from = unit_index
                break
            # The first requested unit alone exceeds the budget. Return as much
            # of it as fits rather than an empty result.
            note = (
                f"[Truncated: this {noun} is longer than the "
                f"{MAX_CHARS_PER_CALL:,}-character read limit; the remainder was not shown.]"
            )
            available = body_budget - used - separator_length - len(header) - 4 - len(note)
            excerpt = text[: max(available, 0)].rstrip()
            body_blocks.append(f"{header}\n\n{excerpt}\n\n{note}")
            if unit_index < span_end:
                unread_from = unit_index + 1
            break

        if unread_from is not None and unread_from <= span_end:
            notes.append(
                f"the character limit ({MAX_CHARS_PER_CALL:,}) was reached, so {plural} "
                f"{unread_from}-{span_end} were not included. Call read_document with "
                f"start={unread_from}, end={span_end} to continue."
            )

        output = "\n\n".join([preamble, *body_blocks])
        if notes:
            output = f"{output}\n\n" + "\n".join(f"[Note: {note}]" for note in notes)
        return output

    def __call__(self, source_path: str, start: int, end: int | None = None) -> str:
        """Read clean page or section text from the indexed document store."""
        return self.read(source_path, start, end)


def _coerce_index(value: Any) -> int | None:
    """Return a 1-based unit number, tolerating numeric strings from tool calls."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


def _unit_text(unit: dict[str, Any] | None) -> str:
    if unit is None:
        return "[This unit is missing from the document store.]"
    text = unit.get("text")
    if not isinstance(text, str) or not text.strip():
        return "[No extractable text in this unit.]"
    return text.strip()


def _unit_header(
    unit_type: str,
    unit_index: int,
    total_units: int,
    unit: dict[str, Any] | None,
) -> str:
    """Build a compact header the planner can cite and resume from."""
    noun = "Page" if unit_type == "page" else "Section"
    title = f"{noun} {unit_index} of {total_units}"
    label = "" if unit is None else str(unit.get("label") or "").strip()
    # Page labels are just the page number, and generated section labels repeat
    # the section number; neither adds information to the header.
    if label and label != str(unit_index) and label != f"{noun} {unit_index}":
        title = f"{title} — {label}"
    header = f"=== {title} ==="
    heading_path = "" if unit is None else str(unit.get("heading_path") or "").strip()
    if heading_path:
        header = f"{header}\nHeading: {heading_path}"
    return header


def _unknown_source_message(source_path: Any, documents: dict[str, Any]) -> str:
    """List the indexed sources so the planner can correct its own next call."""
    lines = [
        f"Unknown source_path {source_path!r}. read_document only reads documents "
        "that are already indexed; it cannot open arbitrary file paths."
    ]
    listings: list[str] = []
    for name in sorted(documents):
        document = documents[name]
        if not isinstance(document, dict):
            continue
        unit_type = str(document.get("unit") or "section")
        total_units = document.get("total_units")
        if not isinstance(total_units, int) or isinstance(total_units, bool):
            units = document.get("units")
            total_units = len(units) if isinstance(units, list) else 0
        noun = "page" if unit_type == "page" else "section"
        if total_units != 1:
            noun = f"{noun}s"
        listings.append(f"- {name} ({total_units} {noun})")
    if listings:
        lines.append("Valid source_path values:")
        lines.extend(listings)
    else:
        lines.append(
            "No documents are available; rebuild the index with "
            "`uv run chatdku-ingest --replace`."
        )
    return "\n".join(lines)
