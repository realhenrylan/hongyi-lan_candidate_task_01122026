"""Deterministic source cataloging and inline citation validation.

Search results (``format_documents``) and source-context reads
(``DocumentReader``) already embed verified ``Source`` / ``Location`` /
``Section`` metadata into planner observations. This module turns those tool
observations into a deduplicated, numbered source catalog before response
synthesis, then validates the synthesizer's inline ``[n]`` markers afterward:

- Hallucinated or out-of-range citation numbers are stripped rather than shown
  to the user.
- Valid cited numbers are deterministically renumbered (``[1]``, ``[2]``, ...)
  in order of first appearance, and a uniform ``Sources:`` footer containing
  only the sources actually cited is appended.
- No LLM call or external dependency is required.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import re
from typing import Any, Iterable, Mapping


logger = logging.getLogger(__name__)

# Matches ``Location: Page 117 of 435`` or ``Location: Section 3 of 20 (...)``.
_LOCATION_UNIT = re.compile(r"^(Page|Section)\s+(\d+)(?:\s+of\s+(\d+))?(?:\s*\((.+)\))?$", re.IGNORECASE)
# Matches ``=== Page 6 of 435 ===`` or ``=== Section 3 of 20 — Label ===``.
_READ_UNIT_HEADER = re.compile(
    r"^===\s*(Page|Section)\s+(\d+)\s+of\s+(\d+)(?:\s*[—-]\s*(.+?))?\s*===$",
    re.IGNORECASE,
)
# Matches pure numeric citation brackets such as ``[1]`` or ``[1, 2]``, while
# ignoring Markdown links ``[text](url)`` or bracketed notes ``[Note: ...]``.
_CITATION_BRACKET = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\](?!\()")
# Matches a trailing model-generated ``Sources:`` / ``References:`` section so
# the deterministic footer is never duplicated.
_TRAILING_SOURCES_HEADING = re.compile(
    r"(?im)\n[ \t]*(?:#{1,6}[ \t]*|\*{2})?(?:sources|references)\s*:?\*{0,2}[ \t]*\n(?:[\s\S]*)$"
)


@dataclass(frozen=True, slots=True)
class SourceReference:
    """One verified, deduplicated document location observed during a turn."""

    index: int
    source_path: str
    location: str = ""
    section: str = ""
    url: str = ""

    def format_entry(self, number: int | None = None) -> str:
        """Render a single numbered catalog or footer line."""
        display_number = self.index if number is None else number
        parts = [self.source_path]
        if self.location:
            parts.append(self.location)
        entry = f"[{display_number}] " + " — ".join(parts)
        if self.section and not _section_redundant(self.section, self.location):
            entry = f"{entry} ({self.section})"
        if self.url:
            entry = f"{entry} — {self.url}"
        return entry

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "source_path": self.source_path,
            "location": self.location,
            "section": self.section,
            "url": self.url,
        }


@dataclass(frozen=True, slots=True)
class CitationValidationResult:
    """Validated response text together with citation telemetry."""

    response: str
    cited_sources: tuple[SourceReference, ...]
    invalid_indices: tuple[int, ...]


def extract_sources(trajectory: str | Iterable[Mapping[str, Any]]) -> list[SourceReference]:
    """Extract a deduplicated, 1-based source catalog from planner tool events.

    Accepts either the JSON string returned by ``Planner.forward`` or a list of
    event dicts (including events later evicted from the active trajectory
    window). Failed tool calls and ``finish`` events yield no sources.
    """
    events = _parse_events(trajectory)
    ordered_keys: list[tuple[str, str]] = []
    entries_by_key: dict[tuple[str, str], dict[str, str]] = {}

    for event in events:
        if not isinstance(event, Mapping):
            continue
        tool_name = str(event.get("tool_name") or "").strip()
        if not tool_name or tool_name == "finish":
            continue
        observation = event.get("observation")
        if not isinstance(observation, str) or not observation.strip():
            continue
        for raw in _parse_observation(observation):
            key = _dedupe_key(raw["source_path"], raw["location"])
            if key not in entries_by_key:
                ordered_keys.append(key)
                entries_by_key[key] = raw
            else:
                entries_by_key[key] = _merge_raw(entries_by_key[key], raw)

    return [
        SourceReference(
            index=index,
            source_path=entries_by_key[key]["source_path"],
            location=entries_by_key[key]["location"],
            section=entries_by_key[key]["section"],
            url=entries_by_key[key]["url"],
        )
        for index, key in enumerate(ordered_keys, start=1)
    ]


def format_source_catalog(sources: Iterable[SourceReference]) -> str:
    """Format the numbered source catalog passed into response synthesis."""
    items = list(sources)
    if not items:
        return "No indexed sources available."
    return "\n".join(source.format_entry() for source in items)


def validate_and_append_sources(
    response: str,
    catalog: Iterable[SourceReference],
) -> CitationValidationResult:
    """Validate inline ``[n]`` citations, strip invalid ones, and append ``Sources:``.

    Valid citations are renumbered sequentially (``[1]``, ``[2]``, ...) in order
    of first appearance so the final user-facing response never has gaps such as
    ``[3]`` without ``[1]``.
    """
    by_index = {source.index: source for source in catalog}
    body = response.strip()
    if by_index:
        body = _strip_trailing_sources_block(body)

    old_to_new: dict[int, int] = {}
    cited: list[SourceReference] = []
    invalid: list[int] = []

    def replace_match(match: re.Match[str]) -> str:
        raw_numbers = [int(token) for token in re.findall(r"\d+", match.group(1))]
        kept: list[int] = []
        for number in raw_numbers:
            if number not in by_index:
                invalid.append(number)
                continue
            if number not in old_to_new:
                new_number = len(cited) + 1
                old_to_new[number] = new_number
                source = by_index[number]
                cited.append(
                    SourceReference(
                        index=new_number,
                        source_path=source.source_path,
                        location=source.location,
                        section=source.section,
                        url=source.url,
                    )
                )
            mapped = old_to_new[number]
            if mapped not in kept:
                kept.append(mapped)
        if not kept:
            return ""
        return "".join(f"[{number}]" for number in kept)

    cleaned = _CITATION_BRACKET.sub(replace_match, body)
    if invalid:
        logger.warning("Stripped invalid citation marker(s): %s", invalid)
        cleaned = _clean_citation_artifacts(cleaned)

    if cited:
        footer_lines = ["Sources:"] + [source.format_entry() for source in cited]
        cleaned = f"{cleaned.rstrip()}\n\n" + "\n".join(footer_lines)

    return CitationValidationResult(
        response=cleaned,
        cited_sources=tuple(cited),
        invalid_indices=tuple(invalid),
    )


def _parse_events(trajectory: str | Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    if isinstance(trajectory, str):
        if not trajectory.strip():
            return []
        try:
            parsed = json.loads(trajectory)
        except json.JSONDecodeError:
            return []
        return [item for item in parsed if isinstance(item, Mapping)] if isinstance(parsed, list) else []
    return [item for item in trajectory if isinstance(item, Mapping)]


def _parse_observation(observation: str) -> list[dict[str, str]]:
    """Parse source records from either ``format_documents`` or ``read_document``."""
    stripped = observation.strip()
    if not stripped.startswith("Source:"):
        return []
    if "\n=== " in stripped:
        return _parse_read_document_observation(stripped)
    return _parse_search_observation(stripped)


def _parse_search_observation(observation: str) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    for block in observation.split("\n\n---\n\n"):
        header_section = block.split("\n\n", 1)[0]
        source_path = ""
        location = ""
        section = ""
        url = ""
        for line in header_section.splitlines():
            line = line.strip()
            if line.startswith("Source:"):
                source_path = line.removeprefix("Source:").strip()
            elif line.startswith("Location:"):
                location = line.removeprefix("Location:").strip()
            elif line.startswith("Section:"):
                section = line.removeprefix("Section:").strip()
            elif line.startswith("URL:"):
                candidate = line.removeprefix("URL:").strip()
                if candidate and candidate.casefold() != "no url":
                    url = candidate
        if source_path and source_path != "Unknown source":
            records.append(
                {
                    "source_path": source_path,
                    "location": location,
                    "section": section,
                    "url": url,
                }
            )
    return records


def _parse_read_document_observation(observation: str) -> list[dict[str, str]]:
    lines = observation.splitlines()
    source_path = lines[0].removeprefix("Source:").strip()
    if not source_path:
        return []

    records: list[dict[str, str]] = []
    index = 1
    while index < len(lines):
        line = lines[index].strip()
        match = _READ_UNIT_HEADER.match(line)
        if not match:
            index += 1
            continue
        noun, unit_number, total_units, label = match.groups()
        location = f"{noun.capitalize()} {unit_number} of {total_units}"
        if label and label.strip():
            location = f"{location} ({label.strip()})"
        section = ""
        if index + 1 < len(lines) and lines[index + 1].strip().startswith("Heading:"):
            section = lines[index + 1].strip().removeprefix("Heading:").strip()
            index += 1
        records.append(
            {
                "source_path": source_path,
                "location": location,
                "section": section,
                "url": "",
            }
        )
        index += 1
    return records


def _dedupe_key(source_path: str, location: str) -> tuple[str, str]:
    """Normalize a location to its underlying unit so search and read_document merge."""
    match = _LOCATION_UNIT.match(location.strip())
    if match:
        noun, number = match.group(1).lower(), int(match.group(2))
        return (source_path, f"{noun}:{number}")
    return (source_path, location.strip().casefold())


def _merge_raw(existing: dict[str, str], incoming: dict[str, str]) -> dict[str, str]:
    """Keep the richer metadata when two tool calls observe the same unit."""
    return {
        "source_path": existing["source_path"],
        "location": incoming["location"] if len(incoming["location"]) > len(existing["location"]) else existing["location"],
        "section": incoming["section"] if len(incoming["section"]) > len(existing["section"]) else existing["section"],
        "url": existing["url"] or incoming["url"],
    }


def _section_redundant(section: str, location: str) -> bool:
    """Avoid repeating the same title in both ``Location`` and ``(Section)``."""
    clean_section = section.strip().rstrip(":：").strip().casefold()
    if not clean_section:
        return True
    match = _LOCATION_UNIT.match(location.strip())
    if not match or not match.group(4):
        return False
    label = match.group(4).strip().rstrip(":：").strip().casefold()
    return clean_section == label


def _strip_trailing_sources_block(text: str) -> str:
    """Remove a trailing ``Sources:``/``References:`` block if the model wrote one anyway."""
    match = _TRAILING_SOURCES_HEADING.search(text)
    if not match:
        return text
    tail = match.group(0)
    # Only strip when the trailing block actually looks like a reference list
    # (numbered lines or bullet items), never ordinary prose.
    if re.search(r"(?m)^[ \t]*(?:\[\d+\]|[-*]|\d+\.)[ \t]+", tail):
        return text[: match.start()].rstrip()
    return text


def _clean_citation_artifacts(text: str) -> str:
    """Tidy up extra spaces left behind when an invalid citation marker is removed."""
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"[ \t]+([.,;:!?])", r"\1", text)
    return text.strip()
