"""Shared result types and Qdrant payload helpers for retrieval tools."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from llama_index.core.vector_stores.utils import metadata_dict_to_node


@dataclass(frozen=True, slots=True)
class RetrievedDocument:
    node_id: str
    text: str
    metadata: dict[str, Any]
    score: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "text": self.text,
            "metadata": self.metadata,
            "score": self.score,
        }


def document_from_payload(node_id: str, payload: dict[str, Any], score: float) -> RetrievedDocument:
    """Convert the Qdrant payload produced by LlamaIndex back into a document."""
    node = metadata_dict_to_node(payload)
    return RetrievedDocument(
        node_id=node_id,
        text=node.get_content(),
        metadata=dict(node.metadata),
        score=score,
    )


def format_documents(documents: list[RetrievedDocument]) -> str:
    """Format results for use as a DSPy tool observation.

    Each block carries the source location stored by structured ingestion, so
    the planner can cite a page/section and follow up with ``read_document``
    when an excerpt alone is not enough.
    """
    if not documents:
        return "No matching documents found."
    blocks = []
    for document in documents:
        metadata = document.metadata
        source = metadata.get("source_path") or metadata.get("file_name") or "Unknown source"
        lines = [f"Source: {source}"]
        location = _format_location(metadata)
        if location:
            lines.append(location)
        section_heading = metadata.get("section_heading")
        if isinstance(section_heading, str) and section_heading.strip():
            lines.append(f"Section: {section_heading.strip()}")
        url = metadata.get("url")
        if isinstance(url, str) and url.strip():
            lines.append(f"URL: {url.strip()}")
        lines.append(f"Score: {document.score:.4f}")
        blocks.append("\n".join(lines) + f"\n\n{document.text}")
    return "\n\n---\n\n".join(blocks)


def _format_location(metadata: dict[str, Any]) -> str | None:
    """Describe where a chunk sits, preferring the unified unit metadata.

    ``page_label`` is the legacy PDF field kept for indexes built before
    structured ingestion; it is only used when the new fields are missing.
    """
    unit_type = metadata.get("unit_type")
    unit_index = _as_positive_int(metadata.get("unit_index"))
    total_units = _as_positive_int(metadata.get("total_units"))
    if unit_type == "page" and unit_index is not None:
        if total_units:
            return f"Location: Page {unit_index} of {total_units}"
        return f"Location: Page {unit_index}"
    if unit_type == "section" and unit_index is not None:
        if total_units:
            location = f"Section {unit_index} of {total_units}"
        else:
            location = f"Section {unit_index}"
        unit_label = metadata.get("unit_label")
        if isinstance(unit_label, str) and unit_label.strip():
            if unit_label.strip() != f"Section {unit_index}":
                location = f"{location} ({unit_label.strip()})"
        return f"Location: {location}"
    page_label = metadata.get("page_label")
    if isinstance(page_label, str) and page_label.strip():
        return f"Location: Page {page_label.strip()}"
    if isinstance(page_label, int) and not isinstance(page_label, bool):
        return f"Location: Page {page_label}"
    return None


def _as_positive_int(value: Any) -> int | None:
    """Return an integer only when it is a real, positive unit position."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 1 else None
    if isinstance(value, str) and value.strip().isdigit():
        parsed = int(value.strip())
        return parsed if parsed >= 1 else None
    return None
