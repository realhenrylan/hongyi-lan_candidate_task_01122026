"""Persist the clean, unit-level text of each indexed source.

The vector store holds retrieval-sized chunks, each prefixed with a contextual
header. That prefix is useful for search but must never leak into text returned
to the user, so the untouched unit text is kept here and can later be read back
page by page or section by section.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable

from .parser import ParsedSource


logger = logging.getLogger(__name__)

DOCUMENT_STORE_NAME = "document_store.json"
DOCUMENT_STORE_VERSION = 1


def write_document_store(
    index_dir: Path,
    collection_name: str,
    parsed_sources: Iterable[ParsedSource],
) -> Path:
    """Atomically write ``document_store.json`` for the parsed sources."""
    index_dir.mkdir(parents=True, exist_ok=True)
    store_path = index_dir / DOCUMENT_STORE_NAME

    documents: dict[str, dict] = {}
    for parsed in parsed_sources:
        source = parsed.source
        documents[source.relative_path] = {
            "source_path": source.relative_path,
            "unit": parsed.unit_type,
            "total_units": len(parsed.units),
            "units": [
                {
                    "index": unit.unit_index,
                    "label": unit.unit_label,
                    "heading_path": unit.heading_path,
                    "text": unit.text,
                }
                for unit in parsed.units
            ],
        }

    payload = {
        "version": DOCUMENT_STORE_VERSION,
        "collection": collection_name,
        "documents": documents,
    }
    # Write to a sibling temp file and replace, so a crash mid-write never
    # leaves a half-valid store behind for the query path to load.
    temporary_path = store_path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary_path.replace(store_path)
    logger.info("Wrote document store with %d source(s) to %s", len(documents), store_path)
    return store_path


def load_document_store(index_dir: Path) -> dict:
    """Load ``document_store.json`` and validate its version."""
    store_path = index_dir / DOCUMENT_STORE_NAME
    payload = json.loads(store_path.read_text(encoding="utf-8"))
    version = payload.get("version")
    if version != DOCUMENT_STORE_VERSION:
        raise ValueError(f"Unsupported document store version {version!r} in {store_path}")
    return payload
