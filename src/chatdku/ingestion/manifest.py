"""Write a small, reviewable record of each completed ingestion run."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterable, Mapping

from .document_store import DOCUMENT_STORE_NAME
from .parser import ParsedSource


MANIFEST_NAME = "manifest.json"


def write_manifest(
    index_dir: Path,
    collection_name: str,
    parsed_sources: Iterable[ParsedSource],
    chunk_counts: Mapping[str, int],
    document_count: int,
    chunk_count: int,
    document_store_path: Path | None = None,
) -> Path:
    """Atomically persist the source inventory for the local Qdrant index.

    The original fields (``relative_path``/``sha256``/``size_bytes``) are kept
    so existing readers keep working; the added per-source fields make the
    quality of each parse reviewable after the fact.
    """
    index_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = index_dir / MANIFEST_NAME
    source_entries = []
    for parsed in parsed_sources:
        source = parsed.source
        source_entries.append(
            {
                **asdict(source),
                # ``asdict`` renders the absolute Path object, which is neither
                # stable across machines nor JSON serializable; expose the
                # source-relative form instead.
                "path": source.relative_path,
                "unit_type": parsed.unit_type,
                "unit_count": len(parsed.units),
                "chunk_count": chunk_counts.get(source.relative_path, 0),
                "empty_units": parsed.empty_units,
                "has_structure": parsed.has_structure,
                "parser": parsed.parser,
            }
        )

    payload = {
        "collection": collection_name,
        "created_at": datetime.now(UTC).isoformat(),
        "document_count": document_count,
        "chunk_count": chunk_count,
        "document_store": (
            document_store_path.name
            if document_store_path is not None
            else DOCUMENT_STORE_NAME
        ),
        "source_files": source_entries,
    }
    temporary_path = manifest_path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary_path.replace(manifest_path)
    return manifest_path
