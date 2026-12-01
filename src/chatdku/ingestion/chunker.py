"""Turn parsed document units into structure-aware, labelled text nodes.

LlamaIndex's default sentence splitter is blind to document structure: it will
cut a short Q&A in half, carry a PDF page's running header into the next chunk,
and leave every chunk unable to say which page or section it came from. This
module keeps the boundaries the parser already found, only falls back to
sentence splitting when a single block cannot fit in the budget, and prepends a
short contextual header that makes each chunk self-describing for both vector
and BM25 retrieval.

The header is applied to ``TextNode.text`` only. ``document_store.json`` keeps
the clean, unprefixed unit text so that a downstream ``read_document`` tool can
return original prose.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import re
from typing import Iterable
import uuid

from llama_index.core.schema import TextNode
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.utils import get_tokenizer

from .parser import DocumentUnit, ParsedSource, TextBlock


logger = logging.getLogger(__name__)

# Body chunks shorter than this carry no answer on their own; they are usually
# page numbers, stray punctuation, or a lone running header.
MIN_BODY_CHARS = 30
# A short fragment made only of digits, punctuation and whitespace is a page
# number or table rule, never useful prose.
_NOISE_ONLY = re.compile(r"^[\W\d_]+$")
_WHITESPACE = re.compile(r"\s+")
# Fixed namespace for chunk ids: the same source path, unit and chunk position
# always maps to the same UUID, which makes re-ingestion overwrite instead of
# duplicating points.
_NODE_NAMESPACE = uuid.UUID("6f9619ff-8b86-d011-b42d-00c04fc964ff")


@dataclass(slots=True)
class _PendingChunk:
    """A chunk under construction, before the contextual header is applied."""

    text: str
    heading_path: str


def chunk_parsed_sources(
    parsed_sources: Iterable[ParsedSource],
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[list[TextNode], dict[str, int]]:
    """Split parsed sources into nodes and return per-source chunk counts.

    Chunking is unit-local: a node never spans two PDF pages or two sections, so
    its page/section metadata stays exact.
    """
    tokenizer = get_tokenizer()
    nodes: list[TextNode] = []
    counts: dict[str, int] = {}

    for parsed in parsed_sources:
        source = parsed.source
        total_units = len(parsed.units)
        source_count = 0
        for unit in parsed.units:
            header = _context_header(source.relative_path, unit, total_units, unit.heading_path)
            # The header is prepended to every chunk, so it must be paid for out
            # of the same token budget; otherwise a full-size block plus header
            # would exceed chunk_size in the index.
            budget = max(chunk_size - len(tokenizer(header)), chunk_size // 2)
            unit_chunks = _chunk_unit(unit, budget, chunk_overlap, tokenizer)
            for chunk_index, chunk in enumerate(unit_chunks):
                chunk_header = _context_header(
                    source.relative_path, unit, total_units, chunk.heading_path
                )
                body = chunk.text.strip()
                if not body:
                    continue
                metadata = _metadata(source, unit, total_units, chunk.heading_path)
                node = TextNode(
                    text=f"{chunk_header}\n\n{body}" if chunk_header else body,
                    metadata=metadata,
                    id_=_node_id(source.relative_path, unit, chunk_index),
                    # Metadata is retrieval *labels*, not document content. Left
                    # in, LlamaIndex embeds every key/value pair - including the
                    # 64-character sha256 - ahead of the text, which measurably
                    # dilutes the vector for a short answer. The contextual
                    # header in ``text`` already carries the human-readable
                    # location, so the metadata is excluded from the embedding.
                    excluded_embed_metadata_keys=list(metadata),
                )
                nodes.append(node)
                source_count += 1
        counts[source.relative_path] = source_count
        logger.debug("Chunked %s into %d node(s)", source.relative_path, source_count)

    logger.info(
        "Built %d structure-aware chunk(s) from %d source(s)",
        len(nodes),
        len(counts),
    )
    return nodes, counts


def _chunk_unit(
    unit: DocumentUnit,
    chunk_size: int,
    chunk_overlap: int,
    tokenizer,
) -> list[_PendingChunk]:
    """Split a unit into chunks, one per cohesive block, splitting only oversized blocks.

    A block is already a semantic span: on a PDF page it is the whole page, and
    in a Word/Markdown document it is one heading followed by its own prose. So
    blocks are kept separate rather than packed together - packing a short Q&A
    next to the next question would label its chunk with the wrong heading and
    bury the answer inside unrelated text.
    """
    blocks = unit.blocks or (TextBlock(unit.heading_path, unit.text),)
    chunks: list[_PendingChunk] = []

    for block in blocks:
        text = block.text.strip()
        if not text:
            continue
        heading_path = block.heading_path or unit.heading_path
        if len(tokenizer(text)) <= chunk_size:
            chunks.append(_PendingChunk(text, heading_path))
            continue
        # The only case where sentence splitting runs. Overlap is applied by
        # the splitter between adjacent pieces of this same block only, so a
        # chunk never repeats text from an unrelated page or section.
        block_splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for piece in block_splitter.split_text(text) or [text]:
            if piece.strip():
                chunks.append(_PendingChunk(piece, heading_path))

    return _merge_fragments(chunks, chunk_size, tokenizer)


def _merge_fragments(
    chunks: list[_PendingChunk],
    chunk_size: int,
    tokenizer,
) -> list[_PendingChunk]:
    """Absorb or drop chunks too small to answer anything on their own."""
    merged: list[_PendingChunk] = []
    for chunk in chunks:
        body = chunk.text.strip()
        if len(_WHITESPACE.sub(" ", body)) < MIN_BODY_CHARS:
            combined = (
                f"{merged[-1].text}\n\n{body}"
                if merged
                else body
            )
            if merged and len(tokenizer(combined)) <= chunk_size:
                merged[-1].text = combined
                continue
            if _NOISE_ONLY.match(body):
                logger.debug("Dropping noise fragment: %r", body[:60])
                continue
            # Cannot merge and it is not pure noise (e.g. a one-word heading):
            # keep it rather than silently losing source content.
        merged.append(chunk)
    return merged


def _context_header(
    source_path: str,
    unit: DocumentUnit,
    total_units: int,
    heading_path: str,
) -> str:
    """Build the bracketed header prepended to chunk text for retrieval."""
    if unit.unit_type == "page":
        position = f"Page {unit.unit_index}/{total_units}"
    else:
        position = f"Section {unit.unit_index}/{total_units}"
    parts = [source_path, position]
    if heading_path:
        parts.append(heading_path)
    return f"[{' | '.join(parts)}]"


def _metadata(
    source,
    unit: DocumentUnit,
    total_units: int,
    heading_path: str,
) -> dict[str, object]:
    """Uniform metadata shared by every chunk of every source type."""
    metadata: dict[str, object] = {
        "source_path": source.relative_path,
        "source_sha256": source.sha256,
        "source_size_bytes": source.size_bytes,
        "file_name": source.path.name,
        "unit_type": unit.unit_type,
        "unit_index": unit.unit_index,
        "unit_label": unit.unit_label,
        "total_units": total_units,
        "section_heading": heading_path or unit.heading_path,
    }
    if unit.unit_type == "page":
        # Only PDF pages have a physical page label; sections would produce a
        # misleading page number in a document viewer.
        metadata["page_label"] = str(unit.unit_index)
    return metadata


def _node_id(source_path: str, unit: DocumentUnit, chunk_index: int) -> str:
    """Deterministic node id so re-ingesting the same source is idempotent.

    Qdrant (both server and the embedded local store) only accepts UUID point
    ids, so the key is hashed into a name-based UUID rather than a bare hex
    digest. ``uuid5`` is deterministic, so the same page/section and chunk
    position always produce the same id.
    """
    key = f"{source_path}|{unit.unit_type}|{unit.unit_index}|{chunk_index}"
    return str(uuid.uuid5(_NODE_NAMESPACE, key))
