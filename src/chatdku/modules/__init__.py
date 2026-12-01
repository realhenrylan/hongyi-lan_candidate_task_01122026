"""Small, composable DSPy modules used by the ChatDKU harness."""

from .citations import (
    CitationValidationResult,
    SourceReference,
    extract_sources,
    format_source_catalog,
    validate_and_append_sources,
)
from .conversation_memory import ConversationMemory
from .judge import Judge
from .planner import Planner, RetrievalPlanner
from .program_gate import ProgramGate
from .query_rewrite import QueryRewrite, QueryRewriter
from .synthesizer import ResponseSynthesizer, Synthesizer
from .tool_memory import ToolMemory

__all__ = [
    "CitationValidationResult",
    "ConversationMemory",
    "Judge",
    "Planner",
    "ProgramGate",
    "QueryRewrite",
    "QueryRewriter",
    "ResponseSynthesizer",
    "RetrievalPlanner",
    "SourceReference",
    "Synthesizer",
    "ToolMemory",
    "extract_sources",
    "format_source_catalog",
    "validate_and_append_sources",
]
