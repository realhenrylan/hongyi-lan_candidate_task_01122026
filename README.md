# ChatDKU

ChatDKU is a conversational-guide implementation for prospective students, applicants, parents, and other visitors who want to learn about Duke Kunshan University (DKU).

The code supports questions about academics, student life, programs, campus resources, and the application journey. It searches the documents supplied by the person running it and gives answers grounded in those materials.

## Who it is designed for

ChatDKU is designed for people exploring DKU, including:

- Prospective undergraduate students
- Applicants and their families
- School counselors and educators
- Visitors learning about the DKU community

## What the agent can answer

Once configured with documents and model services, the agent can explore questions such as:

- What academic programs and courses are available?
- What is student life like at DKU?
- Which campus resources can support students?
- Where can I learn more about a program, activity, or university service?

For a strong answer, include the program, degree level, or topic you mean. For example, ask “What resources are available for undergraduate students interested in computer science?” rather than “What resources are available?”

## How answers are produced

ChatDKU searches the DKU documents configured by the people running it using semantic search (`vector_search`) and exact-term BM25 search (`keyword_search`). When search excerpts are truncated or span multiple pages/sections (such as a table of contents, a full list of majors, or multi-page degree requirements), the planner can read the clean source pages or sections on demand via `read_document`. Before responding, a program safety gate verifies that the retrieved evidence directly supports the question; approved answers include inline `[n]` citations backed by a deterministic `Sources:` list verified against the turn's tool observations, while missing or out-of-scope questions are refused cleanly without guessing.

Information can change. Use ChatDKU as a starting point, then confirm important admissions, academic, financial, and policy details with the relevant official DKU office or published university materials.

## About this repository

This repository contains the public ChatDKU agent harness. It is a local-first implementation of document ingestion, retrieval, and the conversational agent workflow. It is intended for learning, evaluation, and adaptation; it is not the production ChatDKU backend or an application-submission system.

The repository provides code and documentation only. It does not provide a hosted chat service, DKU source documents, model endpoints, API keys, or other credentials. Anyone running it supplies their own documents and compatible language-model and embedding services.

Maintainers can find operational documentation in [the ingestion guide](docs/ingestion.md) and [the agent guide](docs/agent.md).

---

## Setup and Running

### 1. Install dependencies

Requires Python 3.13+ and [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
```

### 2. Configure environment variables

Copy `.env.example` to `.env` and fill in your OpenAI-compatible LLM endpoint and embedding configuration:

```bash
cp .env.example .env
```

Minimal local-embedding example:

```dotenv
CHATDKU_LLM_MODEL=your-model-name
CHATDKU_LLM_BASE_URL=https://your-openai-compatible-endpoint/v1
CHATDKU_LLM_API_KEY=your-api-key

CHATDKU_EMBEDDING_PROVIDER=local
CHATDKU_LOCAL_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5

CHATDKU_MAX_ITERATIONS=4
```

Verify the embedding provider before ingesting:

```bash
uv run agent --check-embeddings
```

### 3. Ingest local documents

Place your local `.pdf`, `.docx`, `.md`, `.txt`, `.html`, `.htm`, or `.json` files under `data/documents/` (ignored by git) and build the local index:

```bash
uv run chatdku-ingest
```

To rebuild an existing index after updating documents, chunk settings, or upgrading from an older index without `document_store.json`:

```bash
uv run chatdku-ingest --replace
```

### 4. Run the agent

```bash
# Interactive mode
uv run agent

# Single-question mode
uv run agent "How many majors are there in DKU?"

# Debug logging (shows planner tool calls, observations, and gate decisions)
CHATDKU_LOG_LEVEL=DEBUG uv run agent "What are the requirements for the Behavioral Science / Neuroscience major?"
```

### 5. Run the offline test suite

All unit tests run deterministically offline without an LLM, network access, or local corpus files under `data/`:

```bash
uv run python -m unittest discover -s tests -v
```

### Important Setup Issues & Compatibility Notes

1. **Missing `docx2txt` dependency in original `pyproject.toml`**: `loader.py` declares `.docx` in `SUPPORTED_SUFFIXES`, so ingesting `.docx` files initially failed with `ModuleNotFoundError: No module named 'docx2txt'`. `docx2txt` has been added to `pyproject.toml` (and is now used as a resilience fallback behind the stdlib OOXML parser).
2. **Blank local embedding model in `.env.example`**: `.env.example` defaults `CHATDKU_EMBEDDING_PROVIDER=local` while leaving `CHATDKU_LOCAL_EMBEDDING_MODEL` empty; set a model name (e.g., `BAAI/bge-small-en-v1.5` or `intfloat/multilingual-e5-small`) or configure `CHATDKU_EMBEDDING_PROVIDER=tei` before running ingestion.
3. **Rebuilding legacy indexes for `read_document`**: Indexes created before structured ingestion lack `data/index/document_store.json` and unified unit metadata. Run `uv run chatdku-ingest --replace` once to populate both.
4. **Embedded Qdrant `--replace` & DSPy 3.4.0 compatibility (fixed in code)**: Two latent framework issues discovered during setup and evaluation—embedded Qdrant keeping deleted collection points on `--replace` and DSPy 3.4.0 `record_history()` colliding with `ToolMemory`/`ConversationMemory`'s `.history` attribute—are fixed directly in the codebase (see below).

---

## Repository Structure

```text
src/chatdku/
  agent.py                    # End-to-end DSPy Agent wiring search + read_document + gate + synthesizer
  cli.py                      # Local interactive & single-question CLI (`uv run agent`)
  config.py                   # Environment-backed Settings (including CHATDKU_MAX_ITERATIONS)
  setup.py                    # LlamaIndex embedding setup & provider health check
  ingestion/
    cli.py                    # Ingestion CLI (`uv run chatdku-ingest`)
    loader.py                 # Source discovery, SHA-256 hashing, and load_parsed_sources()
    parser.py                 # Format-aware parsers (PDF adaptive plain/layout + outline, DOCX OOXML, MD, plain) & clean_text()
    chunker.py                # Unit-local, structure-aware chunking with contextual headers & unified metadata
    document_store.py         # Atomic version-1 writer/loader for clean unprefixed document_store.json
    manifest.py               # Atomic manifest.json with per-source parsing quality telemetry
    pipeline.py               # Embedded Qdrant indexing, --replace purge fix, and store/manifest persistence
  modules/
    citations.py              # Deterministic source cataloging, inline [n] validation & Sources footer rendering
    planner.py                # Bounded multi-step DSPy tool planner (per-turn reset + full turn tool_events)
    prompts.py                # Prompt instructions for query rewrite, planning, gating, and cited synthesis
    program_gate.py           # Safety & evidence sufficiency gate (ALLOW / CLARIFY / INSUFFICIENT)
    query_rewrite.py          # Conversation- and tool-aware query rewriter
    synthesizer.py            # Evidence-grounded response generator with available_sources catalog
    conversation_memory.py    # Sliding-window conversation memory (isolated from DSPy Module.history)
    tool_memory.py            # Sliding-window tool memory (isolated from DSPy Module.history)
  tools/
    retrieval.py              # RetrievedDocument, payload deserialization, and location-aware format_documents()
    vector_retriever.py       # Semantic retrieval over embedded Qdrant
    keyword_retriever.py      # BM25 keyword retrieval over Qdrant payloads
    document_reader.py        # Whitelist-guarded DocumentReader (`read_document`) over document_store.json
tests/
  test_ingestion.py           # 27 offline unit tests for cleaning, PDF/DOCX/MD parsing, chunking, store, manifest
  test_source_context.py      # 31 offline unit tests for DocumentReader, format_documents, Planner & memory isolation
  test_citations.py           # 9 offline unit tests for source extraction, deduplication, validation & refusal handling
docs/
  ingestion.md                # Ingestion operational guide
  agent.md                    # Agent runtime & diagnostics guide
```

---

## Engineering Improvements

This fork implements **three integrated improvements** spanning the full RAG-to-Agent lifecycle—an upstream **Structured Ingestion & Knowledge Layer**, a middle **On-Demand Source Context & Agent Reliability Layer**, and a user-facing **Deterministic Citation Grounding Layer**—with **zero new external runtime dependencies** beyond fixing the missing `docx2txt` fallback, while preserving the existing DSPy + LlamaIndex + embedded Qdrant architecture.

### 1. Structure-Aware Ingestion, Cleaning, Contextual Chunking & Document Store

**Problem**: Auditing the original ingestion pipeline on a real 435-page PDF (`ug_bulletin_2025-2026.pdf`) and a 55K-char Word FAQ (`Advising FAQ (12-19-24 Update).docx`) surfaced four compounding data-quality failures:
- **Layout noise pollution**: 72/835 chunks contained TOC dot leaders (`........`), and 426/835 (>51%) carried repeated `Back to TOC` running headers.
- **PDF kerning splits & fragmentation**: `pypdf` plain extraction split words and page numbers on TOC and calendar pages (`Beha vio ra l Science ... 1 1 7`, `Dece mber`, `classe s begin`), fracturing Page 7 alone into 15 chunks. Conversely, enabling `extraction_mode="layout"` globally caused glued words on body pages (`yearinwhichyoumatriculated...`).
- **Destroyed document structure**: `SimpleDirectoryReader` flattened the entire `.docx` into 1 unstructured record with `page_label=None`, discarding 19 real `Heading4` categories and 99 `Heading6` Q&As, and ignored the PDF's 1,242 hierarchical outline bookmarks.
- **Embedding dilution & broken `--replace`**: LlamaIndex's default `MetadataMode.EMBED` prepended `source_sha256` and raw metadata keys to every chunk vector; embedded Qdrant's `delete_collection()` retained old points on `--replace`, silently doubling chunk counts.

**Solution**:
- **Format-aware parsing ([parser.py](src/chatdku/ingestion/parser.py))**:
  - **PDF**: Runs one plain-extraction pass to build a document vocabulary, extracts hierarchical `reader.outline` heading paths (filtering control-character bookmarks such as `\x04`), and applies **adaptive per-page extraction**—re-extracting with `extraction_mode="layout"` only when a page triggers kerning-split signals (spaced digits, single-letter ratio ≥ 0.08, or corpus-vocabulary fragment pairs like `Dece mber`), and accepting layout only if it passes a glued-word guard (`[A-Za-z]{25,}`).
  - **DOCX**: Uses Python stdlib `zipfile` + `xml.etree.ElementTree` over `word/document.xml` to preserve `Heading1–6` hierarchy and inline tables in document order, splitting oversized sections (>4,500 chars) at Q&A block boundaries into `(Part 1)`/`(Part 2)` units, with `docx2txt` paragraph grouping as a resilience fallback.
  - **Markdown & plain text**: Fence-aware ATX heading parsing for `.md`, and paragraph grouping (~2,500 chars) for `.txt`/`.html`/`.json` or headingless documents.
  - **Conservative `clean_text()`**: Normalizes invisible spaces/control chars, removes standalone `Back to TOC` lines, folds ≥5-dot leaders to ` ... ` (preserving decimals like `3.5 GPA` and standard `...`), and collapses excess whitespace.
- **Structure-aware contextual chunking ([chunker.py](src/chatdku/ingestion/chunker.py))**: Keeps cohesive semantic blocks whole, applies `SentenceSplitter` only to oversized blocks (so overlap never bleeds across pages or Q&As), merges/drops <30-char noise fragments, prepends a concise retrieval header (`[source_path | Page X/Y | heading_path]`) to `TextNode.text` only, attaches unified metadata (`unit_type`, `unit_index`, `unit_label`, `total_units`, `section_heading`), uses deterministic `uuid.uuid5` node IDs, and sets `excluded_embed_metadata_keys=list(metadata)` so hashes never dilute embeddings.
- **Clean Document Store & Quality Manifest ([document_store.py](src/chatdku/ingestion/document_store.py), [manifest.py](src/chatdku/ingestion/manifest.py), [pipeline.py](src/chatdku/ingestion/pipeline.py))**: Atomically writes `data/index/document_store.json` (version 1) containing clean, unprefixed page/section text for downstream reads, extends `manifest.json` with per-source parsing telemetry (`unit_type`, `unit_count`, `chunk_count`, `empty_units`, `has_structure`, `parser`), and purges collection points via `client.delete(..., points_selector=Filter())` before `delete_collection()` on `--replace`.

### 2. On-Demand Source Context (`read_document`), Location Propagation & Agent Reliability

**Problem**: Even on a clean index, search-only Top-K retrieval cannot reliably answer cross-page enumeration or multi-page policy questions (e.g., *"How many majors are there in DKU?"*, where the Majors TOC spans Pages 6–8). Furthermore, `format_documents()` discarded page/section metadata while emitting noisy `URL: No URL` lines, and two latent state bugs affected multi-turn runs.

**Solution**:
- **`DocumentReader` / `read_document` tool ([document_reader.py](src/chatdku/tools/document_reader.py), [agent.py](src/chatdku/agent.py))**: Registered as the planner's third tool (`read_document(source_path, start, end=None)`). Reads clean page/section text directly from `document_store.json` using an **exact-key whitelist** (never touching arbitrary filesystem paths; blocks `../.env`, `/etc/passwd`, etc., and lists valid indexed sources on typos so the planner can self-correct). Enforces `MAX_UNITS_PER_CALL = 5` and `MAX_CHARS_PER_CALL = 8,000` (fitting comfortably within the planner's 16,000-char trajectory budget) with clear continuation hints when clamped.
- **Location-aware search observations ([retrieval.py](src/chatdku/tools/retrieval.py))**: `format_documents()` now emits `Location: Page X of Y` (PDF) or `Location: Section X of Y (Label)` (non-PDF, with legacy `page_label` fallback) and `Section: ...`, and omits `URL:` when no real URL exists.
- **Configurable step budget & on-demand prompting ([config.py](src/chatdku/config.py), [prompts.py](src/chatdku/modules/prompts.py))**: Added `CHATDKU_MAX_ITERATIONS` (default `4`, validated `>= 1`, explicit constructor override still honored) and updated `RETRIEVAL_PLAN_INSTRUCTIONS` so the planner searches first, switches to `read_document` for truncated lists, multi-page policies, or catalog/counting TOC checks, and calls `finish` directly for single-fact answers already complete in search results.
- **Latent multi-turn state bugs fixed ([planner.py](src/chatdku/modules/planner.py), [tool_memory.py](src/chatdku/modules/tool_memory.py), [conversation_memory.py](src/chatdku/modules/conversation_memory.py))**:
  1. **Planner `trajectory_summary` leak**: `Planner.forward()` never reset `self.trajectory_summary` between turns (nor did `Agent.reset()`), leaking 997–2,620 chars of stale summaries from earlier truncated turns into later unrelated questions. Fixed by resetting `self.trajectory_summary = ""` at the start of `Planner.forward()` and inside `Agent.reset()`.
  2. **DSPy 3.4.0 `.history` collision crash**: Both `ToolMemory` and `ConversationMemory` subclass `dspy.Module` and stored dataclass entries in `self.history`. When compression triggered `self.compressor(...)`, DSPy 3.4.0's `record_history()` appended raw LM-trace `dict`s to `self.history`, crashing the next turn with `TypeError: asdict() should be called on dataclass instances`. Fixed by storing entries in `self.entries`.

### 3. Deterministic Source Cataloging & Verified Inline Citations

**Problem**: Prompt-only citation instructions let an LLM invent page numbers, duplicate sources observed across both search and `read_document`, leave numbering gaps (e.g., `[3]` without `[1]`), or attach misleading source lists to refusals.

**Solution**:
- **Deterministic source extraction ([citations.py](src/chatdku/modules/citations.py), [planner.py](src/chatdku/modules/planner.py))**: `Planner.forward()` preserves all turn observations in `tool_events` (including any earlier step evicted into `trajectory_summary`). Before synthesis, `extract_sources()` deterministically parses `Source` / `Location` / `Section` headers from both `format_documents()` and `DocumentReader.read()`, merges duplicate `(source_path, unit_type, unit_index)` entries across tools, ignores failed tool calls, and produces a numbered `available_sources` catalog.
- **Grounded inline synthesis & post-validation ([synthesizer.py](src/chatdku/modules/synthesizer.py), [prompts.py](src/chatdku/modules/prompts.py), [agent.py](src/chatdku/agent.py))**: `Synthesizer` receives `available_sources` and cites supporting claims inline with `[1]`, `[2]`. Afterward, `validate_and_append_sources()` strips any out-of-range/hallucinated citation numbers (preserving Markdown links `[text](url)`), renumbers valid citations sequentially by first appearance, removes any redundant model-written `Sources:` block, and appends a uniform `Sources:` footer containing **only** sources actually cited. When `ProgramGate` returns `CLARIFY` or `INSUFFICIENT`, `Agent` omits the footer and returns `citations=[]`.

### Resulting Data Flow

```text
[Ingestion]
data/documents/*
  → parse_source() (adaptive PDF plain/layout + outline; DOCX OOXML; MD; plain) + clean_text()
  ├──→ chunk_parsed_sources() → TextNodes (contextual header + unified metadata, excluded_embed_metadata_keys) → Qdrant
  ├──→ write_document_store() → data/index/document_store.json (clean, unprefixed page/section text)
  └──→ write_manifest()       → data/index/manifest.json (inventory + parsing quality telemetry)

[Query]
User Question → QueryRewrite
  → Planner (budget = CHATDKU_MAX_ITERATIONS, fresh trajectory_summary each turn, full tool_events preserved):
      Step 1: vector_search / keyword_search → returns chunks with Source + Location + Section
      Step 2+: read_document(source_path, start, end) ONLY when excerpts are incomplete/cross-page
      Final:  finish
  → ProgramGate (ALLOW / CLARIFY / INSUFFICIENT)
  → (if ALLOW) extract_sources(tool_events) → Synthesizer(available_sources)
             → validate_and_append_sources() → grounded response with verified inline [n] + Sources footer
  → (if CLARIFY / INSUFFICIENT) gate.safe_response (no Sources footer)
```

---

## Evaluation & 3-Stage Ablation

Evaluated locally against a two-document DKU corpus (the 435-page *Undergraduate Bulletin 2025–2026* PDF and *Advising FAQ* DOCX; neither document nor index is committed to this repo) across three stages:
- **Baseline**: Original unmodified codebase and index.
- **`+Structured Ingestion`**: New ingestion pipeline and rebuilt index, evaluated with the original search-only agent (no `read_document`, no planner/memory fixes, no citation grounding).
- **Full (`+Source Context & Citations`)**: All three improvements active together.

### Offline Unit Tests

`uv run python -m unittest discover -s tests -v` → **67 tests, OK** (`27` in `tests/test_ingestion.py`, `31` in `tests/test_source_context.py`, `9` in `tests/test_citations.py`).

### Layer 1: Index Quality

| Metric | Baseline | `+Structured Ingestion` | Full |
| :--- | :---: | :---: | :---: |
| Total chunks (PDF / DOCX) | 835 (800 / 35) | **790** (677 / 113) | **790** (677 / 113) |
| Chunks with TOC dot leaders (`.....`) | 72 | **0** | **0** |
| Chunks with `Back to TOC` header noise | 426 | **0** | **0** |
| PDF Page 7 chunk count / kerning broken | 15 / `true` | **2 / `false`** | **2 / `false`** |
| PDF Page 118 glued-word regression | `false` | **`false`** | **`false`** |
| DOCX distinct addressable units | 1 | **20** | **20** |
| Unified metadata completeness | 0.0% | **100.0%** | **100.0%** |
| Quality manifest / `document_store.json` | `false` / `false` | **`true` / `true`** | **`true` / `true`** |

### Layer 2: Retrieval Quality (10 Queries, `top_k=8`, No LLM)

| Retriever | Metric | Baseline | `+Structured Ingestion` | Delta |
| :--- | :--- | :---: | :---: | :---: |
| **VectorRetriever** | Hit@3 / Hit@8 | 8/10 / 9/10 | **9/10** / 9/10 | +1 Hit@3 |
| **VectorRetriever** | MRR | `0.6333` | **`0.8500`** | **+0.2167** |
| **VectorRetriever** | Noisy chunks in Top-8 (of 80) | 45 | **0** | **-45** |
| **KeywordRetriever** | Hit@3 / Hit@8 | 10/10 / 10/10 | **10/10 / 10/10** | Held |
| **KeywordRetriever** | MRR | `0.9333` | `0.8833` | -0.0500 |
| **KeywordRetriever** | Noisy chunks in Top-8 (of 80) | 36 | **0** | **-36** |

Notable per-query shifts: Vector search recovered `R1` (*Behavioral Science Neuroscience major*: rank 6 → **1**), `R3` (*Majors listed in alphabetical order*: miss → **1**), `R6` (*Spring 2026 calendar*: rank 3 → **1**, both vector & keyword), and `R8` (*CR/NC PE limit*: rank 3 → **1**). See Failure Analysis below for `R7`.

### Layer 3: End-to-End Agent Ablation (6 Scenarios)

| Case | Scenario | Baseline | `+Structured Ingestion` | Full (`+Source Context & Citations`) |
| :--- | :--- | :--- | :--- | :--- |
| **E1** | *How many majors are there in DKU?* (cross-page enumeration) | `INSUFFICIENT` | `INSUFFICIENT` | **`ALLOW`** via `read_document` (pp. 5–7, 8) → 14 top-level majors; **2 verified citations** (`[1]` p.6, `[2]` p.7; `0` invalid) |
| **E5** | *How many credits can I take on a CR/NC basis?* (multi-turn immediately after E1, no reset) | `ALLOW` (`summary=1531`) | `CLARIFY` (`summary=1852`) | **`ALLOW`**, `read_document=false`, **`summary=0`**; **4 verified citations** (`0` invalid; no crash, no state leak) |
| **E2** | *Required courses for Behavioral Science / Neuroscience* (cross-page requirements) | `ALLOW` | `ALLOW` | **`ALLOW`** via `read_document` (pp. 117–118); **2 verified citations** (`[1]` p.117, `[2]` p.118; `0` invalid) |
| **E3** | *Requirements to make the Dean's List* (single-fact, after `reset()`) | `ALLOW` (leaked `summary=2620` from E2) | `ALLOW` (`summary=997`) | **`ALLOW`**, `read_document=false`; **6 verified citations** (`0` invalid) |
| **E4** | *Incomplete grade deadline on academic probation* (single-fact DOCX, after `reset()`) | `ALLOW` (17.52s) | `ALLOW` (8.80s, leaked `summary=997` from E3) | **`ALLOW`** (9.74s), `read_document=false`, **`summary=0`**; **4 verified citations** (`0` invalid) |
| **E6** | *2028–2029 undergraduate tuition* (out-of-scope) | `INSUFFICIENT` | `INSUFFICIENT` | **`INSUFFICIENT`**, `read_document=false`, **`0` citations, no `Sources:` footer** (clean safe refusal) |

Citation summary on Full Stage: **5/5 `ALLOW` responses cited verified sources (100% presence)**, **18/18 inline citations valid (0 hallucinated indices stripped)**, and **1/1 refusal (`E6`) kept free of misleading source footers**.

> Latency note: Because DSPy caches identical LLM prompt/response pairs locally across runs, individual step latencies in repeated runs (e.g., cached planner steps on `E2`/`E3`/`E6`) can be faster than cold uncached execution (~15–30s).

---

## Failure Analysis, Tradeoffs & Known Limitations

- **Single-Q&A chunk granularity tradeoff (`R7` vector miss, `R5`/`R9` keyword rank shift)**: In Baseline, the Advising FAQ was lumped into ~2,600-char chunks bundling several neighboring Q&As, which helped dense recall on `R7` (*"deadline to declare a major"*) while making individual answers noisy. Splitting by real `Heading6` Q&As gives precise 1-Q&A chunks (`R8` 3→1, `R9` 0.8456, `E4` latency -42%), but `R7`'s standalone Q&A uses *"no later than"* rather than *"deadline"*, so dense retrieval drops out of Top-8 while `KeywordRetriever` still ranks it **#1**. Keeping clean Q&A boundaries is a deliberate tradeoff—hybrid search (`vector_search` + `keyword_search`) plus `read_document` covers the gap.
- **Heuristic PDF kerning detection & scanned PDFs**: The corpus-vocabulary fragment-pair check requires both split halves to be ≥4 letters and relies on empirical thresholds tuned on the DKU Bulletin. Image-only / scanned PDFs still require external OCR prior to ingestion.
- **Single-call read bounds & page numbering**: `read_document` caps each call at 5 units and 8,000 characters; lists spanning more than 5 pages require multiple planner iterations (bounded by `CHATDKU_MAX_ITERATIONS`). Also, `unit_index` reflects physical 1-based PDF page numbers, which may differ from printed Roman/Arabic footer numbers in PDFs with front matter.
- **Citation entailment vs structural verification**: `citations.py` deterministically verifies that every inline `[n]` maps to a real source page/section observed during the turn (eliminating fabricated numbers and broken footers), but does not run a secondary NLI/LLM entailment judge to prove that a specific sentence is semantically entailed by source `[n]`. Adding an optional entailment check or span-level quote verifier is a natural future extension.
- **Planner eviction visibility (out-of-scope follow-up)**: When `Planner.forward()` evicts an older step past 16,000 characters, it updates `self.trajectory_summary` for `ProgramGate` and `Synthesizer` (and now preserves all `tool_events` for citation cataloging) but does not pass `trajectory_summary` back into subsequent `self.predict(...)` iterations. Preserving the existing `Planner` signature was intentional here; feeding `trajectory_summary` back into the planner loop is a natural next improvement.
