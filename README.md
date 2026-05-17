# Legal Case Analyst Agent: Technical Interview Solution
Fletchers Solicitors — Take-Home Technical Assessment Solution

A Python-based AI agent that answers natural language questions about a personal injury case by retrieving and synthesising information from multiple case documents using BM25 retrieval and a tool-calling LLM agent.

---

## Project Structure

```
.
├── agent.py          # Main agent logic — model setup, tool definitions, CLI entry point
├── mock.py           # Mock mode — runs BM25 retrieval and returns a hardcoded InjuryTimeline (no LLM)
├── models.py         # Pydantic data models — InjuryTimeline, TimeLineEntry, SearchResult
├── retrieval.py      # BM25Retriever — document loading, chunking, indexing, and search
├── docs/             # Case documents as markdown files (input corpus)
├── README.md
└── requirements.txt
```

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your API key

**OpenAI (default):**
```bash
export OPENAI_API_KEY=sk-...
```

**Anthropic:**
```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

### 3. Run the agent

**Default question, GPT-4o:**
```bash
python agent.py
```

**Custom question:**
```bash
python agent.py --question "What injuries did the claimant sustain and what is her prognosis?"
```

**Anthropic Claude:**
```bash
python agent.py --model anthropic:claude-opus-4-5
```

**Local Ollama model:**
```bash
python agent.py --model ollama:qwen2.5 --small-model
```

**Mock mode (no API key needed):**
```bash
python agent.py --mock
```

---

## CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--question` | *Summarise the claimant's injury timeline...* | Natural language question to ask the agent |
| `--model` | `openai:gpt-4o` | Model string: `openai:<model>`, `anthropic:<model>`, `ollama:<model>` |
| `--docs_dir` | `./docs` | Directory containing the markdown case documents |
| `--small-model` | `False` | Tighter retrieval limits and a compact system prompt — recommended for smaller/local models |
| `--mock` | `False` | Skip the LLM entirely; run BM25 retrieval and return a hardcoded timeline |
| `--no-save-chunks` | `False` | Skip writing `chunks.json` to disk |

---

## Design Decisions

### Retrieval: BM25 over semantic search

BM25 was chosen over embedding-based semantic search for several deliberate reasons:

- **No external dependencies at runtime** — no vector database, no embedding model API calls, no GPU required.
- **Legal text is term-heavy** — case documents contain precise terminology (e.g. "WAD Grade II", "C5/C6", "Naproxen 250mg") that BM25 handles well through exact term matching. Semantic search can blur these distinctions.
- **Fully inspectable** — `chunks.json` and `log.txt` make it easy to see exactly what was retrieved for any query, which matters for legal work.
- **Fast and deterministic** — no non-determinism introduced by embedding drift or approximate nearest-neighbour indexes.

The retriever chunks documents with a configurable word window (default 300 words) and overlap (default 50 words) to balance context richness against chunk granularity.

### Agent framework: PydanticAI

PydanticAI was chosen because it integrates cleanly with Pydantic models for structured outputs, supports multiple LLM providers through a uniform interface, and has a straightforward tool registration API. The agent is given three tools: `list_documents`, `search_documents`, and `read_document`. This follows the pattern of letting the model decide how to retrieve rather than pre-injecting document content into the prompt.

### Structured output: Pydantic models

The agent is constrained to return an `InjuryTimeline` object (defined in `models.py`) with typed fields for claimant name, incident date, timeline entries, prognosis, and source documents. Each `TimeLineEntry` includes a `source_document` field, enforcing citation at the data model level rather than relying on prompt instructions alone.

### Two system prompts: full and small

A `--small-model` flag switches between a detailed system prompt (for capable frontier models) and a more prescriptive step-by-step prompt designed for smaller models that need explicit instruction ordering. The small-model config also reduces `top_k` retrieval and truncates chunk lengths to avoid context overflow.

### Mock mode

`mock.py` runs the full BM25 retrieval pipeline (so it exercises the real retrieval code) and returns a hardcoded `InjuryTimeline`. This is useful for testing the retrieval layer, validating the output schema, and demoing the system without an API key.

---

## Output

After each run, three files are written to the working directory:

- **`output.json`** — the full `InjuryTimeline` as structured JSON
- **`chunks.json`** — all BM25 document chunks with metadata, for inspection
- **`log.txt`** — full debug log including all tool calls, search results, and scores

Console output prints the timeline in a readable format with event details, symptoms, and source document citations.

---

## Limitations & What I'd Improve With More Time

### Current limitations

- **BM25 has no semantic understanding** — a query for "neck pain" won't match a chunk that only mentions "cervical discomfort" unless those exact tokens appear. Hybrid retrieval (BM25 + embeddings with RRF fusion) would be more robust.
- **Chunking is naive** — fixed word windows can split mid-sentence or mid-section. A structure-aware chunker (splitting on markdown headings) would produce cleaner chunks for these documents.
- **No re-ranking** — results are returned by raw BM25 score. A cross-encoder re-ranker would improve precision, especially when chunks from multiple documents have similar scores.
- **Context window management is manual** — the `chunk_word_limit` truncation for small models is a crude workaround. A proper token counter and dynamic context budget would be more robust.
- **No evaluation harness** — there is no automated check that the agent's output covers the key timeline events or cites the right documents. This makes regressions invisible.

### What I'd do next

- **Hybrid retrieval** — combine BM25 with a dense retriever (e.g. `text-embedding-3-small`) and fuse scores with Reciprocal Rank Fusion. This handles both exact-match legal terminology and paraphrase queries.
- **Structure-aware chunking** — split on markdown `##` and `###` headings to keep sections intact, falling back to word windows only when sections are too large.
- **Evaluation suite** — write a simple eval that checks `documents_used` against a ground-truth set and validates that key dates (15 March 2024, etc.) and events appear in the timeline. This could run as part of CI.
- **Streaming output** — for longer runs, stream timeline entries to stdout as the agent produces them rather than waiting for the full structured result.
- **Async support** — `agent.run_sync` blocks. For a service context, switching to `agent.run` with an async event loop would allow concurrent requests.

### At scale (1000+ documents)

BM25 over 1000 documents would still be fast (BM25 is O(n) in chunks, not documents), but the index would grow large in memory. The right move at that scale is:

1. Move to a vector database (e.g. Qdrant, Weaviate, or pgvector) with pre-computed dense embeddings, backed by BM25 as a fallback.
2. Add a document-level metadata filter before chunk retrieval — e.g. filter by date range or document type before running BM25, to reduce the search space.
3. Introduce a two-stage retrieval pipeline: a fast first-pass retriever narrows to a candidate set, a cross-encoder re-ranker selects the top-k from that set.
4. Consider document summarisation as a separate pre-processing step so the agent can navigate the corpus at a higher level before drilling into chunks.
