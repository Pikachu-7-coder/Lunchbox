
<img width="1912" height="906" alt="Screenshot 2026-12-26 211824" src="https://github.com/user-attachments/assets/9a6e6201-9ade-4672-a93a-10d7308feb70" />




# Parser & Normalizer Pipeline

A modular data-ingestion pipeline that follows `parser-&-normalizer-pipeline-project-context.md`:

> Parse any file → clean it → normalize it → cut into chunks → convert to vectors →
> store in a database → search by meaning → let an LLM answer with citations.

**Runs with zero setup and no API key.** Python 3.10+ standard library only for the core.
The AI model key is added later via `.env`; until then Q&A uses an extractive fallback.

---

## Quick start

```powershell
cd C:\Users\ABC\parser-normalizer-pipeline

python run.py doctor                  # configuration + optional dependency status
python run.py init                    # create folders + SQLite database
python run.py inspect data/raw/sample.md   # Phase 1+2: typed elements, before/after
python run.py ingest data/raw         # Phase 1-5: parse, clean, normalize, chunk, embed, store
python run.py search "invoice total"  # Phase 5: semantic search
python run.py ask "What is the total and who is the customer?"  # Phase 6: Q&A
python run.py stats                   # row counts
```

To ingest your own files from Downloads:

```powershell
python run.py ingest "C:\Users\ABC\Downloads\Resume.pdf" "C:\Users\ABC\Downloads\smartsheet.csv"
```

Install-style usage is also available:

```powershell
pip install -e .
pipeline doctor
```

### Sample files in `data/raw`

| File | Type | Searchable content |
|---|---|---|
| `acknowledgement.pdf` | PDF | Aadhaar, SRN, INR 75.00 (real PDF copied from Downloads) |
| `project.json` | JSON | Project Apollo, warehouse automation, budget |
| `remote_work_handbook.docx` | DOCX | remote work, 500 USD stipend, core hours |
| `revenue_chart.png` | Image | Revenue 2.4M USD, Asia Pacific, Cloud Storage |
| `sample.md` | Markdown | Invoice INV-2026-0042, Acme Corporation |

Regenerate them with `python scripts/create_samples.py`. Image text is read from
embedded PNG metadata (drawn text as well); install `pytesseract` + Tesseract for
real OCR, or add an API key later to use Qwen-VL for image understanding.

Example searches after `python run.py ingest data/raw`:

```powershell
python run.py search "revenue"          # top hit: revenue_chart.png
python run.py search "Project Apollo"   # top hit: project.json
python run.py search "Aadhaar"          # top hit: acknowledgement.pdf
python run.py ask "What is the home office equipment stipend?"
```

---

## Project layout

```
parser-normalizer-pipeline/
├── run.py                      # zero-install entry point
├── pyproject.toml              # optional editable install / extras
├── requirements.txt            # optional dependencies (commented explanations)
├── .env.example                # copy to .env; add API keys later
├── sql/postgres_schema.sql     # equivalent schema for PostgreSQL + pgvector
├── data/
│   ├── raw/                    # input files (sample.md included)
│   ├── processed/              # per-document JSON artifact of each ingest
│   └── db/pipeline.sqlite3     # created on first run
├── src/pipeline/
│   ├── config.py               # env + .env settings
│   ├── models.py               # Element / NormalizedRecord / Chunk / PipelineResult
│   ├── schemas.py              # target schema + validation
│   ├── pipeline.py             # orchestrator: ingest / search / ask
│   ├── cli.py                  # CLI commands
│   ├── ai/
│   │   ├── http.py             # stdlib JSON HTTP client
│   │   └── llm.py              # Qwen chat, schema mapping, grounded Q&A
│   └── stages/
│       ├── parse.py            # Unstructured.io + built-in fallbacks
│       ├── clean.py            # filters, whitespace, dedup
│       ├── normalize.py        # rules (+ optional LLM), type/unit coercion
│       ├── chunk.py            # group by title, ~1500 chars with overlap
│       ├── embed.py            # local / API / hash embeddings
│       └── store.py            # SQLite + pgvector stores
└── tests/test_pipeline.py      # smoke tests
```

---

## Lunchbox AI (Streamlit web app)

`lunchbox/app.py` is the Lunchbox AI web application: universal file parsing
(PDF, scanned PDF, image, Excel, CSV, DOCX, text/JSON), AI schema normalization,
a SQLite knowledge vault, and chat over the stored records.

Run it:

```powershell
python lunchbox.py
# or
streamlit run lunchbox/app.py
```

Then open **http://localhost:8501**. Double-click `run_lunchbox.bat` for a
launcher with a console window.

To run it as a **desktop-style window** (no browser tabs or address bar), use:

```powershell
python lunchbox_desktop.py
```

or double-click `run_lunchbox_desktop_web.bat`. This starts the Streamlit server
if needed and opens Edge/Chrome in app mode at `http://localhost:8501`.

The sidebar has an **AI Provider** selector:

- **SmolVLM (local, offline)** — default in the dedicated launcher. Runs a small
  vision-language model fully in-process for OCR (no API key, no internet after
  download). OCR text is stored as the record's raw content; **normalization and
  Q&A are handled by local Qwen2.5-3B-Instruct (`qwen2.5:3b`) through Ollama**,
  with a rule-based fallback and local 256-dim hash embeddings. Install the text
  model once with `ollama pull qwen2.5:3b` (plus `ollama pull nomic-embed-text`).
  Launch with `run_lunchbox_smolvlm.bat` (or set `PIPELINE_AI_PROVIDER=smolvlm`).
  OCR models are cached in `HF_HOME` (`D:\hf_cache` here). Defaults:
  `SmolVLM-500M-Instruct`, FP32, 4 CPU threads, images resized to
  1800–2200 px. Set `SMOLVLM_QUANTIZE=int8` for ~1 GB RAM and ~2x faster
  inference with a small accuracy trade-off; `SMOLVLM_MODEL=SmolVLM-256M-Instruct`
  is the smallest fallback. See `.env.example` and `src/pipeline/ai/smolvlm_ocr.py`.
- **Localhost (Ollama)** — Uses `http://localhost:11434/v1` with
  `qwen2.5vl:3b` for OCR/layout and `qwen2.5:3b` (Qwen2.5-3B-Instruct) for
  normalization, JSON and Q&A. Install both with
  `ollama pull qwen2.5vl:3b` and `ollama pull qwen2.5:3b`. No API key or
  internet needed. Change via `PIPELINE_AI_PROVIDER`,
  `PIPELINE_LOCAL_BASE_URL`, `PIPELINE_LOCAL_VISION_MODEL`,
  `PIPELINE_LOCAL_TEXT_MODEL` in `.env`.
- **OpenRouter** — uses the API key from `.env` (or pasted into the sidebar),
  with Groq fallback on rate limits when `GROQ_API_KEY` is set.

**RAG vector vault:** every ingested record is embedded locally with Ollama's
`nomic-embed-text` (768 dimensions) and stored in the `embedding` column of
`lunchbox_vault.db`. The Database tab has a semantic vector search, and the Ask
tab embeds the question and sends only the top-K most similar records to the
reasoning model. Older records are backfilled automatically on first search.
Tune with `PIPELINE_LOCAL_EMBED_MODEL` and `PIPELINE_RAG_TOP_K` in `.env`, or
the "RAG top K" control in the sidebar.

Model routing fields (vision / normalizer / Q&A) can be changed in the sidebar. If `GROQ_API_KEY` is set in `.env`,
rate-limited OpenRouter calls automatically retry through Groq
(`openai/gpt-oss-120b` for text). Image requests keep the OpenRouter warning
path because this Groq key has no vision model.

The previous Tkinter GUI is preserved at `lunchbox/desktop_app.py` and can be
launched with `run_lunchbox_desktop.bat`. The original root `desktop_app.py`
entry point also still works.

Tabs (numbered in workflow order):

| Tab | What you can do |
|---|---|
| **1. Ingest** | Add files/folder, run the full pipeline, watch live progress and summary |
| **2. Search** | Enter a word/phrase, set Top K; see Vector + Rerank scores; click a row for full chunk text |
| **3. Ask (RAG)** | Ask a question, see the reasoning answer and cited source chunks |
| **4. Database** | Refresh document/record/chunk counts, open the DB folder |
| **5. Models** | See which model handles each task, key status, reload models, Doctor |
| **6. Settings** | Create/open `.env`, reload settings, view full configuration |

The layout uses guide text, grouped sections, wider result columns and a larger
window. Long tasks run in a background thread, so the window stays responsive.
Change models in `.env` and click **Reload models** to apply without restarting.

Headless check of the GUI flows:

```powershell
python scripts/test_desktop_headless.py
```

End-to-end check of the offline SmolVLM provider (image, scanned PDF, JSON and
text; writes accuracy/timing/RAM report to `data/outputs/smolvlm_test/report.json`):

```powershell
C:\Users\ABC\smolvlm-ocr\venv\Scripts\python.exe scripts\test_lunchbox_smolvlm.py
```

Qwen text normalization + Q&A across three file types (PDF, JSON, TXT):

```powershell
C:\Users\ABC\smolvlm-ocr\venv\Scripts\python.exe scripts\test_lunchbox_qwen_three_files.py
```

Localhost/Ollama vision + text check (`qwen2.5vl:3b` -> `qwen2.5:3b`):

```powershell
C:\Users\ABC\smolvlm-ocr\venv\Scripts\python.exe scripts\test_lunchbox_localhost_image.py
```

## How each phase maps to the code

| Phase | Deliverable in this project | Where |
|---|---|---|
| 1 — Parse | Typed elements printed for a file/folder | `run.py inspect`, `stages/parse.py` |
| 2 — Clean | Before/after element comparison + counts | `stages/clean.py`, `inspect` output |
| 3 — Normalize | Validated JSON records with provenance | `stages/normalize.py`, `schemas.py`, `data/processed/*.json` |
| 4 — Store | SQLite tables (documents, records, chunks) | `stages/store.py`, `sql/postgres_schema.sql` |
| 5 — Embed + search | Vectors in pgvector/SQLite + top-k semantic search | `stages/embed.py`, `run.py search` |
| 6 — AI layer | Grounded answers with `[n]` citations | `ai/llm.py`, `run.py ask` |

---

## Model assignments (one model per task)

| Task | Model | Setting |
|---|---|---|
| Normalization + database schema mapping | `qwen/qwen3.5-9b` | `PIPELINE_NORMALIZE_MODEL` |
| RAG embeddings | `nvidia/nemotron-3.5-embed-8b:free` | `PIPELINE_EMBEDDINGS_MODEL` |
| RAG rerank | `nvidia/nemotron-3.5-rerank-8b:free` | `PIPELINE_RERANK_MODEL` |
| Q&A reasoning / multi-task | `qwen/qwen3.5-9b` | `PIPELINE_QA_MODEL` |
| Image parsing / vision | `qwen/qwen3-vl-8b-instruct` (max 1024 tokens) | `PIPELINE_VISION_MODEL` |

> `qwen/qwen2.5-vl-3b-instruct` and `qwen/qwen2.5-7b-instruct` are no longer
> served on OpenRouter. The closest available working Qwen models are used
> instead: Qwen3-VL-8B for vision and Qwen3.5-9B for normalization/JSON/Q&A.

All use the single `OPENROUTER_API_KEY` in `.env`. `get_settings()` reloads `.env`
on each process start; in the GUI click **Reload models**.

Behaviour:

- **Normalize** tries Gemma first. If that free endpoint is throttled, it falls
  back to the QA model, then the vision model. The model actually used is saved
  in each record's provenance (`normalize_model`).
- **Search** embeds the query with Nemotron Embed, retrieves candidates, and
  reranks them with Nemotron Rerank. Both scores appear in results.
- **Ask** reranks contexts and answers with Nemotron Ultra, with `[n]` citations.
- **Images** are OCR'd/described by Nemotron Super VL; the model is stored in the
  element metadata (`vision_model`).

If a free endpoint is unavailable or the daily quota is exhausted, the pipeline
degrades gracefully: hash embeddings, skip rerank, and extractive answers with
source markers. Set `PIPELINE_EMBEDDING_BACKEND=local` after installing
`sentence-transformers` for offline semantic embeddings.

> Free tiers are rate limited (~20 req/min, ~50 free-model requests/day until you
> buy 10 credits, then ~1000/day). The HTTP client retries 429s with backoff;
> rerank/embedding calls fall back immediately to avoid long waits.

---

## Configuration reference

All settings have environment-variable overrides (see `.env.example`):

| Variable | Default | Purpose |
|---|---|---|
| `PIPELINE_PARSE_BACKEND` | `auto` | `auto`, `unstructured`, `builtin` |
| `PIPELINE_PARSE_STRATEGY` | `fast` | `hi_res` enables layout/OCR models |
| `PIPELINE_DROP_CATEGORIES` | `Header,Footer,PageBreak` | boilerplate to remove |
| `PIPELINE_NORMALIZE_WITH_LLM` | `false` | LLM-assisted schema mapping |
| `PIPELINE_CHUNK_SIZE` / `PIPELINE_CHUNK_OVERLAP` | `1500` / `150` | chunk sizing |
| `PIPELINE_EMBEDDING_BACKEND` | `auto` | `local`, `api`, `hash`, `auto` |
| `PIPELINE_DB_BACKEND` | `sqlite` | `sqlite` or `postgres` |
| `PIPELINE_POSTGRES_DSN` | — | required when `PIPELINE_DB_BACKEND=postgres` |
| `PIPELINE_TOP_K` | `4` | chunks retrieved for Q&A/search |
| `PIPELINE_NORMALIZE_MODEL` | qwen3.5-9b | normalization / schema mapping |
| `PIPELINE_EMBEDDINGS_MODEL` | nemotron-3.5-embed-8b | RAG embeddings |
| `PIPELINE_RERANK_MODEL` / `PIPELINE_RERANK_CANDIDATES` | nemotron-3.5-rerank-8b / `12` | reranking |
| `PIPELINE_QA_MODEL` | qwen3.5-9b | reasoning / Q&A |
| `PIPELINE_VISION_MODEL` | qwen3-vl-8b-instruct | image OCR + description |

### Optional dependencies

```powershell
pip install pypdf python-docx          # PDF text + DOCX parsing
pip install sentence-transformers      # free local embeddings (recommended)
pip install jsonschema                 # stricter schema validation
pip install "psycopg[binary]"          # PostgreSQL + pgvector backend
pip install "unstructured[pdf]"        # layout-aware PDF parsing (heavy)
```

### PostgreSQL + pgvector

```powershell
# 1. install pgvector in PostgreSQL, create a database, then:
psql "$env:PIPELINE_POSTGRES_DSN" -f sql/postgres_schema.sql
```

```env
PIPELINE_DB_BACKEND=postgres
PIPELINE_POSTGRES_DSN=postgresql://user:password@localhost:5432/pipeline_db
```

---

## Design choices / gotchas

- **Provenance is never dropped.** Every chunk and record carries source file,
  page numbers, and element IDs, so answers can cite evidence.
- **Unstructured `hi_res` is heavy**; use `fast` for text PDFs, `hi_res` for scans
  and complex layouts (needs layout + OCR models).
- **Free API tiers throttle** (~50 requests/day on OpenRouter free models until
  credits are bought). The client retries/backoffs, falls back between models,
  and degrades to hash embeddings + extractive answers. Re-ingesting overwrites
  by stable ID rather than duplicating.
- **LLM normalization output is validated** against the target JSON schema
  before storage; invalid output is repaired and annotated with errors.
- **Hash embeddings are a demo fallback**, not semantic understanding. Use
  `local` (sentence-transformers) or `api` for real retrieval quality.
- Both backends use the same store interface, so switching database backends
  does not change pipeline code.

## Tests

No dependencies needed for the smoke test (it exercises all stages end-to-end):

```powershell
python scripts/smoke_test.py
```

With pytest installed:

```powershell
pip install pytest
python -m pytest -q
```
