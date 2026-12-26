# Lunchbox AI

An intelligent data normalization, parsing, and Retrieval-Augmented Generation (RAG) desktop/web app that lets users upload files, normalize unstructured data into a consistent JSON schema, store it in a local SQLite knowledge vault, and ask natural language questions to retrieve accurate answers grounded strictly in their documents. Lunchbox AI is the graphical front end of the [Parser & Normalizer Pipeline](../README.md) and runs fully offline with local AI models, or online through OpenRouter.

## 🚀 Features

* **Universal File Upload & Parsing:** Drag and drop multiple files — PDF (including scanned PDFs), PNG/JPG/JPEG/WEBP images, CSV, Excel (XLS/XLSX), DOCX, JSON/JSONL, and plain text/Markdown.
* **AI Normalization & Parsing:** Extracts structured data into a consistent target schema (`title, category, date, entities, key_metrics, action_items, summary`), normalizes dates to `YYYY-MM-DD` and numbers to numeric types, supports custom extraction hints, and falls back to rule-based normalization if the model is unavailable.
* **Offline OCR (SmolVLM):** Runs `SmolVLM-500M-Instruct` in-process for images and scanned PDFs — no API key and no internet after the model is downloaded. Model weights are cached in `HF_HOME`.
* **Local SQLite Knowledge Vault:** Every record stores its filename, file type, category, summary, normalized JSON, raw extracted text, and embedding vector in `lunchbox_vault.db`. Includes keyword/category filters, full record inspector, delete, and one-click CSV export.
* **Intelligent Q&A (RAG):** Embeds the question, ranks stored records by cosine similarity, and sends only the top-K most relevant records to the reasoning model, with answers citing filenames and Record IDs.
* **Semantic Vector Search:** Search the vault by meaning instead of keywords, with similarity scores shown for each result. Old records are backfilled with embeddings automatically.
* **Flexible AI Providers:** Choose **SmolVLM (local, offline)**, **Localhost (Ollama)**, or **OpenRouter** (with optional Groq fallback on rate limits). Model routing for vision, normalization, and Q&A can be edited in the sidebar or `.env`.

## 🛠️ Tech Stack

* **Language:** Python 3.10+
* **UI / Frontend:** Streamlit (`lunchbox/app.py`); optional standard-library Tkinter desktop GUI (`lunchbox/desktop_app.py`)
* **Parsing:** PyMuPDF (`pymupdf`), `python-docx`, `pandas` (CSV / Excel)
* **OCR / Vision:** Local `HuggingFaceTB/SmolVLM-500M-Instruct` via `transformers` + `torch`; optional `qwen2.5vl:3b` or `qwen/qwen3-vl-8b-instruct`
* **AI / LLM:** Local `qwen2.5:3b` (Qwen2.5-3B-Instruct) through Ollama for normalization and Q&A; optional OpenRouter `qwen/qwen3.5-9b` with Groq fallback
* **Embeddings:** Ollama `nomic-embed-text` (768-dim) or local 256-dim hash embeddings in SmolVLM mode
* **Storage:** SQLite (`lunchbox_vault.db`, table `parsed_records`)
* **API Client:** OpenAI Python SDK against OpenAI-compatible endpoints

## ⚙️ Installation & Setup

1. **Get the project:**
   ```bash
   git clone https://github.com/your-username/parser-normalizer-pipeline.git
   cd parser-normalizer-pipeline
   ```
   *(Or use the existing local checkout at `C:\Users\ABC\parser-normalizer-pipeline`.)*

2. **Install dependencies:**
   ```bash
   pip install streamlit pandas pymupdf python-docx openai
   pip install torch transformers          # only needed for offline SmolVLM OCR
   pip install -r requirements.txt         # optional core-pipeline extras
   ```
   On this machine the launchers prefer the dedicated venv `C:\Users\ABC\smolvlm-ocr\venv\Scripts\python.exe`, which already has `torch` and `transformers`.

3. **Set up environment variables:**
   Copy `.env.example` to `.env` in the project root. No API key is needed for the local providers; add keys only if you select OpenRouter:
   ```env
   PIPELINE_AI_PROVIDER=smolvlm
   PIPELINE_LOCAL_BASE_URL=http://localhost:11434/v1
   PIPELINE_LOCAL_TEXT_MODEL=qwen2.5:3b
   PIPELINE_LOCAL_EMBED_MODEL=nomic-embed-text
   PIPELINE_RAG_TOP_K=5

   # Optional: only for the OpenRouter provider / Groq rate-limit fallback
   # OPENROUTER_API_KEY=your_api_key_here
   # GROQ_API_KEY=your_groq_key_here
   ```

4. **Install local Ollama models** (for normalization, Q&A, and embeddings):
   ```bash
   ollama pull qwen2.5:3b
   ollama pull nomic-embed-text
   ollama pull qwen2.5vl:3b      # only for the "Localhost (Ollama)" vision provider
   ```
   For lighter/offline OCR, set `SMOLVLM_QUANTIZE=int8` (~1 GB RAM) and optionally `SMOLVLM_MODEL=HuggingFaceTB/SmolVLM-256M-Instruct`.

5. **Run the application:**
   ```bash
   python lunchbox.py
   # or
   streamlit run lunchbox/app.py
   ```
   Then open **http://localhost:8501**.

   Windows launchers (double-click):
   | Launcher | What it starts |
   |---|---|
   | `run_lunchbox.bat` | Streamlit web app with console window |
   | `run_lunchbox_smolvlm.bat` | Streamlit web app forced to offline SmolVLM OCR |
   | `run_lunchbox_desktop_web.bat` | Desktop-style Edge/Chrome app window (`python lunchbox_desktop.py`) |
   | `run_lunchbox_desktop.bat` | Legacy Tkinter desktop GUI (`lunchbox/desktop_app.py`) |

## 📖 Usage

1. Launch the application (web or desktop window).
2. In **📥 1. Parse & Normalize**, upload one or more files, optionally add an **Extraction Hint**, and click **🚀 Parse, Normalize & Store**. Watch live progress and inspect the normalized JSON.
3. In **🗄️ 2. Normalized Database**, filter records by keyword or category, run a **semantic vector search**, or select a Record ID to inspect its normalized JSON and raw text. Use **⬇️ Export Entire DB (CSV)** in the sidebar to export the vault.
4. In **💬 3. Ask Lunchbox AI**, ask questions, compare files, or request summaries. Relevant records are retrieved by vector similarity and cited by filename and Record ID in the answer.
5. Use the sidebar to switch **AI Provider**, edit **Model Routing & Schema** (vision, normalizer, Q&A models, target JSON keys, RAG top K), and check vault statistics.

### Project layout

```
parser-normalizer-pipeline/
├── lunchbox/
│   ├── app.py                    # Streamlit web application
│   └── desktop_app.py            # Tkinter desktop GUI
├── lunchbox.py                   # Streamlit launcher (prefers SmolVLM venv)
├── lunchbox_desktop.py           # Desktop-style browser window launcher
├── lunchbox_vault.db             # SQLite knowledge vault
├── .env.example                  # configuration template
├── run_lunchbox*.bat             # Windows launchers
├── src/pipeline/ai/
│   ├── smolvlm_ocr.py            # local offline OCR engine
│   └── local_fallbacks.py        # rule-based normalizer + hash embeddings
└── README.md                     # full pipeline documentation
```

### Tests & checks

```bash
python scripts/smoke_test.py              # end-to-end core pipeline check
python scripts/test_desktop_headless.py   # headless GUI flow check
python -m pytest -q                       # unit tests
```

## 🤝 Contributing

Contributions are welcome! Feel free to fork this repository, create a feature branch, and submit a pull request.

## 📄 License

This project is licensed under the MIT License. *(Add a `LICENSE` file at the repository root when publishing.)*
