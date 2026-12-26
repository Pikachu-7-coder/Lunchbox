"""Lunchbox AI - Streamlit app for parsing, normalizing and querying files.

Run:
    python lunchbox.py
or:
    streamlit run lunchbox/app.py
"""

import os
import sys
import json
import math
import base64
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd
import pymupdf as fitz  # modern name; avoids the deprecated `fitz` warning
import docx
import streamlit as st
from openai import OpenAI, RateLimitError

# ==========================================
# 1. PAGE CONFIG & CUSTOM UI/UX STYLING
# ==========================================
ROOT = Path(__file__).resolve().parents[1]

# Local OCR stack lives in src/; heavy torch/transformers imports stay lazy.
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from pipeline.ai.smolvlm_ocr import get_engine  # noqa: E402
from pipeline.ai.local_fallbacks import hash_embed, local_normalize  # noqa: E402


def _load_env() -> None:
    """Load .env from the project root (real environment variables win)."""
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key:
            os.environ.setdefault(key, value.strip().strip('"').strip("'"))


_load_env()

st.set_page_config(
    page_title="Lunchbox AI | Parser & Normalizer",
    page_icon="🍱",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    div[data-testid="metric-container"] {
        background-color: #161B22;
        border: 1px solid #30363D;
        padding: 16px;
        border-radius: 10px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.2);
    }
    .badge {
        display: inline-block;
        padding: 3px 10px;
        font-size: 12px;
        font-weight: 600;
        border-radius: 12px;
        background-color: #1F6FEB33;
        color: #58A6FF;
        border: 1px solid #1F6FEB66;
    }
    button[data-baseweb="tab"] {
        font-size: 15px;
        font-weight: 600;
        padding-top: 10px;
        padding-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. DATABASE INITIALIZATION & HELPERS
# ==========================================
DB_PATH = os.getenv("LUNCHBOX_DB_PATH", str(ROOT / "lunchbox_vault.db"))
EMBED_MODEL = os.getenv("PIPELINE_LOCAL_EMBED_MODEL", "nomic-embed-text")
EMBED_BASE_URL = os.getenv("PIPELINE_LOCAL_BASE_URL", "http://localhost:11434/v1")
LOCAL_TEXT_MODEL = os.getenv("PIPELINE_LOCAL_TEXT_MODEL", "qwen2.5:3b")  # Qwen2.5-3B-Instruct
RAG_TOP_K = int(os.getenv("PIPELINE_RAG_TOP_K", "5"))


@st.cache_resource
def get_db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS parsed_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            filename TEXT,
            file_type TEXT,
            category TEXT,
            summary TEXT,
            normalized_json TEXT,
            raw_content TEXT,
            embedding TEXT
        )
    """)
    # Migrate databases created before vector embeddings were added.
    columns = {row[1] for row in conn.execute("PRAGMA table_info(parsed_records)")}
    if "embedding" not in columns:
        conn.execute("ALTER TABLE parsed_records ADD COLUMN embedding TEXT")
    conn.commit()
    return conn


conn = get_db()


@st.cache_resource
def get_smolvlm():
    """Load the SmolVLM model once per Streamlit session (low laptop load)."""
    return get_engine()


def fetch_all_records():
    return pd.read_sql_query(
        "SELECT id, created_at, filename, file_type, category, summary, normalized_json "
        "FROM parsed_records ORDER BY id DESC",
        conn,
    )


def delete_record(record_id: int):
    conn.execute("DELETE FROM parsed_records WHERE id = ?", (record_id,))
    conn.commit()


# ==========================================
# 2b. LOCAL VECTOR EMBEDDINGS (RAG)
# ==========================================
@st.cache_resource
def get_embed_client():
    return OpenAI(base_url=EMBED_BASE_URL, api_key="ollama", max_retries=0)


def embed_text(text: str) -> list[float]:
    """Embed text locally for SmolVLM, or with Ollama's nomic-embed-text."""
    if not text.strip():
        return []
    if globals().get("is_smolvlm", False):
        return hash_embed(text, int(os.getenv("SMOLVLM_EMBED_DIM", "256")))
    try:
        response = get_embed_client().embeddings.create(
            model=EMBED_MODEL, input=text[:8000]
        )
        return [float(value) for value in response.data[0].embedding]
    except Exception:
        return []


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def fetch_vector_records():
    return conn.execute(
        "SELECT id, filename, category, summary, normalized_json, raw_content, embedding "
        "FROM parsed_records ORDER BY id DESC"
    ).fetchall()


def ensure_embeddings() -> int:
    """Backfill embeddings for records added before vector search existed."""
    rows = conn.execute(
        "SELECT id, summary, normalized_json FROM parsed_records "
        "WHERE embedding IS NULL OR embedding = ''"
    ).fetchall()
    for record_id, summary, normalized_json in rows:
        vector = embed_text(f"{summary or ''}\n{normalized_json or ''}")
        if vector:
            conn.execute(
                "UPDATE parsed_records SET embedding = ? WHERE id = ?",
                (json.dumps(vector), record_id),
            )
    if rows:
        conn.commit()
    return len(rows)


def search_vectors(query: str, top_k: int = RAG_TOP_K):
    """Return ``(score, row)`` pairs ranked by local vector similarity."""
    query_vector = embed_text(query)
    if not query_vector:
        return []
    scored = []
    for row in fetch_vector_records():
        try:
            vector = json.loads(row[6] or "[]")
        except (json.JSONDecodeError, TypeError):
            vector = []
        scored.append((cosine_similarity(query_vector, vector), row))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:top_k]


# ==========================================
# 3. UNIVERSAL FILE EXTRACTOR
# ==========================================
def extract_payload(uploaded_file):
    """Extract raw text or base64 image from any supported file format."""
    fname = uploaded_file.name.lower()
    raw_bytes = uploaded_file.getvalue()

    if fname.endswith((".png", ".jpg", ".jpeg", ".webp")):
        b64 = base64.b64encode(raw_bytes).decode("utf-8")
        mime = uploaded_file.type or "image/png"
        return "image", f"data:{mime};base64,{b64}", "[Image Input]"

    if fname.endswith(".pdf"):
        doc = fitz.open(stream=raw_bytes, filetype="pdf")
        pages_text = [page.get_text() for page in doc]
        full_text = "\n".join(pages_text).strip()
        # Fallback to vision rendering if PDF is scanned / image-only
        if len(full_text) < 40 and len(doc) > 0:
            pix = doc[0].get_pixmap(dpi=150)
            b64 = base64.b64encode(pix.tobytes("png")).decode("utf-8")
            return "scanned_pdf", f"data:image/png;base64,{b64}", "[Scanned PDF Page 1]"
        return "pdf", full_text, full_text

    if fname.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
        md = df.to_markdown(index=False)
        return "csv", md, md

    if fname.endswith((".xlsx", ".xls")):
        df = pd.read_excel(uploaded_file)
        md = df.to_markdown(index=False)
        return "excel", md, md

    if fname.endswith(".docx"):
        document = docx.Document(uploaded_file)
        text = "\n".join(p.text for p in document.paragraphs if p.text.strip())
        return "docx", text, text

    if fname.endswith((".json", ".jsonl")):
        text = raw_bytes.decode("utf-8", errors="ignore")
        try:
            payload = json.dumps(json.loads(text), indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            payload = text
        return "json", payload, payload

    # Default fallback for .txt, .md, .log, .py, etc.
    text = raw_bytes.decode("utf-8", errors="ignore")
    return "text", text, text


# ==========================================
# 4. SIDEBAR: API CONFIG & SYSTEM CONTROLS
# ==========================================
with st.sidebar:
    st.markdown("## 🍱 Lunchbox AI")
    st.caption("Universal File Parser, Schema Normalizer & Knowledge Vault")
    st.divider()

    provider_default = os.getenv("PIPELINE_AI_PROVIDER", "smolvlm").lower()
    provider_index = (
        0 if provider_default in {"smolvlm", "local-smolvlm", "offline"}
        else 1 if provider_default in {"local", "localhost", "ollama"}
        else 2
    )
    provider = st.selectbox(
        "AI Provider",
        ["SmolVLM (local, offline)", "Localhost (Ollama)", "OpenRouter"],
        index=provider_index,
    )
    is_smolvlm = provider.startswith("SmolVLM")
    is_local = provider.startswith("Localhost")

    if is_smolvlm:
        base_url = os.getenv("PIPELINE_LOCAL_BASE_URL", "http://localhost:11434/v1")
        st.caption(
            f"OCR: {os.getenv('SMOLVLM_MODEL', 'SmolVLM-500M-Instruct')} · "
            f"{os.getenv('SMOLVLM_QUANTIZE', 'fp32').upper()} · "
            f"{os.getenv('SMOLVLM_THREADS', '4')} CPU threads"
        )
        st.caption(
            f"Text (normalize + Q&A): {LOCAL_TEXT_MODEL} via {base_url}. "
            "No API key or internet needed; embeddings stay local/hash."
        )
    elif is_local:
        base_url = os.getenv("PIPELINE_LOCAL_BASE_URL", "http://localhost:11434/v1")
        st.caption(f"Local AI: {base_url}")
        st.caption(f"Text (normalize + Q&A): {LOCAL_TEXT_MODEL}")
        api_key = "ollama"
    else:
        api_key = st.text_input(
            "OpenRouter API Key",
            type="password",
            value=os.getenv("OPENROUTER_API_KEY", ""),
            placeholder="sk-or-v1-...",
        )
        if api_key:
            st.caption(f"Key in use: {api_key[:11]}...{api_key[-4:]}")
        st.caption(
            "Groq fallback: active"
            if os.getenv("GROQ_API_KEY")
            else "Groq fallback: add GROQ_API_KEY to .env"
        )

    with st.expander("⚙️ Model Routing & Schema", expanded=False):
        if is_smolvlm:
            vision_default = os.getenv("SMOLVLM_MODEL", "HuggingFaceTB/SmolVLM-500M-Instruct")
            text_default = LOCAL_TEXT_MODEL
        elif is_local:
            vision_default = os.getenv("PIPELINE_LOCAL_VISION_MODEL", "qwen2.5vl:3b")
            text_default = LOCAL_TEXT_MODEL
        else:
            vision_default = os.getenv("PIPELINE_VISION_MODEL", "qwen/qwen3-vl-8b-instruct")
            text_default = os.getenv("PIPELINE_NORMALIZE_MODEL", "qwen/qwen3.5-9b")
        vision_model = st.text_input("Vision / OCR Model", value=vision_default)
        norm_model = st.text_input("Normalizer Model", value=text_default)
        qa_model = st.text_input("Q&A Reasoning Model", value=text_default)

        target_schema = st.text_area(
            "Target JSON Normalization Keys",
            value="title, category, date, entities, key_metrics, action_items, summary",
            help="Comma-separated fields the AI normalizer will enforce across every uploaded file.",
        )
        rag_top_k = st.number_input(
            "RAG top K (vector results sent to Q&A)",
            min_value=1, max_value=20, value=RAG_TOP_K,
        )

    st.divider()
    records_df = fetch_all_records()
    st.metric("Stored Documents", len(records_df))
    st.metric("Embedding Model", EMBED_MODEL)

    if not records_df.empty:
        csv_export = records_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Export Entire DB (CSV)",
            data=csv_export,
            file_name="lunchbox_export.csv",
            mime="text/csv",
            width="stretch",
        )

if not is_smolvlm and not is_local and not api_key:
    st.info(
        "👈 Paste your **OpenRouter API Key** in the left sidebar "
        "(or set `$env:OPENROUTER_API_KEY`) to activate Lunchbox."
    )
    st.stop()

ollama_client = None
if is_smolvlm:
    # OCR runs in-process; text normalization / Q&A go to local Ollama/Qwen.
    openrouter_client = None
    groq_client = None
    ollama_client = OpenAI(base_url=base_url, api_key="ollama", max_retries=1)
elif is_local:
    # Ollama exposes an OpenAI-compatible API; no key or internet needed.
    openrouter_client = OpenAI(base_url=base_url, api_key="ollama", max_retries=1)
    ollama_client = openrouter_client
    groq_client = None  # localhost has no external fallback
else:
    openrouter_client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        max_retries=1,
    )
    # Optional free fallback via Groq (1,000 reqs/day)
    groq_key = os.getenv("GROQ_API_KEY", "")
    groq_client = (
        OpenAI(base_url="https://api.groq.com/openai/v1", api_key=groq_key, max_retries=1)
        if groq_key
        else None
    )
client = openrouter_client  # kept for compatibility with existing call sites


def call_llm_with_fallback(
    messages,
    primary_model: str,
    fallback_model: str | None = "openai/gpt-oss-120b",
    **kwargs,
):
    """Call the active text provider; on rate limit, retry through Groq if set.

    In SmolVLM mode the active text provider is local Qwen (Ollama).
    Pass ``fallback_model=None`` for requests Groq cannot serve (e.g. vision).
    """
    active_client = ollama_client if is_smolvlm else openrouter_client
    try:
        return active_client.chat.completions.create(
            model=primary_model, messages=messages, **kwargs
        )
    except RateLimitError:
        if groq_client and fallback_model:
            return groq_client.chat.completions.create(
                model=fallback_model, messages=messages, **kwargs
            )
        raise  # re-raise if no Groq fallback key or model is set


def normalize_with_qwen(text: str, filename: str, instruction: str, schema: str) -> dict:
    """Normalize text with local Qwen2.5-3B-Instruct; fall back to rules.

    Used by both the UI and the headless tests so they exercise the same path.
    """
    system_prompt = (
        "You are an expert data parser and schema normalizer. "
        f"Extract structured information from the input and return ONLY valid JSON "
        f"containing these keys: {schema}. "
        "Normalize dates to YYYY-MM-DD, numbers to numeric types, and clean messy text. "
        f"{'Extra user instruction: ' + instruction if instruction else ''}"
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": str(text)[:28000]},
    ]
    try:
        resp = call_llm_with_fallback(
            messages=messages,
            primary_model=globals().get("norm_model", LOCAL_TEXT_MODEL),
            fallback_model=None,
            temperature=0,
            max_tokens=1200,
        )
        reply = resp.choices[0].message.content.strip()
        if reply.startswith("```"):
            reply = reply.strip("`").removeprefix("json").strip()
        obj = json.loads(reply)
        if not isinstance(obj, dict):
            raise ValueError("normalizer did not return a JSON object")
        return obj
    except Exception:
        return local_normalize(text, filename, instruction, schema)


def friendly_api_error(exc: Exception) -> str:
    """Turn rate-limit/quota errors into guidance instead of a red error box."""
    message = str(exc)
    lowered = message.lower()
    if "connection" in lowered or "refused" in lowered or "11434" in message:
        return "Local Ollama server is not reachable. Start Ollama and try again."
    if "429" in message or "rate limit" in lowered or "free-models-per-day" in lowered:
        return (
            "OpenRouter free-tier quota is temporarily exhausted. Wait for it to reset "
            "or add credits at openrouter.ai/settings/credits, then try again."
        )
    return f"API request failed: {message[:300]}"

# ==========================================
# 5. TOP HEADER & KPI OVERVIEW
# ==========================================
col_title, col_badge = st.columns([4, 1])
with col_title:
    st.title("🍱 Lunchbox AI Workspace")
with col_badge:
    badge = "● Localhost AI Active" if is_local else "● OpenRouter Free Tier Active"
    st.markdown(f"<br><span class='badge'>{badge}</span>", unsafe_allow_html=True)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Vault Items", len(records_df))
m2.metric("Unique Categories", records_df["category"].nunique() if not records_df.empty else 0)
m3.metric("Normalizer Engine", norm_model)
m4.metric("Q&A Engine", qa_model)

st.write("")

# ==========================================
# 6. MAIN WORKSPACE TABS
# ==========================================
tab_ingest, tab_vault, tab_chat = st.tabs([
    "📥 1. Parse & Normalize",
    "🗄️ 2. Normalized Database",
    "💬 3. Ask Lunchbox AI",
])

# ------------------------------------------
# TAB 1: UPLOAD, PARSE & NORMALIZE
# ------------------------------------------
with tab_ingest:
    left_col, right_col = st.columns([1, 1.3], gap="large")

    with left_col:
        st.subheader("Upload Any File")
        st.caption("Supports PDFs, Scanned Docs, Images, Excel, CSV, Word, JSON, and Plain Text.")

        uploaded_files = st.file_uploader(
            "Drag and drop one or multiple files",
            type=["pdf", "png", "jpg", "jpeg", "webp", "csv", "xlsx", "xls", "docx", "txt", "json", "md"],
            accept_multiple_files=True,
        )

        custom_instruction = st.text_input(
            "Optional Extraction Hint",
            placeholder="e.g., Extract invoice line items, vendor GST, and total amount...",
        )

        process_btn = st.button(
            "🚀 Parse, Normalize & Store",
            type="primary",
            width="stretch",
            disabled=not uploaded_files,
        )

    with right_col:
        st.subheader("Live Normalization Output")
        if process_btn and uploaded_files:
            for up_file in uploaded_files:
                with st.status(f"Processing **{up_file.name}**...", expanded=True) as status:
                    st.write("1️⃣ Extracting raw layout and content...")
                    ftype, payload, raw_text = extract_payload(up_file)

                    system_prompt = (
                        "You are an expert data parser and schema normalizer. "
                        f"Extract structured information from the input and return ONLY valid JSON "
                        f"containing these keys: {target_schema}. "
                        "Normalize dates to YYYY-MM-DD, numbers to numeric types, and clean messy text. "
                        f"{'Extra user instruction: ' + custom_instruction if custom_instruction else ''}"
                    )

                    st.write(
                        f"2️⃣ Running {'local SmolVLM OCR + Qwen normalization' if is_smolvlm else 'AI normalization'} "
                        f"({vision_model if ftype in ['image', 'scanned_pdf'] else norm_model})..."
                    )
                    try:
                        if is_smolvlm and ftype in ("image", "scanned_pdf"):
                            # OCR runs locally; Qwen turns the OCR text into JSON.
                            ocr_text = get_smolvlm().ocr_data_url(payload)
                            raw_text = ocr_text
                            normalized_obj = normalize_with_qwen(
                                ocr_text, up_file.name, custom_instruction, target_schema
                            )
                            raw_reply = json.dumps(normalized_obj, ensure_ascii=False)
                        elif is_smolvlm:
                            normalized_obj = normalize_with_qwen(
                                str(payload)[:28000], up_file.name, custom_instruction, target_schema
                            )
                            raw_reply = json.dumps(normalized_obj, ensure_ascii=False)
                        else:
                            if ftype in ("image", "scanned_pdf"):
                                resp = call_llm_with_fallback(
                                    messages=[{
                                        "role": "user",
                                        "content": [
                                            {"type": "text", "text": system_prompt},
                                            {"type": "image_url", "image_url": {"url": payload}},
                                        ],
                                    }],
                                    primary_model=vision_model,
                                    fallback_model=None,  # no vision model on this Groq key
                                    max_tokens=int(os.getenv("PIPELINE_VISION_MAX_TOKENS", "1024")),
                                )
                            else:
                                resp = call_llm_with_fallback(
                                    messages=[
                                        {"role": "system", "content": system_prompt},
                                        {"role": "user", "content": payload[:28000]},
                                    ],
                                    primary_model=norm_model,
                                    fallback_model="openai/gpt-oss-120b",
                                )

                            raw_reply = resp.choices[0].message.content.strip()
                            if raw_reply.startswith("```"):
                                raw_reply = raw_reply.strip("`").removeprefix("json").strip()

                        try:
                            normalized_obj = json.loads(raw_reply)
                        except json.JSONDecodeError:
                            normalized_obj = {
                                "title": up_file.name,
                                "category": "Unstructured",
                                "summary": raw_reply[:300],
                                "raw_output": raw_reply,
                            }

                        category = str(normalized_obj.get("category", "General"))
                        summary = str(normalized_obj.get("summary", "Parsed document"))

                        st.write("3️⃣ Embedding record and saving to SQLite vector vault...")
                        vector = embed_text(
                            f"{summary}\n{json.dumps(normalized_obj, ensure_ascii=False)}"
                        )
                        conn.execute(
                            """INSERT INTO parsed_records
                               (created_at, filename, file_type, category, summary, normalized_json, raw_content, embedding)
                               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                            (
                                datetime.now().strftime("%Y-%m-%d %H:%M"),
                                up_file.name,
                                ftype,
                                category,
                                summary,
                                json.dumps(normalized_obj, indent=2),
                                raw_text,
                                json.dumps(vector) if vector else "",
                            ),
                        )
                        conn.commit()
                        status.update(
                            label=f"✅ Stored **{up_file.name}** ({category})",
                            state="complete",
                            expanded=True,
                        )
                        st.json(normalized_obj)

                    except Exception as e:
                        if "429" in str(e) or "rate" in str(e).lower():
                            status.update(
                                label=f"⚠️ Skipped {up_file.name} (Rate Limit)",
                                state="error",
                            )
                            st.warning(f"Skipped {up_file.name}: Daily free rate limit reached.")
                        else:
                            status.update(label=f"❌ Failed on {up_file.name}", state="error")
                            st.warning(friendly_api_error(e))
        else:
            st.info(
                "Upload files on the left and click **Parse, Normalize & Store** "
                "to inspect the structured JSON output here."
            )

# ------------------------------------------
# TAB 2: DATABASE EXPLORER & INSPECTOR
# ------------------------------------------
with tab_vault:
    st.subheader("Normalized Knowledge Vault")
    df_vault = fetch_all_records()

    if df_vault.empty:
        st.info("Your database is empty. Parse a file in Tab 1 to populate records.")
    else:
        f_col1, f_col2 = st.columns([2, 1])
        with f_col1:
            search_term = st.text_input("🔍 Filter by filename, summary, or keyword", "")
        with f_col2:
            categories = ["All"] + sorted(df_vault["category"].unique().tolist())
            selected_cat = st.selectbox("Filter by Category", categories)

        filtered_df = df_vault.copy()
        if selected_cat != "All":
            filtered_df = filtered_df[filtered_df["category"] == selected_cat]
        if search_term:
            mask = (
                filtered_df["filename"].str.contains(search_term, case=False, na=False)
                | filtered_df["summary"].str.contains(search_term, case=False, na=False)
                | filtered_df["normalized_json"].str.contains(search_term, case=False, na=False)
            )
            filtered_df = filtered_df[mask]

        st.dataframe(
            filtered_df[["id", "created_at", "filename", "file_type", "category", "summary"]],
            width="stretch",
            hide_index=True,
        )

        st.divider()
        st.subheader("Semantic vector search (local embeddings)")
        vector_query = st.text_input(
            "Find records by meaning, not keywords", key="lunchbox_vector_query"
        )
        if st.button("🔍 Search vectors", width="stretch"):
            if not vector_query.strip():
                st.info("Type a query to search the vector vault.")
            else:
                with st.spinner(f"Embedding query with {EMBED_MODEL}..."):
                    ensure_embeddings()
                    vector_results = search_vectors(vector_query, rag_top_k)
                if not vector_results:
                    st.warning("No vectors available yet. Ingest a file first.")
                else:
                    for score, row in vector_results:
                        with st.expander(f"#{row[0]} {row[1]} — similarity {score:.3f}"):
                            st.caption(f"Category: {row[2]}")
                            st.write(row[3])

        st.divider()
        st.subheader("Inspect or Delete Record")
        rec_ids = filtered_df["id"].tolist()
        if rec_ids:
            insp_col1, insp_col2 = st.columns([3, 1])
            with insp_col1:
                chosen_id = st.selectbox(
                    "Select Record ID to inspect full normalized JSON",
                    rec_ids,
                    format_func=lambda x: f"ID #{x} — {filtered_df.loc[filtered_df['id'] == x, 'filename'].values[0]}",
                )
            with insp_col2:
                st.write("")
                st.write("")
                if st.button("🗑️ Delete Record", width="stretch"):
                    delete_record(chosen_id)
                    st.rerun()

            row_data = conn.execute(
                "SELECT normalized_json, raw_content FROM parsed_records WHERE id = ?", (chosen_id,)
            ).fetchone()
            if row_data:
                j_col, r_col = st.columns(2)
                with j_col:
                    st.markdown("**Normalized JSON**")
                    st.json(json.loads(row_data[0]))
                with r_col:
                    st.markdown("**Extracted Raw Text**")
                    st.text_area(
                        "Raw Content",
                        value=row_data[1],
                        height=320,
                        disabled=True,
                        label_visibility="collapsed",
                    )

# ------------------------------------------
# TAB 3: AI Q&A OVER STORED DATA
# ------------------------------------------
with tab_chat:
    chat_top1, chat_top2 = st.columns([3, 1])
    with chat_top1:
        st.subheader("Ask Anything Across Your Stored Files")
    with chat_top2:
        if st.button("🧹 Clear Chat", width="stretch"):
            st.session_state.lunchbox_messages = []
            st.rerun()

    if "lunchbox_messages" not in st.session_state:
        st.session_state.lunchbox_messages = []

    for msg in st.session_state.lunchbox_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_prompt := st.chat_input("Ask questions, compare files, summarize data, or generate reports..."):
        st.session_state.lunchbox_messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        # RAG: embed the question locally and send only the most relevant records.
        with st.spinner(f"Retrieving top {rag_top_k} records with {EMBED_MODEL}..."):
            ensure_embeddings()
            ranked = search_vectors(user_prompt, rag_top_k)

        if not ranked:
            context_block = "No documents have been uploaded yet."
        else:
            context_block = "\n\n---\n\n".join(
                f"[Record #{row[0]} | File: {row[1]} | Category: {row[2]} "
                f"| Similarity: {score:.3f}]\n"
                f"Summary: {row[3]}\n"
                f"Normalized JSON: {row[4]}\n"
                f"Raw Excerpt: {row[5][:3500]}"
                for score, row in ranked
            )

        with st.chat_message("assistant"):
            try:
                stream = call_llm_with_fallback(
                    primary_model=qa_model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are Lunchbox AI, an analytical assistant connected to the user's "
                                "normalized document database. Answer accurately, cite filenames and "
                                "Record IDs, perform calculations or comparisons if requested, and "
                                "clearly state if a fact is not present in the stored records.\n\n"
                                f"DATABASE RECORDS:\n{context_block}"
                            ),
                        },
                        *[{"role": m["role"], "content": m["content"]} for m in st.session_state.lunchbox_messages],
                    ],
                    stream=True,
                )
                full_response = st.write_stream(stream)
                st.session_state.lunchbox_messages.append({"role": "assistant", "content": full_response})
            except Exception as e:
                st.warning(friendly_api_error(e))
