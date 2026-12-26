"""Lunchbox - desktop application for the Parser & Normalizer Pipeline.

Standard-library Tkinter GUI (no extra dependencies). Run:

    python lunchbox.py

Or double-click run_lunchbox.bat on Windows. The implementation lives here in
lunchbox/app.py; the pipeline modules are reused from ../src/pipeline.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import sys
import threading
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import tkinter as tk  # noqa: E402
from tkinter import filedialog, messagebox, scrolledtext, ttk  # noqa: E402

from pipeline.config import DEFAULT_ENV_FILE, PROJECT_ROOT, get_settings  # noqa: E402
from pipeline.pipeline import ask, ingest, search  # noqa: E402
from pipeline.stages import store as store_module  # noqa: E402
from pipeline.utils import truncate  # noqa: E402


class PipelineDesktopApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Lunchbox - Parser & Normalizer Pipeline")
        self.geometry("1180x800")
        self.minsize(1000, 660)
        self.option_add("*Font", ("Segoe UI", 10))

        self.queue: queue.Queue[tuple[Callable[[Any], None], Any]] = queue.Queue()
        self.input_paths: list[str] = []
        self.search_results: list[dict[str, Any]] = []
        self.ask_sources: list[dict[str, Any]] = []
        self.busy = False

        self._build_ui()
        self._set_status("Ready")
        self.after(100, self._poll_queue)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---------------------------------------------------------------- UI ---
    def _build_ui(self) -> None:
        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)

        header = ttk.Frame(root)
        header.pack(fill="x", pady=(0, 10))
        ttk.Label(
            header,
            text="Lunchbox - Parser & Normalizer Pipeline",
            font=("Segoe UI", 16, "bold"),
        ).pack(side="left")
        ttk.Label(
            header,
            text="Parse  >  Clean  >  Normalize  >  Chunk  >  Embed  >  Store  >  Ask",
            foreground="#555555",
        ).pack(side="left", padx=16)

        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill="both", expand=True)

        self.tab_ingest = ttk.Frame(self.notebook, padding=8)
        self.tab_search = ttk.Frame(self.notebook, padding=8)
        self.tab_ask = ttk.Frame(self.notebook, padding=8)
        self.tab_stats = ttk.Frame(self.notebook, padding=8)
        self.tab_models = ttk.Frame(self.notebook, padding=8)
        self.tab_settings = ttk.Frame(self.notebook, padding=8)
        for tab, name in (
            (self.tab_ingest, "1. Ingest"),
            (self.tab_search, "2. Search"),
            (self.tab_ask, "3. Ask (RAG)"),
            (self.tab_stats, "4. Database"),
            (self.tab_models, "5. Models"),
            (self.tab_settings, "6. Settings"),
        ):
            self.notebook.add(tab, text=name)

        self._build_ingest_tab()
        self._build_search_tab()
        self._build_ask_tab()
        self._build_stats_tab()
        self._build_models_tab()
        self._build_settings_tab()

        self.status_var = tk.StringVar(value="")
        status = ttk.Frame(root)
        status.pack(fill="x", pady=(8, 0))
        ttk.Label(status, textvariable=self.status_var, foreground="#555555").pack(side="left")
        ttk.Button(status, text="Quit", command=self._on_close).pack(side="right")

    def _build_ingest_tab(self) -> None:
        ttk.Label(
            self.tab_ingest,
            text="Step 1: add files or a folder   ->   Step 2: click Ingest   ->   then Search or Ask",
            foreground="#555555",
        ).pack(fill="x", pady=(0, 6))
        top = ttk.Frame(self.tab_ingest)
        top.pack(fill="x")
        ttk.Button(top, text="Add files...", command=self._add_files).pack(side="left")
        ttk.Button(top, text="Add folder...", command=self._add_folder).pack(side="left", padx=6)
        ttk.Button(top, text="Remove selected", command=self._remove_selected).pack(side="left")
        ttk.Button(top, text="Clear", command=self._clear_files).pack(side="left", padx=6)
        ttk.Button(top, text="Ingest", command=self._do_ingest).pack(side="right")

        list_frame = ttk.LabelFrame(self.tab_ingest, text="Input files", padding=6)
        list_frame.pack(fill="both", expand=True, pady=8)
        self.file_list = tk.Listbox(list_frame, selectmode="extended")
        self.file_list.pack(side="left", fill="both", expand=True)
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=self.file_list.yview)
        scrollbar.pack(side="right", fill="y")
        self.file_list.config(yscrollcommand=scrollbar.set)

        log_frame = ttk.LabelFrame(self.tab_ingest, text="Progress / summary", padding=6)
        log_frame.pack(fill="both", expand=True)
        self.ingest_log = scrolledtext.ScrolledText(log_frame, height=12, wrap="word")
        self.ingest_log.pack(fill="both", expand=True)

    def _build_search_tab(self) -> None:
        ttk.Label(
            self.tab_search,
            text="Type any word or phrase. Results are ranked by embeddings, then reranked by Nemotron.",
            foreground="#555555",
        ).pack(fill="x", pady=(0, 6))
        top = ttk.Frame(self.tab_search)
        top.pack(fill="x")
        ttk.Label(top, text="Search text:").pack(side="left")
        self.search_entry = ttk.Entry(top)
        self.search_entry.pack(side="left", fill="x", expand=True, padx=6)
        self.search_entry.bind("<Return>", lambda _: self._do_search())
        ttk.Label(top, text="Top K:").pack(side="left")
        self.search_k = ttk.Spinbox(top, from_=1, to=20, width=5)
        self.search_k.set("4")
        self.search_k.pack(side="left", padx=6)
        ttk.Button(top, text="Search", command=self._do_search).pack(side="left")

        columns = ("rank", "source", "title", "similarity", "rerank", "text")
        results_frame = ttk.LabelFrame(self.tab_search, text="Results", padding=6)
        results_frame.pack(fill="both", expand=True, pady=8)
        self.search_tree = ttk.Treeview(results_frame, columns=columns, show="headings", height=10)
        for column, heading, width in (
            ("rank", "#", 45), ("source", "Source", 240), ("title", "Title", 160),
            ("similarity", "Vector", 80), ("rerank", "Rerank", 80), ("text", "Text", 480),
        ):
            self.search_tree.heading(column, text=heading)
            self.search_tree.column(column, width=width, anchor="w")
        self.search_tree.pack(fill="both", expand=True, side="left")
        scroll = ttk.Scrollbar(results_frame, orient="vertical", command=self.search_tree.yview)
        scroll.pack(side="right", fill="y")
        self.search_tree.config(yscrollcommand=scroll.set)
        self.search_tree.bind("<<TreeviewSelect>>", self._on_search_select)

        detail_frame = ttk.LabelFrame(self.tab_search, text="Full chunk", padding=6)
        detail_frame.pack(fill="both", expand=True)
        self.search_detail = scrolledtext.ScrolledText(detail_frame, height=8, wrap="word")
        self.search_detail.pack(fill="both", expand=True)

    def _build_ask_tab(self) -> None:
        ttk.Label(
            self.tab_ask,
            text="Ask anything about the ingested files. The answer cites the sources it used.",
            foreground="#555555",
        ).pack(fill="x", pady=(0, 6))
        top = ttk.Frame(self.tab_ask)
        top.pack(fill="x")
        ttk.Label(top, text="Question:").pack(side="left")
        self.question_entry = ttk.Entry(top)
        self.question_entry.pack(side="left", fill="x", expand=True, padx=6)
        self.question_entry.bind("<Return>", lambda _: self._do_ask())
        ttk.Label(top, text="Top K:").pack(side="left")
        self.ask_k = ttk.Spinbox(top, from_=1, to=20, width=5)
        self.ask_k.set("4")
        self.ask_k.pack(side="left", padx=6)
        ttk.Button(top, text="Ask", command=self._do_ask).pack(side="left")

        answer_frame = ttk.LabelFrame(self.tab_ask, text="Answer", padding=6)
        answer_frame.pack(fill="both", expand=True, pady=8)
        self.answer_text = scrolledtext.ScrolledText(answer_frame, height=14, wrap="word")
        self.answer_text.pack(fill="both", expand=True)

        sources_frame = ttk.LabelFrame(self.tab_ask, text="Cited sources", padding=6)
        sources_frame.pack(fill="both", expand=True)
        self.sources_tree = ttk.Treeview(
            sources_frame, columns=("index", "source", "similarity", "rerank", "excerpt"),
            show="headings", height=6,
        )
        for column, heading, width in (
            ("index", "#", 45), ("source", "Source", 280),
            ("similarity", "Vector", 80), ("rerank", "Rerank", 80),
            ("excerpt", "Excerpt", 520),
        ):
            self.sources_tree.heading(column, text=heading)
            self.sources_tree.column(column, width=width, anchor="w")
        self.sources_tree.pack(fill="both", expand=True, side="left")
        scroll = ttk.Scrollbar(sources_frame, orient="vertical", command=self.sources_tree.yview)
        scroll.pack(side="right", fill="y")
        self.sources_tree.config(yscrollcommand=scroll.set)

    def _build_stats_tab(self) -> None:
        top = ttk.Frame(self.tab_stats)
        top.pack(fill="x")
        ttk.Button(top, text="Refresh", command=self._do_stats).pack(side="left")
        ttk.Button(top, text="Open database folder", command=self._open_db_folder).pack(side="left", padx=6)

        frame = ttk.LabelFrame(self.tab_stats, text="Database contents", padding=6)
        frame.pack(fill="both", expand=True, pady=8)
        self.stats_tree = ttk.Treeview(frame, columns=("key", "value"), show="headings")
        self.stats_tree.heading("key", text="Key")
        self.stats_tree.heading("value", text="Value")
        self.stats_tree.column("key", width=240, anchor="w")
        self.stats_tree.column("value", width=700, anchor="w")
        self.stats_tree.pack(fill="both", expand=True)

    def _build_models_tab(self) -> None:
        ttk.Label(
            self.tab_models,
            text="Each task uses its own model. Change them in .env, then click Reload.",
            foreground="#555555",
        ).pack(fill="x", pady=(0, 6))

        top = ttk.Frame(self.tab_models)
        top.pack(fill="x")
        ttk.Button(top, text="Reload models", command=self._reload_settings).pack(side="left")
        ttk.Button(top, text="Open .env", command=self._open_env).pack(side="left", padx=6)
        ttk.Button(top, text="Doctor", command=self._do_doctor).pack(side="left")

        frame = ttk.LabelFrame(self.tab_models, text="Task -> model", padding=8)
        frame.pack(fill="both", expand=True, pady=8)
        self.models_tree = ttk.Treeview(frame, columns=("task", "model"), show="headings")
        self.models_tree.heading("task", text="Task")
        self.models_tree.heading("model", text="Model")
        self.models_tree.column("task", width=280, anchor="w")
        self.models_tree.column("model", width=700, anchor="w")
        self.models_tree.pack(fill="both", expand=True)

        self.models_status = ttk.Label(self.tab_models, foreground="#006600")
        self.models_status.pack(fill="x")
        self._refresh_models()

    def _refresh_models(self) -> None:
        settings = get_settings()
        if not hasattr(self, "models_tree"):
            return
        for item in self.models_tree.get_children():
            self.models_tree.delete(item)
        for task, model in settings.model_map().items():
            self.models_tree.insert("", "end", values=(task, model))
        state = "configured" if settings.has_llm_key else "not configured"
        self.models_status.config(
            text=f"API key: {state}    |    Retrieval Top K: {settings.retrieval_top_k}"
        )

    def _build_settings_tab(self) -> None:
        top = ttk.Frame(self.tab_settings)
        top.pack(fill="x")
        ttk.Button(top, text="Create .env", command=self._create_env).pack(side="left")
        ttk.Button(top, text="Open .env", command=self._open_env).pack(side="left", padx=6)
        ttk.Button(top, text="Open data folder", command=self._open_data_folder).pack(side="left")
        ttk.Button(top, text="Reload settings", command=self._reload_settings).pack(side="left", padx=6)
        ttk.Button(top, text="Doctor", command=self._do_doctor).pack(side="left")

        frame = ttk.LabelFrame(self.tab_settings, text="Current configuration / dependencies", padding=6)
        frame.pack(fill="both", expand=True, pady=8)
        self.settings_text = scrolledtext.ScrolledText(frame, wrap="word")
        self.settings_text.pack(fill="both", expand=True)
        self.settings_text.insert("end", json.dumps(get_settings().summary(), indent=2))
        self.settings_text.config(state="disabled")

        note = (
            "Models are assigned per task on the '5. Models' tab. Edit .env to change them,\n"
            "then click 'Reload models'. With no API key the app falls back to local hash\n"
            "embeddings and extractive answers."
        )
        ttk.Label(self.tab_settings, text=note, foreground="#555555", justify="left").pack(
            fill="x", pady=(0, 6)
        )

    # ------------------------------------------------------ threading ----
    def _run_task(self, task: Callable[[], Any], on_done: Callable[[Any], None]) -> None:
        if self.busy:
            messagebox.showinfo("Busy", "Please wait until the current task finishes.")
            return
        self.busy = True
        self._set_status("Working...")

        def worker() -> None:
            try:
                value = task()
            except Exception as exc:  # noqa: BLE001
                value = exc
            self.queue.put((on_done, value))

        threading.Thread(target=worker, daemon=True).start()

    def _poll_queue(self) -> None:
        while True:
            try:
                callback, value = self.queue.get_nowait()
            except queue.Empty:
                break
            try:
                callback(value)
            except Exception as exc:  # noqa: BLE001
                messagebox.showerror("Error", str(exc))
        self.after(100, self._poll_queue)

    def _set_status(self, text: str) -> None:
        self.status_var.set(text)
        self.update_idletasks()

    def _log(self, message: str) -> None:
        self.ingest_log.insert("end", message + "\n")
        self.ingest_log.see("end")

    # -------------------------------------------------------- actions ----
    def _add_files(self) -> None:
        files = filedialog.askopenfilenames(
            title="Select files to ingest",
            filetypes=[
                ("Supported files", "*.pdf *.docx *.json *.jsonl *.csv *.tsv *.txt *.md *.html "
                                    "*.htm *.eml *.png *.jpg *.jpeg *.gif *.bmp *.webp"),
                ("All files", "*.*"),
            ],
        )
        for name in files:
            if name not in self.input_paths:
                self.input_paths.append(name)
                self.file_list.insert("end", name)

    def _add_folder(self) -> None:
        folder = filedialog.askdirectory(title="Select folder of documents")
        if folder:
            if folder not in self.input_paths:
                self.input_paths.append(folder)
                self.file_list.insert("end", folder + "  (folder)")

    def _remove_selected(self) -> None:
        for index in reversed(self.file_list.curselection()):
            self.file_list.delete(index)
            del self.input_paths[index]

    def _clear_files(self) -> None:
        self.file_list.delete(0, "end")
        self.input_paths.clear()

    def _do_ingest(self) -> None:
        if not self.input_paths:
            messagebox.showwarning("No input", "Add files or a folder first.")
            return
        paths = [
            item[:-10] if item.endswith("  (folder)") else item
            for item in self.input_paths
        ]
        self.ingest_log.delete("1.0", "end")
        self.notebook.select(self.tab_ingest)

        def task() -> Any:
            return ingest(paths, get_settings(), progress=lambda message: self.queue.put((self._log, message)))

        def done(result: Any) -> None:
            self.busy = False
            if isinstance(result, Exception):
                messagebox.showerror("Ingest failed", str(result))
                self._set_status("Ingest failed")
                return
            self.ingest_log.insert("end", "\n=== Summary ===\n")
            self.ingest_log.insert(
                "end", json.dumps(result.to_dict(), indent=2, ensure_ascii=True) + "\n"
            )
            self._set_status(
                f"Ingested {result.record_count} records / {result.chunk_count} chunks"
            )
            self._do_stats()

        self._run_task(task, done)

    def _do_search(self) -> None:
        query = self.search_entry.get().strip()
        if not query:
            messagebox.showwarning("No query", "Type a search word or phrase.")
            return
        try:
            top_k = int(self.search_k.get())
        except ValueError:
            top_k = 4

        def task() -> Any:
            return search(query, get_settings(), top_k)

        def done(result: Any) -> None:
            self.busy = False
            if isinstance(result, Exception):
                messagebox.showerror("Search failed", str(result))
                self._set_status("Search failed")
                return
            self.search_results = result["results"]
            for item in self.search_tree.get_children():
                self.search_tree.delete(item)
            for index, hit in enumerate(self.search_results, start=1):
                self.search_tree.insert(
                    "",
                    "end",
                    iid=str(index - 1),
                    values=(
                        index,
                        hit["source_file"],
                        hit["title"],
                        f"{hit['similarity']:.4f}",
                        f"{hit.get('rerank_score', 0.0):.4f}",
                        truncate(hit["text"], 180),
                    ),
                )
            self.search_detail.delete("1.0", "end")
            self._set_status(
                f"Search: {query} | {len(self.search_results)} results | "
                f"embed={result.get('embedding_model', result.get('embedding_backend', ''))} | "
                f"rerank={result.get('rerank_model', 'none')}"
            )

        self._run_task(task, done)

    def _on_search_select(self, _event: Any) -> None:
        selection = self.search_tree.selection()
        if not selection:
            return
        hit = self.search_results[int(selection[0])]
        self.search_detail.delete("1.0", "end")
        self.search_detail.insert(
            "end",
            f"Source: {hit['source_file']}\nTitle: {hit['title']}\n"
            f"Similarity: {hit['similarity']:.4f}\n\n{hit['text']}",
        )

    def _do_ask(self) -> None:
        question = self.question_entry.get().strip()
        if not question:
            messagebox.showwarning("No question", "Type a question first.")
            return
        try:
            top_k = int(self.ask_k.get())
        except ValueError:
            top_k = 4

        def task() -> Any:
            return ask(question, get_settings(), top_k)

        def done(result: Any) -> None:
            self.busy = False
            if isinstance(result, Exception):
                messagebox.showerror("Ask failed", str(result))
                self._set_status("Ask failed")
                return
            self.answer_text.delete("1.0", "end")
            self.answer_text.insert("end", result["answer"])
            self.ask_sources = result["sources"]
            for item in self.sources_tree.get_children():
                self.sources_tree.delete(item)
            for source in self.ask_sources:
                self.sources_tree.insert(
                    "",
                    "end",
                    values=(
                        source["index"],
                        source["source_file"],
                        f"{source['similarity']:.4f}",
                        f"{source.get('rerank_score', 0.0):.4f}",
                        source["excerpt"],
                    ),
                )
            self._set_status(f"Answer mode: {result['mode']}")

        self._run_task(task, done)

    def _do_stats(self) -> None:
        def task() -> Any:
            database = store_module.get_store(get_settings())
            try:
                return database.stats()
            finally:
                database.close()

        def done(result: Any) -> None:
            self.busy = False
            if isinstance(result, Exception):
                messagebox.showerror("Database error", str(result))
                return
            for item in self.stats_tree.get_children():
                self.stats_tree.delete(item)
            for key, value in result.items():
                self.stats_tree.insert("", "end", values=(key, value))

        self._run_task(task, done)

    def _do_doctor(self) -> None:
        def task() -> Any:
            settings = get_settings()
            dependencies = {}
            for module_name in (
                "unstructured", "pypdf", "docx", "sentence_transformers",
                "psycopg", "jsonschema", "dotenv", "PIL",
            ):
                try:
                    __import__(module_name)
                    dependencies[module_name] = "installed"
                except ImportError:
                    dependencies[module_name] = "missing (optional)"
            from pipeline.stages.embed import backend_info

            return {
                "settings": settings.summary(),
                "embedding": backend_info(settings),
                "optional_dependencies": dependencies,
                "env_file": str(DEFAULT_ENV_FILE),
                "env_exists": DEFAULT_ENV_FILE.exists(),
            }

        def done(result: Any) -> None:
            self.busy = False
            self._show_settings_json(result)

        self._run_task(task, done)

    def _show_settings_json(self, payload: Any) -> None:
        self.settings_text.config(state="normal")
        self.settings_text.delete("1.0", "end")
        self.settings_text.insert("end", json.dumps(payload, indent=2, ensure_ascii=True))
        self.settings_text.config(state="disabled")
        self.notebook.select(self.tab_settings)

    def _reload_settings(self) -> None:
        get_settings.cache_clear()
        self._show_settings_json(get_settings().summary())
        self._refresh_models()
        self._set_status("Settings reloaded")

    def _create_env(self) -> None:
        template = ROOT / ".env.example"
        if not DEFAULT_ENV_FILE.exists():
            shutil.copy2(template, DEFAULT_ENV_FILE)
            messagebox.showinfo("Created", f"Created {DEFAULT_ENV_FILE}")
        else:
            messagebox.showinfo("Exists", f"{DEFAULT_ENV_FILE} already exists.")
        self._open_env()

    @staticmethod
    def _open_path(path: Path) -> None:
        try:
            os.startfile(str(path))  # type: ignore[attr-defined]
        except Exception:
            messagebox.showinfo("Open manually", str(path))

    def _open_env(self) -> None:
        if not DEFAULT_ENV_FILE.exists():
            self._create_env()
            return
        self._open_path(DEFAULT_ENV_FILE)

    def _open_data_folder(self) -> None:
        self._open_path(PROJECT_ROOT / "data" / "raw")

    def _open_db_folder(self) -> None:
        self._open_path(PROJECT_ROOT / "data" / "db")

    def _on_close(self) -> None:
        self.destroy()


def main() -> int:
    app = PipelineDesktopApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
