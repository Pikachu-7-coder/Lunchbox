"""Command-line interface.

Zero-install usage from the project root:
    python run.py doctor
    python run.py inspect data/raw/sample.pdf
    python run.py ingest data/raw
    python run.py search "what is this about?"
    python run.py ask "summarize the key points"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import get_settings
from .pipeline import ask, ingest, search
from .stages import clean, parse
from .stages import store as store_module
from .utils import truncate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pipeline",
        description="Parse -> clean -> normalize -> chunk -> embed -> store -> ask",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("init", help="Create project folders and initialize the database")

    subparsers.add_parser("doctor", help="Show configuration and installed optional dependencies")

    inspect_parser = subparsers.add_parser("inspect", help="Phase 1+2: print typed elements (before/after)")
    inspect_parser.add_argument("path", help="File or folder to inspect")
    inspect_parser.add_argument("--limit", type=int, default=12, help="Elements to print per list")
    inspect_parser.add_argument("--no-clean", action="store_true", help="Skip the clean stage")

    ingest_parser = subparsers.add_parser("ingest", help="Run the full pipeline on file(s)/folder")
    ingest_parser.add_argument("paths", nargs="+", help="Files or folders to ingest")
    ingest_parser.add_argument("--quiet", action="store_true", help="Hide per-stage progress")

    search_parser = subparsers.add_parser("search", help="Semantic search over stored chunks")
    search_parser.add_argument("query")
    search_parser.add_argument("-k", "--top-k", type=int, default=None)

    ask_parser = subparsers.add_parser("ask", help="Grounded Q&A (RAG) over stored documents")
    ask_parser.add_argument("question")
    ask_parser.add_argument("-k", "--top-k", type=int, default=None)
    ask_parser.add_argument("--json", action="store_true", help="Print full JSON result")

    subparsers.add_parser("stats", help="Show row counts in the database")
    return parser


def main(argv: list[str] | None = None) -> int:
    # Windows consoles may not be UTF-8; parsed documents can contain any script.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:
            pass

    args = build_parser().parse_args(argv)
    settings = get_settings()

    try:
        if args.command == "init":
            database = store_module.get_store(settings)
            print(json.dumps({"status": "ok", "stats": database.stats()}, indent=2))
            database.close()

        elif args.command == "doctor":
            print(json.dumps(_doctor(settings), indent=2, ensure_ascii=True))

        elif args.command == "inspect":
            _inspect(args.path, args.limit, args.no_clean, settings)

        elif args.command == "ingest":
            result = ingest(
                args.paths,
                settings,
                progress=None if args.quiet else lambda message: print(message, flush=True),
            )
            print(json.dumps(result.to_dict(), indent=2, ensure_ascii=True))

        elif args.command == "search":
            result = search(args.query, settings, args.top_k)
            print(json.dumps(result, indent=2, ensure_ascii=True, default=str))

        elif args.command == "ask":
            result = ask(args.question, settings, args.top_k)
            if args.json:
                print(json.dumps(result, indent=2, ensure_ascii=True, default=str))
            else:
                print(result["answer"])
                print("\nSources:")
                for source in result["sources"]:
                    print(
                        f"  [{source['index']}] {source['source_file']} "
                        f"(similarity={source['similarity']}) - {truncate(source['excerpt'], 120)}"
                    )

        elif args.command == "stats":
            database = store_module.get_store(settings)
            print(json.dumps(database.stats(), indent=2))
            database.close()
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _inspect(path: str, limit: int, skip_clean: bool, settings) -> None:
    target = Path(path)
    if target.is_dir():
        parsed = parse.parse_folder(target, settings)
    else:
        parsed = {str(target): parse.parse_path(target, settings)}

    for file_name, (elements, backend) in parsed.items():
        print(f"\n=== {file_name} (backend: {backend}, elements: {len(elements)}) ===")
        if not elements:
            continue
        if skip_clean:
            for element in elements[:limit]:
                print(f"  [{element.category}] {truncate(element.text, 160)}")
            continue

        cleaned_elements, report = clean.clean_elements(elements, settings)
        print(f"  clean report: {report}")
        print("  BEFORE:")
        for element in elements[:limit]:
            print(f"    [{element.category}] {truncate(element.text, 160)}")
        print("  AFTER:")
        for element in cleaned_elements[:limit]:
            print(f"    [{element.category}] {truncate(element.text, 160)}")


def _doctor(settings) -> dict[str, object]:
    dependencies: dict[str, str] = {}
    for module_name in (
        "unstructured", "pypdf", "docx", "sentence_transformers",
        "psycopg", "jsonschema", "dotenv",
    ):
        try:
            __import__(module_name)
            dependencies[module_name] = "installed"
        except ImportError:
            dependencies[module_name] = "missing (optional)"
    info: dict[str, object] = {
        "settings": settings.summary(),
        "optional_dependencies": dependencies,
        "sqlite_path": str(settings.sqlite_path),
        "raw_dir": str(settings.raw_dir),
        "processed_dir": str(settings.processed_dir),
    }
    try:
        from .stages.embed import backend_info

        info["embedding"] = backend_info(settings)
    except Exception as exc:
        info["embedding"] = {"error": str(exc)}
    return info


if __name__ == "__main__":
    raise SystemExit(main())
