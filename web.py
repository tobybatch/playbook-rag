#!/usr/bin/env python3
"""
A small web interface for asking questions about an information silo.

It uses the same retrieval and prompt as ask.py: pick a silo, type a
question, and get an answer grounded in that silo's indexed content, along
with the excerpts it was answered from.

Needs at least one silo built with build_index.py. Answers come from Claude
by default (set ANTHROPIC_API_KEY), or from a local Ollama model or any
OpenAI-compatible server - see llm.py and the --provider option.

Usage:
    uv run web.py                        # http://127.0.0.1:5000
    uv run web.py --port 8080
    uv run web.py --silo dxw-playbook    # silo selected when the page first opens
    uv run web.py --host 0.0.0.0         # listen on your network too (no login - be careful)
    uv run web.py --provider ollama --model llama3.1   # answer with a local Ollama model
"""
import argparse
import os
import sys
import threading

from chromadb.api.shared_system_client import SharedSystemClient
from flask import Flask, render_template, request
from markdown_it import MarkdownIt

from ask import (
    SiloNotReadyError,
    generate_answer,
    load_embedding_model,
    open_collection,
    retrieve,
)
from llm import LLMClient, LLMError, add_llm_arguments, resolve_config
from silos import DEFAULT_SILO, build_marker, index_dir, list_silos, validate_silo_name

app = Flask(__name__)

# The model's answers are markdown. Raw HTML is disabled so nothing from the
# crawled pages or the model can inject markup into the page.
_markdown = MarkdownIt("commonmark", {"html": False, "linkify": False}).enable("table")

# Loaded lazily and shared between requests: the embedding model is the slow
# part (a few seconds), and each silo's collection is opened once and reused
# until build_index.py rebuilds that silo.
_lock = threading.RLock()
_model = None
_collections: dict = {}  # silo -> (index fingerprint, collection)
_client = None
_llm_config = None  # set in main(), or from LLM_* environment variables on first use


def get_model():
    global _model
    with _lock:
        if _model is None:
            _model = load_embedding_model()
        return _model


def index_fingerprint(silo: str) -> int:
    """Changes whenever build_index.py starts or finishes rebuilding the silo."""
    try:
        return os.stat(build_marker(silo)).st_mtime_ns
    except FileNotFoundError:  # being rebuilt right now, or built before the marker existed
        return 0


def get_collection(silo: str):
    """The silo's collection, reopened if the index has changed on disk since.

    build_index.py may be run in another process while this server is up (for
    example with `docker exec`). It replaces the collection, and Chroma keeps
    each database it has opened cached in memory, so a stale handle would
    either fail or keep answering from the old (or half-built) index. While a
    rebuild is running, answers come from whatever has been indexed so far.
    """
    with _lock:
        fingerprint = index_fingerprint(silo)
        cached = _collections.get(silo)
        if cached is None or cached[0] != fingerprint:
            if _collections:
                # Drop Chroma's in-process cache so the new data is read from disk.
                # This closes every open silo, so they're all reopened on next use.
                SharedSystemClient.clear_system_cache()
                _collections.clear()
            _collections[silo] = (fingerprint, open_collection(silo))
        return _collections[silo][1]


def search(silo: str, question: str):
    # Held across the query so another request can't reset Chroma's cache mid-search.
    with _lock:
        return retrieve(get_collection(silo), get_model(), question)


def get_llm_config():
    global _llm_config
    with _lock:
        if _llm_config is None:
            _llm_config = resolve_config()
        return _llm_config


def get_client():
    global _client
    with _lock:
        if _client is None:
            _client = LLMClient(get_llm_config())
        return _client


def silo_options():
    """All known silos, with whether each has a built index."""
    options = []
    for name in list_silos():
        path = index_dir(name)
        options.append({"name": name, "ready": os.path.isdir(path) and bool(os.listdir(path))})
    return options


@app.route("/", methods=["GET", "POST"])
def index():
    silos = silo_options()
    default_silo = app.config.get("DEFAULT_SILO", DEFAULT_SILO)
    if not any(s["name"] == default_silo and s["ready"] for s in silos):
        ready = [s["name"] for s in silos if s["ready"]]
        default_silo = ready[0] if ready else default_silo

    silo = request.values.get("silo", default_silo)
    question = (request.form.get("question") or "").strip()
    answer_html = None
    hits = []
    error = None

    if request.method == "POST" and question:
        try:
            validate_silo_name(silo)
            get_llm_config().check()
            hits = search(silo, question)
            answer = generate_answer(get_client(), hits, question, silo)
            answer_html = _markdown.render(answer)
        except (ValueError, SiloNotReadyError, LLMError) as e:
            error = str(e)
        except Exception as e:  # e.g. an API error from Anthropic
            app.logger.exception("Failed to answer question")
            error = f"Something went wrong: {e}"

    return render_template(
        "index.html",
        silos=silos,
        silo=silo,
        question=question,
        answer_html=answer_html,
        hits=hits,
        error=error,
        model=get_llm_config().label,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1", help="Address to listen on (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=5000, help="Port to listen on (default: 5000)")
    parser.add_argument("--silo", "-s", default=DEFAULT_SILO, metavar="NAME",
                        help="Silo selected when the page first opens")
    parser.add_argument("--debug", action="store_true", help="Run Flask in debug mode (auto-reload)")
    add_llm_arguments(parser)
    args = parser.parse_args()

    global _llm_config
    try:
        _llm_config = resolve_config(args.provider, args.model, args.base_url)
    except LLMError as e:
        sys.exit(str(e))
    print(f"Answering with {_llm_config.label}", file=sys.stderr)
    try:
        _llm_config.check()
    except LLMError as e:
        print(f"Warning: {e} Questions will fail until this is fixed.", file=sys.stderr)

    app.config["DEFAULT_SILO"] = args.silo
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
