#!/usr/bin/env python3
"""
Serve one information silo as a small JSON API, for an orchestrator (or any
other program) to call. There is no web page: for a human interface use
web.py, or silo_client.py from a terminal.

It is ask.py's retrieval and answering, kept in memory between requests:
the embedding model and the silo's Chroma index are loaded once at start-up,
and the index is reopened automatically if build_index.py rebuilds it.

Normally you don't start this yourself: run_silos.py starts one per silo
listed in silos.json. To run one by hand:

    uv run silo_server.py --silo valheim --port 8103

Endpoints (all JSON):

    GET  /health   {"status": "ok", "silo": ..., "ready": true|false}
    GET  /info     silo name, description, model, chunk count, readiness
    POST /search   {"question": "...", "top_k": 6}  -> the matching excerpts only
    POST /ask      {"question": "...", "top_k": 6}  -> an answer written from them,
                                                      with its sources and excerpts

If the SILO_TOKEN environment variable is set, every request except
/health must send "Authorization: Bearer <SILO_TOKEN>".

Status codes: 400 bad request, 401 missing/wrong token, 502 the model
endpoint failed, 503 the silo's index hasn't been built yet.
"""
import argparse
import hmac
import logging
import os
import signal
import sys
import threading
import time

from chromadb.api.shared_system_client import SharedSystemClient
from flask import Flask, jsonify, request
from werkzeug.serving import make_server

from ask import SiloNotReadyError, generate_answer, load_embedding_model, open_collection, retrieve
from llm import LLMClient, LLMError, add_llm_arguments, resolve_config
from silos import add_silo_argument, build_marker

MAX_TOP_K = 20
DEFAULT_TOP_K = 6
MAX_QUESTION_CHARS = 4000

log = logging.getLogger("silo_server")


class SiloService:
    """Everything one silo needs to answer: embedding model, index, model endpoint."""

    def __init__(self, silo: str, description: str, llm_config):
        self.silo = silo
        self.description = description
        self.llm_config = llm_config
        self.client = LLMClient(llm_config)
        self._lock = threading.RLock()
        self._model = None
        self._collection = None
        self._fingerprint = None

    # --- loading ---------------------------------------------------------

    def warm_up(self):
        """Load the embedding model and open the index now, so the first question isn't slow."""
        started = time.monotonic()
        self.model()
        try:
            self.collection()
            log.info("silo '%s' ready (%d chunks) in %.1fs", self.silo, self.chunk_count(),
                     time.monotonic() - started)
        except SiloNotReadyError as e:
            log.warning("%s", e)

    def model(self):
        with self._lock:
            if self._model is None:
                self._model = load_embedding_model()
            return self._model

    def _index_fingerprint(self) -> int:
        try:
            return os.stat(build_marker(self.silo)).st_mtime_ns
        except FileNotFoundError:  # being rebuilt, or built before the marker existed
            return 0

    def collection(self):
        """The silo's collection, reopened if build_index.py has rebuilt it since."""
        with self._lock:
            fingerprint = self._index_fingerprint()
            if self._collection is None or fingerprint != self._fingerprint:
                if self._collection is not None:
                    # Chroma caches opened databases in-process; drop it to read the new index.
                    SharedSystemClient.clear_system_cache()
                    log.info("index for silo '%s' changed on disk, reopening", self.silo)
                self._collection = None
                self._collection = open_collection(self.silo)
                self._fingerprint = fingerprint
            return self._collection

    def ready(self) -> bool:
        try:
            self.collection()
            return True
        except SiloNotReadyError:
            return False

    def chunk_count(self):
        try:
            return self.collection().count()
        except SiloNotReadyError:
            return None

    # --- work ------------------------------------------------------------

    def search(self, question: str, top_k: int):
        # The lock covers only retrieval, so several questions can wait on the model at once.
        with self._lock:
            return retrieve(self.collection(), self.model(), question, top_k)

    def ask(self, question: str, top_k: int):
        t0 = time.monotonic()
        hits = self.search(question, top_k)
        t1 = time.monotonic()
        answer = generate_answer(self.client, hits, question, self.silo)
        t2 = time.monotonic()
        return answer, hits, {"retrieve_s": round(t1 - t0, 3), "generate_s": round(t2 - t1, 3)}


def sources_from(hits):
    """Unique source pages in the order they were retrieved."""
    seen, sources = set(), []
    for hit in hits:
        if hit["url"] not in seen:
            seen.add(hit["url"])
            sources.append({"title": hit["title"], "url": hit["url"]})
    return sources


def create_app(service: SiloService, token: str | None = None) -> Flask:
    app = Flask(__name__)
    app.json.sort_keys = False

    def error(status: int, message: str):
        return jsonify({"silo": service.silo, "error": message}), status

    @app.before_request
    def check_token():
        if not token or request.path == "/health":
            return None
        header = request.headers.get("Authorization", "")
        supplied = header[7:] if header.startswith("Bearer ") else ""
        if not hmac.compare_digest(supplied.encode(), token.encode()):
            return error(401, "missing or wrong bearer token")
        return None

    def read_question():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            raise ValueError('send a JSON object, e.g. {"question": "..."}')
        question = body.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError('"question" must be a non-empty string')
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f'"question" is longer than {MAX_QUESTION_CHARS} characters')
        top_k = body.get("top_k", DEFAULT_TOP_K)
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= MAX_TOP_K:
            raise ValueError(f'"top_k" must be a whole number from 1 to {MAX_TOP_K}')
        return question.strip(), top_k

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "silo": service.silo, "ready": service.ready()})

    @app.get("/info")
    def info():
        return jsonify({
            "silo": service.silo,
            "description": service.description,
            "model": service.llm_config.label,
            "provider": service.llm_config.provider,
            "ready": service.ready(),
            "chunks": service.chunk_count(),
            "max_top_k": MAX_TOP_K,
        })

    @app.post("/search")
    def search():
        try:
            question, top_k = read_question()
            hits = service.search(question, top_k)
        except ValueError as e:
            return error(400, str(e))
        except SiloNotReadyError as e:
            return error(503, str(e))
        return jsonify({"silo": service.silo, "question": question, "hits": hits})

    @app.post("/ask")
    def ask():
        try:
            question, top_k = read_question()
            service.llm_config.check()
            answer, hits, timings = service.ask(question, top_k)
        except ValueError as e:
            return error(400, str(e))
        except SiloNotReadyError as e:
            return error(503, str(e))
        except LLMError as e:
            return error(502, str(e))
        except Exception as e:  # e.g. an API error raised by the Anthropic SDK
            log.exception("failed to answer")
            return error(502, f"the model endpoint failed: {e}")
        return jsonify({
            "silo": service.silo,
            "question": question,
            "answer": answer,
            "sources": sources_from(hits),
            "hits": hits,
            "model": service.llm_config.label,
            "timings": timings,
        })

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_silo_argument(parser)
    parser.add_argument("--host", default="127.0.0.1", help="Address to listen on (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, required=True, help="Port to listen on")
    parser.add_argument("--description", default="", help="What this silo covers (reported by /info)")
    add_llm_arguments(parser)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

    try:
        llm_config = resolve_config(args.provider, args.model, args.base_url)
    except LLMError as e:
        sys.exit(str(e))
    try:
        llm_config.check()
    except LLMError as e:
        log.warning("%s /ask will fail until this is fixed; /search still works.", e)

    service = SiloService(args.silo, args.description, llm_config)
    log.info("silo '%s': answering with %s", args.silo, llm_config.label)
    service.warm_up()

    token = os.environ.get("SILO_TOKEN") or None
    server = make_server(args.host, args.port, create_app(service, token), threaded=True)

    def stop(signum, frame):
        log.info("silo '%s' shutting down", args.silo)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    log.info("silo '%s' listening on http://%s:%d", args.silo, args.host, args.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
