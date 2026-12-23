"""
AWS Lambda entry point for one silo: silo_server.py's JSON API in a function.

Terraform creates one function per silo in silos.json, all from the same zip.
Each answers the same requests as silo_server.py (GET /health, GET /info,
POST /search, POST /ask), through its function URL or when the orchestrator
function invokes it directly.

Environment (set by Terraform):

    SILO_NAME          which silo this function serves
    SILO_DESCRIPTION   what it covers (reported by /info)
    INDEX_BUCKET       S3 bucket holding the index; INDEX_PREFIX the folder in it
    LLM_PROVIDER, LLM_MODEL, LLM_BASE_URL   the model endpoint, as for llm.py
                       (normally bedrock: LocalStack's Bedrock, which passes
                       the calls on to Ollama on your machine)
    SILO_TOKEN         optional bearer token, as for silo_server.py
"""
import logging
import os
import threading

# Before the project modules are imported: the index goes in /tmp, the only
# writable place, and nothing tries to phone home.
os.environ.setdefault("PLAYBOOK_DATA_DIR", "/tmp/data")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import silo_server  # noqa: E402
from index_sync import sync_index  # noqa: E402
from llm import resolve_config  # noqa: E402
from onnx_embedder import OnnxMiniLM  # noqa: E402
from silos import index_dir  # noqa: E402
from wsgi_adapter import handle  # noqa: E402

logging.getLogger().setLevel(logging.INFO)
log = logging.getLogger("silo_lambda")


class LambdaSiloService(silo_server.SiloService):
    """silo_server's service, embedding with ONNX instead of sentence-transformers."""

    def model(self):
        with self._lock:
            if self._model is None:
                self._model = OnnxMiniLM()
            return self._model


_app = None
_init_lock = threading.Lock()


def get_app():
    """Copy the index and load the model on the first request, then reuse them while warm."""
    global _app
    with _init_lock:
        if _app is None:
            silo = os.environ["SILO_NAME"]
            bucket = os.environ.get("INDEX_BUCKET")
            if bucket:
                sync_index(bucket, os.environ.get("INDEX_PREFIX") or f"indexes/{silo}/", index_dir(silo))
            config = resolve_config()
            service = LambdaSiloService(silo, os.environ.get("SILO_DESCRIPTION", ""), config)
            log.info("silo '%s': answering with %s", silo, config.label)
            service.warm_up()
            _app = silo_server.create_app(service, os.environ.get("SILO_TOKEN") or None)
        return _app


def handler(event, context):
    return handle(get_app(), event)
