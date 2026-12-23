"""
AWS Lambda entry point for the orchestrator: orchestrator.py's web page and
POST /api/ask, served through a function URL.

The routing model is called through llm.py as usual (normally
LLM_PROVIDER=bedrock), and each silo is a Lambda function invoked directly
(see lambda_silos.py) rather than a server on a local port.

Environment (set by Terraform):

    SILO_CATALOG   JSON list of {"name", "description", "function"} for each silo
    LLM_PROVIDER, LLM_MODEL, LLM_BASE_URL   the routing model, as for llm.py
    SILO_TOKEN     optional bearer token the silo functions expect
"""
import json
import logging
import os
import threading

import orchestrator
from lambda_silos import LambdaSiloClient
from llm import LLMClient, resolve_config
from wsgi_adapter import handle

logging.getLogger().setLevel(logging.INFO)
log = logging.getLogger("orchestrator_lambda")

_ready = False
_init_lock = threading.Lock()


def setup():
    global _ready
    with _init_lock:
        if not _ready:
            config = resolve_config()
            config.check()
            silos = LambdaSiloClient(json.loads(os.environ["SILO_CATALOG"]))
            orchestrator._state.update(silos=silos, router=LLMClient(config), router_label=config.label)
            log.info("routing with %s between %s", config.label, ", ".join(silos.names()))
            _ready = True


def handler(event, context):
    setup()
    return handle(orchestrator.app, event)
