#!/usr/bin/env python3
"""
The orchestrator: a web page that takes a question, has a language model
choose which silo should answer it, and asks that silo's server.

It needs the silo servers running (uv run run_silos.py). It reads silos.json
for each silo's port and description; the descriptions are all the router
model sees when it chooses, so make them say what each silo covers.

Usage:
    uv run orchestrator.py                    # http://127.0.0.1:8100
    uv run orchestrator.py --port 8080
    uv run orchestrator.py --provider ollama --model qwen2.5:14b   # model that routes

The routing model comes from the same LLM_* settings (and .env) as the silos,
so by default one Ollama model does both jobs and stays loaded.

Besides the page there is a JSON endpoint for programs:

    POST /api/ask  {"question": "...", "silo": "auto" | "<name>"}
"""
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from flask import Flask, jsonify, render_template, request
from markdown_it import MarkdownIt

from llm import LLMClient, LLMError, add_llm_arguments, resolve_config
from run_silos import load_dotenv
from silo_client import DEFAULT_REGISTRY, SiloClient, SiloError

HERE = os.path.dirname(os.path.abspath(__file__))
AUTO = "auto"
MAX_QUESTION_CHARS = 4000

ROUTER_PROMPT = """You route questions to the knowledge base most likely to contain the answer.

The knowledge bases are:
{catalog}

Reply with only a JSON object, nothing else:
{{"silo": "<one name from the list, or none>", "reason": "<one short sentence>"}}

Choose "none" if no knowledge base is likely to cover the question. \
Judge only from the descriptions above; do not answer the question yourself."""

app = Flask(__name__, template_folder=os.path.join(HERE, "templates"))
_markdown = MarkdownIt("commonmark", {"html": False, "linkify": False}).enable("table")
_state: dict = {}


def silos() -> SiloClient:
    return _state["silos"]


def router() -> LLMClient:
    return _state["router"]


def silo_status() -> list[dict]:
    """Every silo in the registry with whether its server is up and indexed, checked in parallel."""
    catalog = silos().catalog()

    def check(entry):
        try:
            state = "ready" if silos().health(entry["name"], timeout=2).get("ready") else "not indexed"
        except SiloError:
            state = "down"
        return dict(entry, state=state, ready=state == "ready")

    with ThreadPoolExecutor(max_workers=len(catalog)) as pool:
        return list(pool.map(check, catalog))


def parse_route(text: str, names: list[str]) -> tuple[str | None, str]:
    """Pull {"silo", "reason"} out of the router's reply, tolerating extra text around it."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    match = re.search(r"\{.*\}", text, flags=re.S)
    if match:
        try:
            data = json.loads(match.group(0))
            choice = str(data.get("silo", "")).strip().lower()
            reason = str(data.get("reason", "")).strip()
            lookup = {n.lower(): n for n in names}
            if choice in lookup:
                return lookup[choice], reason
            if choice in ("none", "null", ""):
                return None, reason or "No silo covers this question."
        except (ValueError, AttributeError):
            pass
    # Not valid JSON: accept the reply if it names exactly one silo.
    mentioned = [n for n in names if re.search(rf"\b{re.escape(n)}\b", text, flags=re.I)]
    if len(mentioned) == 1:
        return mentioned[0], "(chosen from an unstructured router reply)"
    return None, f"The router's reply couldn't be understood: {text[:200]!r}"


def route(question: str, available: list[dict]) -> tuple[str | None, str]:
    catalog = "\n".join(f"- {s['name']}: {s['description']}" for s in available)
    reply = router().complete(system=ROUTER_PROMPT.format(catalog=catalog), user=f"Question: {question}")
    return parse_route(reply, [s["name"] for s in available])


def orchestrate(question: str, choice: str) -> dict:
    """Route (unless a silo was chosen) and ask. Returns a dict for the page or the API."""
    status = silo_status()
    available = [s for s in status if s["ready"]]
    result = {"question": question, "mode": choice, "silo": None, "reason": None,
              "answer": None, "sources": [], "hits": [], "timings": {}, "status": status}
    if not available:
        raise RuntimeError("No silo is up and indexed. Start them with 'uv run run_silos.py'.")

    t0 = time.monotonic()
    if choice == AUTO:
        silo, reason = route(question, available)
        result["timings"]["route_s"] = round(time.monotonic() - t0, 3)
    else:
        if choice not in {s["name"] for s in available}:
            raise RuntimeError(f"Silo '{choice}' isn't available right now.")
        silo, reason = choice, "Chosen by you."
    result["silo"], result["reason"] = silo, reason
    if silo is None:
        return result

    reply = silos().ask(silo, question)
    result.update(answer=reply["answer"], sources=reply["sources"], hits=reply["hits"],
                  model=reply.get("model"))
    result["timings"].update(reply.get("timings", {}))
    result["timings"]["total_s"] = round(time.monotonic() - t0, 3)
    return result


@app.route("/", methods=["GET", "POST"])
def index():
    question = (request.form.get("question") or "").strip()
    choice = request.form.get("silo") or AUTO
    result, error = None, None
    if request.method == "POST" and question:
        try:
            if len(question) > MAX_QUESTION_CHARS:
                raise RuntimeError(f"Questions are limited to {MAX_QUESTION_CHARS} characters.")
            result = orchestrate(question, choice)
            if result["answer"]:
                result["answer_html"] = _markdown.render(result["answer"])
        except (RuntimeError, SiloError, LLMError) as e:
            error = str(e)
        except Exception as e:
            app.logger.exception("Failed to answer")
            error = f"Something went wrong: {e}"
    return render_template("orchestrator.html", status=(result or {}).get("status") or silo_status(),
                           question=question, choice=choice, result=result, error=error,
                           router_model=_state["router_label"])


@app.post("/api/ask")
def api_ask():
    body = request.get_json(silent=True) or {}
    question = body.get("question")
    if not isinstance(question, str) or not question.strip() or len(question) > MAX_QUESTION_CHARS:
        return jsonify({"error": f'"question" must be 1-{MAX_QUESTION_CHARS} characters'}), 400
    try:
        result = orchestrate(question.strip(), body.get("silo") or AUTO)
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    except (SiloError, LLMError) as e:
        return jsonify({"error": str(e)}), 502
    return jsonify(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1", help="Address to listen on (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8100, help="Port to listen on (default: 8100)")
    parser.add_argument("--registry", default=DEFAULT_REGISTRY, help="Path to silos.json")
    parser.add_argument("--debug", action="store_true", help="Run Flask in debug mode (auto-reload)")
    add_llm_arguments(parser)
    args = parser.parse_args()

    load_dotenv(os.path.join(HERE, ".env"))
    try:
        config = resolve_config(args.provider, args.model, args.base_url)
        config.check()
    except LLMError as e:
        sys.exit(str(e))
    _state.update(silos=SiloClient(args.registry), router=LLMClient(config), router_label=config.label)
    print(f"Routing with {config.label}; open http://{args.host}:{args.port}", file=sys.stderr)
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)


if __name__ == "__main__":
    main()
