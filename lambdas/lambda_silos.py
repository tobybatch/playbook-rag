"""
A SiloClient that calls the silo Lambda functions instead of local servers.

It has the methods orchestrator.py uses from silo_client.SiloClient
(catalog, health, info, search, ask), so the orchestrator's routing code runs
unchanged in its own Lambda function. Each call invokes the silo's function
with a function-URL-style event, so the silo function only has one way in.
"""
import base64
import json
import os

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from silo_client import SiloError
from wsgi_adapter import make_event

# A silo has to copy its index and load the model on a cold start, and the
# model endpoint can take minutes, so allow up to Lambda's own 15-minute limit.
INVOKE_TIMEOUT = 900


class LambdaSiloClient:
    def __init__(self, catalog: list[dict], token: str | None = None):
        """`catalog`: [{"name", "description", "function"}, ...] - Terraform passes it as SILO_CATALOG."""
        self._silos = {s["name"]: s for s in catalog}
        self.token = token if token is not None else os.environ.get("SILO_TOKEN")
        self._lambda = boto3.client("lambda", config=Config(
            read_timeout=INVOKE_TIMEOUT, connect_timeout=10, retries={"max_attempts": 0}))

    def names(self) -> list[str]:
        return list(self._silos)

    def url(self, silo: str) -> str:
        return f"lambda:{self._entry(silo)['function']}"

    def catalog(self) -> list[dict]:
        return [{"name": n, "description": s.get("description", ""), "url": self.url(n)}
                for n, s in self._silos.items()]

    def _entry(self, silo: str) -> dict:
        if silo not in self._silos:
            raise SiloError(f"unknown silo '{silo}' (known: {', '.join(self._silos)})")
        return self._silos[silo]

    def _request(self, silo: str, method: str, path: str, body: dict | None = None) -> dict:
        function = self._entry(silo)["function"]
        headers = {"content-type": "application/json"}
        if self.token:
            headers["authorization"] = f"Bearer {self.token}"
        event = make_event(method, path, json.dumps(body) if body is not None else "", headers)
        try:
            reply = self._lambda.invoke(FunctionName=function, Payload=json.dumps(event).encode())
        except (BotoCoreError, ClientError) as e:
            raise SiloError(f"silo '{silo}' couldn't be invoked ({function}): {e}") from None

        raw = reply["Payload"].read()
        try:
            payload = json.loads(raw or b"null")
        except ValueError:
            raise SiloError(f"silo '{silo}' returned something that isn't JSON: {raw[:200]!r}") from None
        if reply.get("FunctionError"):
            message = payload.get("errorMessage") if isinstance(payload, dict) else payload
            raise SiloError(f"silo '{silo}' failed: {message}")

        status = payload.get("statusCode", 200)
        text = payload.get("body") or ""
        if payload.get("isBase64Encoded"):
            text = base64.b64decode(text).decode("utf-8", "replace")
        try:
            data = json.loads(text) if text else {}
        except ValueError:
            data = {"error": text[:200]}
        if status >= 400:
            raise SiloError(f"silo '{silo}': {data.get('error', f'HTTP {status}')}", status=status)
        return data

    # The timeout arguments are accepted for compatibility with SiloClient but
    # not used: a cold silo needs longer than the local servers' few seconds.
    def health(self, silo: str, timeout: float | None = None) -> dict:
        return self._request(silo, "GET", "/health")

    def info(self, silo: str) -> dict:
        return self._request(silo, "GET", "/info")

    def search(self, silo: str, question: str, top_k: int = 6) -> dict:
        return self._request(silo, "POST", "/search", {"question": question, "top_k": top_k})

    def ask(self, silo: str, question: str, top_k: int = 6) -> dict:
        return self._request(silo, "POST", "/ask", {"question": question, "top_k": top_k})
