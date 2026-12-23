#!/usr/bin/env python3
"""
Talk to the silo servers started by run_silos.py. Uses only the standard
library, so an orchestrator can copy or import this without the RAG stack.

silos.json is the registry: each silo's name, port (or full "url") and a
description of what it covers. An orchestrator can read the descriptions (here, or live from each
server's /info) to decide which silo to send a question to.

From code:

    from silo_client import SiloClient
    silos = SiloClient()                       # reads silos.json
    silos.catalog()                            # [{"name", "description", "url"}, ...]
    silos.ask("valheim", "How do I make bronze?")["answer"]
    silos.search("valheim", "bronze", top_k=3)["hits"]

From a terminal (handy for testing, since the servers have no web page):

    uv run silo_client.py                                  # list silos and whether each is up
    uv run silo_client.py valheim "How do I make bronze?"  # ask one silo
    uv run silo_client.py --search valheim "bronze"        # just the retrieved excerpts
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REGISTRY = os.path.join(HERE, "silos.json")
DEFAULT_TIMEOUT = 330  # a little over llm.py's 300 s model timeout


class SiloError(Exception):
    """A silo couldn't be reached or answered with an error."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def load_registry(path: str = DEFAULT_REGISTRY) -> dict:
    """Read and check silos.json: {"host": ..., "silos": [{"name", "port", "description"}, ...]}."""
    with open(path, encoding="utf-8") as f:
        registry = json.load(f)
    silos = registry.get("silos")
    if not isinstance(silos, list) or not silos:
        raise ValueError(f'{path}: "silos" must be a non-empty list')
    names, ports = set(), set()
    for entry in silos:
        name, port, url = entry.get("name"), entry.get("port"), entry.get("url")
        # A silo is reached at host:port, or at a full "url" (e.g. a Lambda function URL)
        if not isinstance(name, str) or not (isinstance(port, int) or isinstance(url, str)):
            raise ValueError(f'{path}: every silo needs a "name" (text) and a "port" (number) or "url": {entry}')
        if name in names or (port is not None and port in ports):
            raise ValueError(f"{path}: silo name '{name}' or port {port} is used twice")
        names.add(name)
        if port is not None:
            ports.add(port)
    registry.setdefault("host", "127.0.0.1")
    return registry


class SiloClient:
    def __init__(self, registry_path: str = DEFAULT_REGISTRY, token: str | None = None,
                 timeout: float = DEFAULT_TIMEOUT):
        self.registry = load_registry(registry_path)
        self.token = token if token is not None else os.environ.get("SILO_TOKEN")
        self.timeout = timeout
        self._silos = {s["name"]: s for s in self.registry["silos"]}

    def names(self) -> list[str]:
        return list(self._silos)

    def url(self, silo: str) -> str:
        if silo not in self._silos:
            raise SiloError(f"unknown silo '{silo}' (known: {', '.join(self._silos)})")
        if self._silos[silo].get("url"):
            return self._silos[silo]["url"].rstrip("/")
        host = self._silos[silo].get("host", self.registry["host"])
        return f"http://{host}:{self._silos[silo]['port']}"

    def catalog(self) -> list[dict]:
        """What each silo covers, as written in silos.json - the orchestrator's menu."""
        return [{"name": n, "description": s.get("description", ""), "url": self.url(n)}
                for n, s in self._silos.items()]

    def _request(self, silo: str, path: str, body: dict | None = None, timeout: float | None = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url(silo) + path, data=data, method="POST" if data else "GET")
        req.add_header("Accept", "application/json")
        if data:
            req.add_header("Content-Type", "application/json")
        if self.token:
            req.add_header("Authorization", f"Bearer {self.token}")
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            try:
                message = json.load(e).get("error", e.reason)
            except ValueError:
                message = e.reason
            raise SiloError(f"silo '{silo}': {message}", status=e.code) from None
        except (urllib.error.URLError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise SiloError(f"silo '{silo}' isn't reachable at {self.url(silo)} ({reason}). "
                            "Is run_silos.py running?") from None

    def health(self, silo: str, timeout: float = 3) -> dict:
        return self._request(silo, "/health", timeout=timeout)

    def info(self, silo: str) -> dict:
        return self._request(silo, "/info", timeout=10)

    def search(self, silo: str, question: str, top_k: int = 6) -> dict:
        return self._request(silo, "/search", {"question": question, "top_k": top_k})

    def ask(self, silo: str, question: str, top_k: int = 6) -> dict:
        return self._request(silo, "/ask", {"question": question, "top_k": top_k})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--registry", default=DEFAULT_REGISTRY, help="Path to silos.json")
    parser.add_argument("--search", action="store_true", help="Show the retrieved excerpts instead of an answer")
    parser.add_argument("--top-k", type=int, default=6, help="How many excerpts to retrieve (default 6)")
    parser.add_argument("--json", action="store_true", help="Print the raw JSON reply")
    parser.add_argument("silo", nargs="?", help="Silo to ask (omit to list silos)")
    parser.add_argument("question", nargs="*", help="The question")
    args = parser.parse_args()

    client = SiloClient(args.registry)

    if not args.silo:
        for entry in client.catalog():
            try:
                h = client.health(entry["name"])
                state = "ready" if h.get("ready") else "up, index not built"
            except SiloError:
                state = "down"
            print(f"{entry['name']:<14} {entry['url']:<24} {state}\n    {entry['description']}")
        return
    if not args.question:
        sys.exit("Give a question after the silo name.")

    question = " ".join(args.question)
    try:
        reply = (client.search if args.search else client.ask)(args.silo, question, args.top_k)
    except SiloError as e:
        sys.exit(str(e))

    if args.json:
        print(json.dumps(reply, indent=2))
    elif args.search:
        for i, hit in enumerate(reply["hits"], 1):
            print(f"[{i}] {hit['title']} ({hit['url']}) distance={hit['distance']:.3f}\n{hit['text']}\n")
    else:
        print(reply["answer"])
        t = reply.get("timings", {})
        print(f"\n({reply['model']}; retrieval {t.get('retrieve_s')}s, answer {t.get('generate_s')}s)",
              file=sys.stderr)


if __name__ == "__main__":
    main()
