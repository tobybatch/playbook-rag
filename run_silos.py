#!/usr/bin/env python3
"""
Start one silo server (silo_server.py) per silo in silos.json, as ordinary
local processes - no containers - and keep them running.

Each server holds one silo's index and its own copy of the embedding model,
listens only on 127.0.0.1 at the port silos.json gives it, and answers JSON
(see silo_server.py). If one crashes it is restarted. Ctrl+C (or SIGTERM)
stops them all.

Settings for the model endpoint come from the environment as usual (LLM_*,
ANTHROPIC_API_KEY - see llm.py), with any missing ones read from .env. A silo
entry in silos.json can override them for that silo with an "llm" object:
{"provider": "ollama", "model": "llama3.1", "base_url": "..."}.

Usage:
    uv run run_silos.py                    # start every silo in silos.json
    uv run run_silos.py --only valheim     # start just these (repeatable)
    uv run run_silos.py --build-missing    # first build any silo index that doesn't exist yet
    uv run run_silos.py --status           # report which silos are up, then exit

Each server's output goes to logs/<silo>.log and, prefixed, to this terminal.
"""
import argparse
import os
import signal
import socket
import subprocess
import sys
import threading
import time

from silo_client import DEFAULT_REGISTRY, SiloClient, SiloError, load_registry

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(HERE, "logs")
STARTUP_TIMEOUT = 180   # seconds to wait for a server to answer /health
STABLE_AFTER = 60       # a server that ran this long resets its restart back-off
MAX_BACKOFF = 60
_print_lock = threading.Lock()


def say(message: str):
    with _print_lock:
        print(message, flush=True)


def load_dotenv(path: str):
    """Copy KEY=value (or KEY: value) lines from .env into os.environ, without overriding."""
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:]
            sep = min((i for i in (line.find("="), line.find(":")) if i > 0), default=-1)
            if sep < 0:
                continue
            key, value = line[:sep].strip(), line[sep + 1:].strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                value = value[1:-1]
            if key and key not in os.environ:
                os.environ[key] = value


def index_exists(silo: str) -> bool:
    path = os.path.join(HERE, "data", silo, "index")
    return os.path.isdir(path) and bool(os.listdir(path))


def port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


class SiloProcess:
    def __init__(self, entry: dict, host: str):
        self.name = entry["name"]
        self.port = entry["port"]
        self.host = entry.get("host", host)
        self.entry = entry
        self.proc: subprocess.Popen | None = None
        self.started_at = 0.0
        self.backoff = 2
        self.restart_at: float | None = None

    def command(self) -> list[str]:
        cmd = [sys.executable, "-u", os.path.join(HERE, "silo_server.py"),
               "--silo", self.name, "--host", self.host, "--port", str(self.port)]
        if self.entry.get("description"):
            cmd += ["--description", self.entry["description"]]
        llm = self.entry.get("llm") or {}
        for key, flag in (("provider", "--provider"), ("model", "--model"), ("base_url", "--base-url")):
            if llm.get(key):
                cmd += [flag, str(llm[key])]
        return cmd

    def start(self):
        env = dict(os.environ, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false",
                   ANONYMIZED_TELEMETRY="False")
        env.update({k: str(v) for k, v in (self.entry.get("env") or {}).items()})
        self.proc = subprocess.Popen(
            self.command(), cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, text=True, bufsize=1,
            start_new_session=True,  # Ctrl+C reaches us only; we stop the children in order
        )
        self.started_at = time.monotonic()
        self.restart_at = None
        threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()

    def _pump(self, proc):
        os.makedirs(LOG_DIR, exist_ok=True)
        with open(os.path.join(LOG_DIR, f"{self.name}.log"), "a", encoding="utf-8") as log:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                say(f"[{self.name}] {line.rstrip()}")

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self):
        if self.alive():
            self.proc.terminate()


def build_missing(names):
    for name in names:
        if index_exists(name):
            continue
        say(f"Building the index for '{name}' (none exists yet)...")
        result = subprocess.run([sys.executable, os.path.join(HERE, "build_index.py"), "--silo", name], cwd=HERE)
        if result.returncode != 0:
            say(f"Building '{name}' failed (exit {result.returncode}); its server will report not-ready.")


def show_status(client: SiloClient, names):
    for name in names:
        try:
            h = client.health(name)
            state = "ready" if h.get("ready") else "up, but its index isn't built"
        except SiloError:
            state = "down"
        print(f"{name:<14} {client.url(name):<24} {state}")


def wait_until_up(client: SiloClient, procs, deadline: float):
    pending = {p.name for p in procs}
    while pending and time.monotonic() < deadline:
        for p in procs:
            if p.name not in pending:
                continue
            if not p.alive():
                pending.discard(p.name)
                continue
            try:
                h = client.health(p.name, timeout=1)
                say(f"==> '{p.name}' is up at {client.url(p.name)}"
                    + ("" if h.get("ready") else " (index not built - run build_index.py)"))
                pending.discard(p.name)
            except SiloError:
                pass
        time.sleep(0.5)
    for name in pending:
        say(f"==> '{name}' did not answer within {STARTUP_TIMEOUT}s; see logs/{name}.log")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--registry", default=DEFAULT_REGISTRY, help="Path to silos.json")
    parser.add_argument("--only", action="append", metavar="SILO", help="Start only this silo (repeatable)")
    parser.add_argument("--build-missing", action="store_true", help="Build any missing silo index before starting")
    parser.add_argument("--status", action="store_true", help="Report which silos are up and exit")
    args = parser.parse_args()

    load_dotenv(os.path.join(HERE, ".env"))
    try:
        registry = load_registry(args.registry)
    except (OSError, ValueError) as e:
        sys.exit(f"Can't read {args.registry}: {e}")
    client = SiloClient(args.registry)

    entries = registry["silos"]
    if args.only:
        unknown = set(args.only) - {e["name"] for e in entries}
        if unknown:
            sys.exit(f"Not in {args.registry}: {', '.join(sorted(unknown))}")
        entries = [e for e in entries if e["name"] in args.only]

    if args.status:
        show_status(client, [e["name"] for e in entries])
        return

    host = registry["host"]
    busy = [f"{e['name']} ({e.get('host', host)}:{e['port']})" for e in entries
            if port_in_use(e.get("host", host), e["port"])]
    if busy:
        sys.exit("These ports are already in use - is another run_silos.py (or the old containers) "
                 "still running?\n  " + "\n  ".join(busy))

    if args.build_missing:
        build_missing([e["name"] for e in entries])

    procs = [SiloProcess(e, host) for e in entries]
    stopping = threading.Event()

    def on_signal(signum, frame):
        stopping.set()

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    for p in procs:
        say(f"Starting '{p.name}' on {p.host}:{p.port}")
        p.start()
    threading.Thread(target=wait_until_up, args=(client, procs, time.monotonic() + STARTUP_TIMEOUT),
                     daemon=True).start()

    # Supervise: restart anything that exits, backing off if it keeps failing.
    while not stopping.is_set():
        now = time.monotonic()
        for p in procs:
            if p.alive():
                continue
            if p.restart_at is None:
                code = p.proc.returncode if p.proc else None
                if now - p.started_at >= STABLE_AFTER:
                    p.backoff = 2
                say(f"==> '{p.name}' exited (code {code}); restarting in {p.backoff}s")
                p.restart_at = now + p.backoff
                p.backoff = min(p.backoff * 2, MAX_BACKOFF)
            elif now >= p.restart_at:
                p.start()
        stopping.wait(1)

    say("Stopping silo servers...")
    for p in procs:
        p.stop()
    deadline = time.monotonic() + 15
    for p in procs:
        if p.proc is None:
            continue
        try:
            p.proc.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            p.proc.kill()
    say("All stopped.")


if __name__ == "__main__":
    main()
