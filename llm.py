"""
Which model answers the questions, and where it's reached.

Four kinds of endpoint are supported:

    anthropic  - Claude via the Anthropic API (the default). Needs ANTHROPIC_API_KEY.
    ollama     - a local (or remote) Ollama server, via its native /api/chat.
                 Default address http://localhost:11434, no key needed.
    openai     - anything that speaks the OpenAI chat-completions API: OpenAI
                 itself, LM Studio, vLLM, llama.cpp's server, LiteLLM, OpenRouter...
                 Set the base URL to the part before /chat/completions
                 (e.g. http://localhost:1234/v1).
    bedrock    - Amazon Bedrock's Converse API, through boto3. Works with real
                 AWS, or with LocalStack (which can pass the calls on to Ollama).
                 The endpoint is boto3's own: AWS_ENDPOINT_URL (set for you
                 inside LocalStack's Lambdas), or LLM_BASE_URL if set.

Settings come from command-line options (--provider / --model / --base-url on
ask.py and web.py) or, if those aren't given, these environment variables:

    LLM_PROVIDER   anthropic | ollama | openai | bedrock (default: anthropic)
    LLM_MODEL      model name                           (default depends on provider)
    LLM_BASE_URL   endpoint address                     (default depends on provider)
    LLM_API_KEY    key for openai-compatible endpoints  (falls back to OPENAI_API_KEY)
    OLLAMA_NUM_CTX context window to ask Ollama for     (default: 8192)
"""
import argparse
import os
from dataclasses import dataclass

import requests

PROVIDERS = ("anthropic", "ollama", "openai", "bedrock")

DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-5",
    "ollama": "llama3.1",
    "openai": "gpt-4o-mini",
    # A real Bedrock model ID. With LocalStack, use "ollama.<ollama model>" instead.
    "bedrock": "amazon.nova-lite-v1:0",
}
DEFAULT_BASE_URLS = {
    "anthropic": None,  # the Anthropic SDK's own default (or ANTHROPIC_BASE_URL)
    "ollama": "http://localhost:11434",
    "openai": "https://api.openai.com/v1",
    "bedrock": None,  # boto3's default (or AWS_ENDPOINT_URL)
}

MAX_TOKENS = 1024
REQUEST_TIMEOUT = 300  # seconds - local models on a laptop can be slow
# Ollama's default context window is small (2-4k tokens depending on version)
# and it silently drops the start of the prompt when it overflows - which is
# where the retrieved excerpts are. 6 excerpts of ~1200 chars fit easily in 8k.
DEFAULT_OLLAMA_NUM_CTX = 8192


class LLMError(Exception):
    """The model endpoint couldn't be reached or returned an error, with a readable message."""


@dataclass
class LLMConfig:
    provider: str
    model: str
    base_url: str | None
    api_key: str | None

    @property
    def label(self) -> str:
        """Short human-readable description, e.g. 'llama3.1 via Ollama (http://localhost:11434)'."""
        if self.provider == "anthropic":
            return self.model if not self.base_url else f"{self.model} ({self.base_url})"
        if self.provider == "bedrock":
            endpoint = self.base_url or os.environ.get("AWS_ENDPOINT_URL")
            return f"{self.model} via Bedrock" + (f" ({endpoint})" if endpoint else "")
        name = {"ollama": "Ollama", "openai": "an OpenAI-compatible endpoint"}[self.provider]
        return f"{self.model} via {name} ({self.base_url})"

    def check(self) -> None:
        """Raise LLMError if a required setting (an API key) is missing."""
        if self.provider == "anthropic" and not os.environ.get("ANTHROPIC_API_KEY"):
            raise LLMError(
                "Set the ANTHROPIC_API_KEY environment variable to your Anthropic API key, "
                "or use another endpoint (e.g. --provider ollama)."
            )
        if self.provider == "openai" and not self.api_key and "api.openai.com" in (self.base_url or ""):
            raise LLMError("Set LLM_API_KEY (or OPENAI_API_KEY) to use the OpenAI API.")


def add_llm_arguments(parser: argparse.ArgumentParser) -> None:
    """Add --provider / --model / --base-url to a script's argument parser."""
    group = parser.add_argument_group("model endpoint (defaults come from LLM_* environment variables)")
    group.add_argument("--provider", choices=PROVIDERS, default=None,
                       help="anthropic (default), ollama, openai (any OpenAI-compatible server) or bedrock")
    group.add_argument("--model", default=None, metavar="NAME",
                       help="Model name, e.g. claude-sonnet-5 or llama3.1")
    group.add_argument("--base-url", default=None, metavar="URL",
                       help="Endpoint address, e.g. http://localhost:11434 for Ollama")


def resolve_config(provider: str | None = None, model: str | None = None,
                   base_url: str | None = None) -> LLMConfig:
    """Combine explicit settings, LLM_* environment variables and per-provider defaults."""
    provider = (provider or os.environ.get("LLM_PROVIDER") or "anthropic").strip().lower()
    if provider not in PROVIDERS:
        raise LLMError(f"Unknown LLM provider {provider!r}: use one of {', '.join(PROVIDERS)}.")
    model = model or os.environ.get("LLM_MODEL") or DEFAULT_MODELS[provider]
    base_url = base_url or os.environ.get("LLM_BASE_URL")
    if not base_url and provider == "ollama" and os.environ.get("OLLAMA_HOST"):
        # Respect Ollama's own variable too, if that's what's set
        host = os.environ["OLLAMA_HOST"]
        base_url = host if host.startswith("http") else f"http://{host}"
    base_url = base_url or DEFAULT_BASE_URLS[provider]
    if base_url:
        base_url = base_url.rstrip("/")
    api_key = None
    if provider == "openai":
        api_key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    elif provider == "ollama":
        api_key = os.environ.get("LLM_API_KEY")  # only if it's behind an authenticating proxy
    return LLMConfig(provider=provider, model=model, base_url=base_url, api_key=api_key)


class LLMClient:
    """Sends one system prompt + user message to the configured endpoint and returns the reply text."""

    def __init__(self, config: LLMConfig):
        self.config = config
        self._anthropic = None
        self._bedrock = None
        self._session = requests.Session()

    def complete(self, system: str, user: str) -> str:
        if self.config.provider == "anthropic":
            return self._complete_anthropic(system, user)
        if self.config.provider == "ollama":
            return self._complete_ollama(system, user)
        if self.config.provider == "bedrock":
            return self._complete_bedrock(system, user)
        return self._complete_openai(system, user)

    # --- Anthropic -------------------------------------------------------

    def _complete_anthropic(self, system: str, user: str) -> str:
        if self._anthropic is None:
            from anthropic import Anthropic
            kwargs = {"base_url": self.config.base_url} if self.config.base_url else {}
            self._anthropic = Anthropic(**kwargs)
        message = self._anthropic.messages.create(
            model=self.config.model,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(block.text for block in message.content if block.type == "text")

    # --- Ollama (native API) ---------------------------------------------

    def _complete_ollama(self, system: str, user: str) -> str:
        num_ctx = int(os.environ.get("OLLAMA_NUM_CTX", DEFAULT_OLLAMA_NUM_CTX))
        data = self._post(
            "/api/chat",
            {
                "model": self.config.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "stream": False,
                "options": {"num_ctx": num_ctx, "num_predict": MAX_TOKENS},
            },
        )
        try:
            return data["message"]["content"]
        except (KeyError, TypeError):
            raise LLMError(f"Unexpected reply from Ollama at {self.config.base_url}: {str(data)[:300]}")

    # --- OpenAI-compatible -----------------------------------------------

    def _complete_openai(self, system: str, user: str) -> str:
        data = self._post(
            "/chat/completions",
            {
                "model": self.config.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "max_tokens": MAX_TOKENS,
            },
        )
        try:
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise LLMError(f"Unexpected reply from {self.config.base_url}: {str(data)[:300]}")

    # --- Amazon Bedrock (Converse API) -----------------------------------

    def _complete_bedrock(self, system: str, user: str) -> str:
        try:
            import boto3
            from botocore.config import Config
            from botocore.exceptions import BotoCoreError, ClientError
        except ImportError:
            raise LLMError("The bedrock provider needs boto3: run 'uv sync' (or 'pip install boto3').")
        if self._bedrock is None:
            region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1"
            kwargs = {"endpoint_url": self.config.base_url} if self.config.base_url else {}
            self._bedrock = boto3.client(
                "bedrock-runtime", region_name=region,
                config=Config(read_timeout=REQUEST_TIMEOUT, connect_timeout=10, retries={"max_attempts": 2}),
                **kwargs,
            )
        try:
            reply = self._bedrock.converse(
                modelId=self.config.model,
                system=[{"text": system}],
                messages=[{"role": "user", "content": [{"text": user}]}],
                inferenceConfig={"maxTokens": MAX_TOKENS},
            )
        except ClientError as e:
            err = e.response.get("Error", {})
            raise LLMError(f"Bedrock refused the request for model '{self.config.model}': "
                           f"{err.get('Code', 'error')}: {err.get('Message', e)}")
        except BotoCoreError as e:  # no credentials, endpoint unreachable, timeout...
            raise LLMError(f"Couldn't call Bedrock ({self.config.label}): {e}")
        try:
            blocks = reply["output"]["message"]["content"]
        except (KeyError, TypeError):
            raise LLMError(f"Unexpected reply from Bedrock: {str(reply)[:300]}")
        return "".join(b.get("text", "") for b in blocks)

    # --- shared HTTP -----------------------------------------------------

    def _post(self, path: str, payload: dict) -> dict:
        url = f"{self.config.base_url}{path}"
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        try:
            response = self._session.post(url, json=payload, headers=headers, timeout=REQUEST_TIMEOUT)
        except requests.ConnectionError:
            hint = ""
            if self.config.provider == "ollama":
                hint = (" Is Ollama running ('ollama serve', or open the Ollama app)? If this runs in Docker, "
                        "use --base-url http://host.docker.internal:11434.")
            raise LLMError(f"Couldn't connect to {self.config.base_url}.{hint}")
        except requests.Timeout:
            raise LLMError(f"{self.config.base_url} didn't answer within {REQUEST_TIMEOUT} seconds.")

        if response.status_code >= 400:
            detail = _error_detail(response)
            if self.config.provider == "ollama" and response.status_code == 404 and "not found" in detail.lower():
                raise LLMError(f"Ollama doesn't have the model '{self.config.model}'. "
                               f"Download it with 'ollama pull {self.config.model}'. ({detail})")
            raise LLMError(f"{url} returned HTTP {response.status_code}: {detail}")
        try:
            return response.json()
        except ValueError:
            raise LLMError(f"{url} didn't return JSON: {response.text[:300]}")


def _error_detail(response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:300] or response.reason
    err = body.get("error", body) if isinstance(body, dict) else body
    if isinstance(err, dict):
        err = err.get("message", err)
    return str(err)[:300]
