# Playbook RAG

A personal question-answering tool over dxw's Playbook (playbook.dxw.com), using
retrieval-augmented generation (RAG): your questions are answered by Claude,
grounded only in the actual Playbook content, with sources cited.

Nothing here fine-tunes or trains a model. It works by:
1. Crawling the Playbook and saving each page as text (`crawler.py`)
2. Splitting that text into chunks and embedding them into a local vector
   database (`build_index.py`)
3. At question time, finding the most relevant chunks and handing them to
   a language model to answer from (`ask.py`) - Claude by default, or a
   local model through Ollama (see [Choosing the model endpoint](#choosing-the-model-endpoint))

Because it's just retrieval + an existing model, re-running steps 1-2
whenever the Playbook changes keeps it current - no retraining involved.

## Information silos

You can keep separate bodies of knowledge apart in named **silos** - for
example `dxw-playbook`, `client-docs` and `policies`. Each silo has its own
crawled pages and its own Chroma database, and `ask.py` only ever searches
the one silo you point it at, so answers never mix sources between silos.

Every script takes `--silo NAME` (or `-s NAME`). Names can use letters,
digits, `-` and `_`. If you leave it out, the `_default` silo is used.

```
data/<silo>/raw/     - pages saved by crawler.py / pdf_crawler.py
data/<silo>/index/   - that silo's Chroma database, built by build_index.py
```

## A note on where this was built

This project was built and tested inside a sandboxed cloud environment
that blocks outbound requests to arbitrary websites (including
playbook.dxw.com itself, and the Hugging Face model hub used to download
the embedding model). Every piece of code was tested as far as that
allowed:

- `build_index.py`'s chunking logic was run against 6 real pages pulled
  from the live Playbook
- The vector storage/retrieval wiring was verified end-to-end
- `crawler.py`'s HTML parsing/link-discovery was verified against a
  synthetic test page
- `ask.py`'s retrieval + prompt-building + Claude API call was verified
  end-to-end with a mocked Claude client

What could **not** be run inside that sandbox: an actual live crawl of
playbook.dxw.com (155+ pages), and downloading the real embedding model
from Hugging Face. Both are ordinary outbound HTTPS requests that will
work fine on a normal machine (your laptop, most work machines, etc) -
run the three commands below there to build the complete, real thing.

## Setup

You'll need [uv](https://docs.astral.sh/uv/) and either an Anthropic API key
(from [console.anthropic.com](https://console.anthropic.com)) or a local
[Ollama](https://ollama.com) install.

```bash
cd playbook-rag
uv sync                        # creates .venv and installs locked dependencies

export ANTHROPIC_API_KEY=sk-ant-...   # on Windows: set ANTHROPIC_API_KEY=sk-ant-...
                                      # (not needed if you use Ollama - see below)
```

## Choosing the model endpoint

Retrieval always runs locally. The step that writes the answer can go to
any of four kinds of endpoint:

| `--provider` | What it talks to | Default model | Default address |
|---|---|---|---|
| `anthropic` (default) | Claude via the Anthropic API (needs `ANTHROPIC_API_KEY`) | `claude-sonnet-5` | Anthropic's API |
| `ollama` | A local or remote [Ollama](https://ollama.com) server | `llama3.1` | `http://localhost:11434` |
| `openai` | Anything OpenAI-compatible: OpenAI, LM Studio, vLLM, llama.cpp, LiteLLM, OpenRouter... | `gpt-4o-mini` | `https://api.openai.com/v1` |
| `bedrock` | Amazon Bedrock's Converse API, real or LocalStack's (see [Running in LocalStack](#running-in-localstack-lambda--bedrock)) | `amazon.nova-lite-v1:0` | boto3's default, or `AWS_ENDPOINT_URL` |

`ask.py` and `web.py` both take `--provider`, `--model` and `--base-url`.
Instead of the options you can set environment variables, which is handier for
Docker: `LLM_PROVIDER`, `LLM_MODEL`, `LLM_BASE_URL`, and `LLM_API_KEY` (for
OpenAI-compatible servers; `OPENAI_API_KEY` works too).

### Using Ollama

```bash
ollama pull llama3.1          # or qwen3, mistral, gemma3... (any chat model you like)
uv run ask.py --silo dxw-playbook --provider ollama --model llama3.1 "How much holiday do I get?"
uv run web.py --provider ollama --model llama3.1

# or set it once for your shell:
export LLM_PROVIDER=ollama LLM_MODEL=llama3.1
uv run ask.py --silo dxw-playbook
```

Ollama on another machine: add `--base-url http://that-machine:11434` (or set
`OLLAMA_HOST`). The prompt asks Ollama for an 8k-token context window, because
its smaller default can silently cut off the retrieved excerpts; change it with
`OLLAMA_NUM_CTX` if your model or memory needs something different. Small local
models follow the "answer only from the excerpts" instruction less reliably
than Claude does, so expect answers of more uneven quality.

### Other OpenAI-compatible servers

```bash
# LM Studio
uv run ask.py --provider openai --base-url http://localhost:1234/v1 --model <loaded-model-name>
# OpenAI itself
LLM_API_KEY=sk-... uv run ask.py --provider openai --model gpt-4o-mini
```

## Usage

Run these in order. Each one can be re-run any time the Playbook changes.

```bash
# 1. Crawl the whole site into a silo (takes a few minutes; add --max-pages 10 to test quickly first)
uv run crawler.py --silo dxw-playbook
#    optional: --base-url <url> to crawl another site, --xpath "<expr>" to only
#    save text from the matching part of each page (e.g. --xpath "//main")

# 1a. (optional) Download a MediaWiki wiki (any Fandom wiki, for example) - use
#     this instead of crawler.py for wikis; it goes through the wiki's official API
uv run wiki_crawler.py https://subnautica.fandom.com --silo subnautica
#    optional: --max-pages 20 for a quick test, --clean to drop previously downloaded
#    wiki pages, or pass the full api.php address for non-English wikis
#    (e.g. https://subnautica.fandom.com/de/api.php)

# 1b. (optional) Add a folder of PDFs - to the same silo, or a different one
uv run pdf_crawler.py path/to/pdfs --silo dxw-playbook
#    optional: --recursive for subfolders, --clean to drop previously added PDFs,
#    --url-prefix <url> to cite them as hosted URLs instead of local file paths

# 2. Chunk and embed everything into a local vector database
#    (first run downloads a small embedding model, ~90MB)
uv run build_index.py --silo dxw-playbook

# 3. Ask questions
uv run ask.py --silo dxw-playbook "How much holiday do I get?"

# or run it as an interactive chat:
uv run ask.py --silo dxw-playbook

# see which silos exist:
uv run ask.py --list-silos

# 4. (optional) Use the web interface instead of the command line
uv run web.py                  # then open http://127.0.0.1:5000
#    optional: --port 8080, --silo dxw-playbook to pre-select a silo,
#    --host 0.0.0.0 to reach it from other machines (there's no login, so take care)
```

The web page lets you pick any indexed silo from a dropdown, ask a question,
and see the model's answer along with the excerpts it was answered from.

Leave out `--silo` on every step to use the `_default` silo instead.


## Running the silos as separate servers (for an orchestrator)

Each silo can run as its own small server, so that a program (later, an
orchestrator model that picks a silo for each question) can query it over
HTTP. These are plain local processes, not containers: on a Mac the
embedding model can then use the GPU (Metal), with no Linux VM in the way.

`silos.json` is the registry. It gives each silo's name, its port and a
one-line description of what it covers, which the orchestrator can use to
choose a silo:

| Silo | Port |
|---|---|
| subnautica | 8101 |
| astrobot | 8102 |
| valheim | 8103 |

```bash
uv run run_silos.py --build-missing   # build any missing index, then start all three
uv run run_silos.py --status          # from another terminal: which are up
```

`run_silos.py` starts one `silo_server.py` per silo, restarts any that
crash, and stops them all on Ctrl+C. Output goes to `logs/<silo>.log` and to
the terminal. The servers listen on 127.0.0.1 only and have no web page.
Model settings come from the environment or `.env`, as for `ask.py`. A silo
entry in `silos.json` can override them with
`"llm": {"provider": "...", "model": "...", "base_url": "..."}`.

Each server answers JSON:

| Request | Returns |
|---|---|
| `GET /health` | `{"status": "ok", "silo": ..., "ready": true}` |
| `GET /info` | name, description, model, chunk count |
| `POST /search` `{"question": "...", "top_k": 6}` | the retrieved excerpts only |
| `POST /ask` `{"question": "...", "top_k": 6}` | `answer`, `sources`, `hits`, `timings` |

If `SILO_TOKEN` is set in the environment, every request except `/health`
needs `Authorization: Bearer <token>`.

`silo_client.py` uses only the standard library. An orchestrator can import
it, and you can run it from a terminal to test:

```bash
uv run silo_client.py                                   # list silos and whether each is up
uv run silo_client.py valheim "How do I make bronze?"
uv run silo_client.py --search valheim "bronze"         # excerpts only, no model call
```

```python
from silo_client import SiloClient
silos = SiloClient()
silos.catalog()          # [{"name", "description", "url"}, ...]
silos.ask("valheim", "How do I make bronze?")["answer"]
```

Rebuilding a silo's index with `build_index.py` while its server is running
is fine: the server picks up the new index on its next request.

### The orchestrator (web interface)

`orchestrator.py` is a web page in front of the silo servers. You ask a
question. A model reads the silo descriptions in `silos.json`, picks the
silo most likely to cover it (or none), and that silo answers. The page shows
which silo was chosen and why, the answer, its sources and excerpts, and how
long each step took. The drop-down lets you skip the routing and choose a
silo yourself.

```bash
uv run run_silos.py          # terminal 1: the three silo servers
uv run orchestrator.py       # terminal 2: then open http://127.0.0.1:8100
```

The routing model comes from the same `LLM_*` settings and `.env` as the
silos (or `--provider` / `--model`), so one Ollama model does both jobs and
stays loaded. The router only sees the descriptions, so make them specific.
Programs can use `POST /api/ask` with
`{"question": "...", "silo": "auto"}` and get the same result as JSON.

## Running in LocalStack (Lambda + Bedrock)

The silos and the orchestrator can also run as AWS Lambda functions in
[LocalStack](https://localstack.cloud), with LocalStack's Bedrock passing the
model calls on to your local Ollama. Terraform sets it all up:

```bash
export LOCALSTACK_AUTH_TOKEN=...
make -C localstack up        # LocalStack in Docker
make -C localstack deploy    # package the functions, terraform apply
make -C localstack urls      # the orchestrator page's URL
```

See [localstack/README.md](localstack/README.md) for what you need (Bedrock is
on LocalStack's Ultimate plan, with a fallback for other plans), the settings
and how it fits together. The standalone scripts above don't depend on any of it.

## Running in Docker

The image runs the web interface on port 5000. Crawls and index builds are
run inside the running container with `docker exec`. Everything they produce
goes to `/app/data`, so mount that folder to keep it between containers.

```bash
docker build -t playbook-rag .

docker run -d --name playbook-rag -p 5000:5000 \
  -e ANTHROPIC_API_KEY \
  -v "$PWD/data:/app/data" \
  -v "$PWD/pdfs:/pdfs:ro" \
  playbook-rag
#  then open http://localhost:5000
#  extra arguments go to web.py, e.g. add "--silo dxw-playbook" at the end
```

Or use `docker compose up -d --build`, which does the same thing (see `compose.yaml`).

To answer with Ollama running on your machine (not in the container), point
the container at the host. Inside a container `localhost` means the container
itself:

```bash
docker run -d --name playbook-rag -p 127.0.0.1:5000:5000 \
  --add-host host.docker.internal:host-gateway \
  -e LLM_PROVIDER=ollama -e LLM_MODEL=llama3.1 \
  -e LLM_BASE_URL=http://host.docker.internal:11434 \
  -v "$PWD/data:/app/data" playbook-rag

# with compose, the host's Ollama is already wired up:
LLM_PROVIDER=ollama LLM_MODEL=llama3.1 docker compose up -d --build
```

On Linux, Ollama listens only on 127.0.0.1 by default, so the container can't
reach it until you start it with `OLLAMA_HOST=0.0.0.0 ollama serve`. Docker
Desktop on a Mac doesn't need this.

Then run the crawlers and indexer in that container:

```bash
docker exec playbook-rag python crawler.py --silo dxw-playbook
docker exec subnautica-rag python wiki_crawler.py https://subnautica.fandom.com --silo subnautica
docker exec playbook-rag python pdf_crawler.py /pdfs --silo dxw-playbook   # PDFs from the ./pdfs mount
docker exec playbook-rag python build_index.py --silo dxw-playbook

docker exec playbook-rag python ask.py --list-silos
docker exec -it playbook-rag python ask.py --silo dxw-playbook   # interactive chat
```

You don't need to restart the container after a rebuild. The web interface
picks up a rebuilt index with the next question (while a build is running,
answers come from whatever has been indexed so far).

Notes:

- The image uses the CPU-only build of PyTorch, and the embedding model is
  already in the image, so nothing is downloaded when the container runs
  apart from the pages you crawl.
- It runs as a non-root user (uid 1000). On a Linux host, the `data/`
  folder you mount must be writable by that uid
  (`sudo chown -R 1000 data`). Docker Desktop on a Mac handles this for you.
- The web interface has no login, and the image publishes it on every
  interface of the container. Keep the port on your own machine
  (`-p 127.0.0.1:5000:5000`) unless it's behind something that adds
  authentication.

## How it works, in more detail

- **Chunking** (`build_index.py`): each page is split on markdown-style
  headings, and any section still too long is further split by paragraph,
  with a little overlap so context isn't lost across a chunk boundary.
- **Embeddings**: chunks are embedded locally using the free
  `all-MiniLM-L6-v2` model via `sentence-transformers` - no API key or
  per-query cost for this part.
- **Vector store**: embeddings are stored in [Chroma](https://www.trychroma.com/),
  a lightweight local vector database - just a folder on disk
  (`data/<silo>/index/`, one per silo), no server to run.
- **Retrieval + generation** (`ask.py`): your question is embedded the
  same way, the 6 most similar chunks are pulled from Chroma, and those
  chunks plus your question are sent to the model (Claude `claude-sonnet-5`
  by default, or whatever endpoint you chose, via `llm.py`) with
  instructions to answer only from the provided excerpts and cite sources.

## Tuning

A few things worth adjusting if answers feel off, in `build_index.py` /
`ask.py`:

- `MAX_CHUNK_CHARS` / `CHUNK_OVERLAP_CHARS` - chunk size and overlap
- `TOP_K` in `ask.py` - how many chunks get pulled per question
- `--model` / `LLM_MODEL` - swap for a different model (defaults per
  provider are in `DEFAULT_MODELS` in `llm.py`)

## Files

```
silos.py           - shared silo naming/paths (--silo option, data/<silo>/...)
crawler.py         - crawls a site (default playbook.dxw.com) -> data/<silo>/raw/*.json
wiki_crawler.py    - downloads a MediaWiki/Fandom wiki via its API -> data/<silo>/raw/wiki-*.json
pdf_crawler.py     - extracts text from a folder of PDFs -> data/<silo>/raw/pdf-*.json
build_index.py     - chunks + embeds data/<silo>/raw/ -> data/<silo>/index/ (Chroma DB)
llm.py             - model endpoints (Anthropic, Ollama, OpenAI-compatible) and their settings
ask.py             - retrieval + Q&A over one silo
web.py             - Flask web interface over the same retrieval + Q&A
silo_server.py     - JSON API serving one silo (for an orchestrator)
run_silos.py       - starts and supervises one silo_server.py per silo in silos.json
silo_client.py     - stdlib client + test CLI for the silo servers
silos.json         - registry: each silo's name, port and description
orchestrator.py    - web page that routes each question to a silo (port 8100)
templates/orchestrator.html - its page
templates/         - HTML template for web.py
lambdas/           - AWS Lambda entry points for the silos and orchestrator (see localstack/)
localstack/        - LocalStack compose file, Terraform, build_lambdas.py and Makefile
Dockerfile         - container image running web.py (see "Running in Docker")
compose.yaml       - docker compose version of the same
data/<silo>/raw/   - one JSON file per crawled page (url, title, text)
data/<silo>/index/ - that silo's Chroma vector database
```

## TLDR;

```bash
uv run wiki_crawler.py https://subnautica.fandom.com --silo subnautica
uv run wiki_crawler.py https://astrosplayroom.fandom.com/wiki/Astro_Bot --silo astrobot
uv run wiki_crawler.py https://valheim.fandom.com/wiki/Valheim_Wiki --silo valheim
```

```bash
uv run build_index.py --silo subnautica
uv run build_index.py --silo astrobot
uv run build_index.py --silo valheim
```