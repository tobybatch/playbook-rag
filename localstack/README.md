# The silos and orchestrator as Lambda functions, in LocalStack

This runs the same silo and orchestrator code as `run_silos.py` and
`orchestrator.py`, but as AWS Lambda functions inside
[LocalStack](https://localstack.cloud). The model calls go to LocalStack's
emulated **Amazon Bedrock**, which passes them on to the **Ollama on your
machine**. Terraform creates everything.

The standalone scripts are unchanged and still work as before. Nothing here
is needed to use them.

```
 browser ──► orchestrator function (function URL)
                │  routes the question:  Bedrock Converse ──► LocalStack Bedrock ──► your Ollama
                │
                └─ lambda:Invoke ──► silo function (one per silo in silos.json)
                                        │  index copied from S3 to /tmp on a cold start
                                        │  question embedded with ONNX all-MiniLM-L6-v2
                                        └─ answers:  Bedrock Converse ──► … ──► your Ollama
```

## What you need

- Docker (Docker Desktop, OrbStack or Colima)
- [Terraform](https://developer.hashicorp.com/terraform/install) 1.6 or later
- `uv`, as for the rest of the project
- A LocalStack account and auth token (<https://app.localstack.cloud>). Since
  March 2026 every LocalStack image needs one.
- **Bedrock needs a LocalStack plan that includes it** (the Ultimate plan at
  the time of writing). On a plan without Bedrock, set `llm_provider = "ollama"`
  (see [Without Bedrock](#without-bedrock)) and the functions call Ollama directly;
  everything else is the same.
- Ollama running with the model pulled, and the silo indexes built
  (`uv run build_index.py --silo ...`), as for the standalone version.

Ollama's OpenAI-compatible API, which LocalStack's Bedrock uses, can't be told
the context window per request the way `llm.py` tells the native API. Its
default can be smaller than the prompt (six excerpts plus the question). Start
Ollama with a bigger window:

```bash
OLLAMA_CONTEXT_LENGTH=8192 ollama serve      # or set it in the Ollama app's settings
```

## Run it

From the project folder:

```bash
export LOCALSTACK_AUTH_TOKEN=...             # your LocalStack auth token
make -C localstack up                        # start LocalStack in Docker
make -C localstack deploy                    # build the zips, then terraform apply
make -C localstack urls                      # show the URLs
```

Open `orchestrator_url` in a browser for the same page as `orchestrator.py`.
From a terminal:

```bash
make -C localstack ask Q="How do I make bronze?"

# or the JSON API directly
curl -X POST "$(terraform -chdir=localstack/terraform output -raw orchestrator_url)api/ask" \
  -H 'Content-Type: application/json' -d '{"question": "How do I make bronze?", "silo": "auto"}'
```

The first question after a deploy is slow. Each silo function copies its
index from S3 and loads the embedding model when it starts. After that they
stay warm for 30 minutes.

The existing tools work against the silo functions too. Terraform writes a
`silos.json` that lists their URLs:

```bash
uv run silo_client.py --registry build/lambda/silos.localstack.json
uv run silo_client.py --registry build/lambda/silos.localstack.json valheim "How do I make bronze?"
uv run orchestrator.py --registry build/lambda/silos.localstack.json   # local page, Lambda silos (once warm)
```

### After changing things

| You changed | Run |
|---|---|
| Code (`*.py`, `lambdas/`, the template) | `make -C localstack deploy` |
| A silo's index (`build_index.py`) | `make -C localstack deploy`: the new index is uploaded, and the function starts fresh instances that copy it |
| `silos.json` (add a silo, change a description) | `make -C localstack deploy` |
| The model | `model` in `terraform/terraform.tfvars`, then `make -C localstack deploy` |

`make -C localstack down` stops LocalStack and deletes the Terraform state with
it, because LocalStack keeps nothing between runs. Next time, run
`up` and `deploy` again.

## Settings

Copy `terraform/terraform.tfvars.example` to `terraform/terraform.tfvars`:

| Variable | Default | |
|---|---|---|
| `model` | `qwen2.5:14b` | Ollama model for answering and routing, with its tag as `ollama list` shows it |
| `llm_provider` | `bedrock` | `bedrock`: through LocalStack's Bedrock. `ollama`: straight to Ollama |
| `ollama_url` | `http://host.docker.internal:11434` | Ollama as the function containers see it (only for `llm_provider = "ollama"`) |
| `silo_token` | none | Bearer token the silo functions require, like `SILO_TOKEN` |
| `silo_memory_mb` | 2048 | Memory per silo function |
| `silo_timeout` / `orchestrator_timeout` | 300 / 600 | Seconds |

For LocalStack's Bedrock, the functions ask for the model `ollama.<model>`.
LocalStack drops the `ollama.` and asks Ollama for the rest, which must match
a name in `ollama list` exactly, tag included. If Ollama isn't at
`http://host.docker.internal:11434` from Docker, set `OLLAMA_URL` before
`make up`.

### Without Bedrock

```hcl
# terraform/terraform.tfvars
llm_provider = "ollama"
```

The functions then use `llm.py`'s Ollama client, as the standalone servers
do. Only Lambda, S3 and IAM are used, and those are in every LocalStack plan.

## How it's put together

- `lambdas/silo_lambda.py` runs `silo_server.py`'s Flask app inside Lambda,
  so `/health`, `/info`, `/search` and `/ask` behave as they do locally.
  Terraform creates one function per silo in `silos.json`, all from the same
  zip, told apart by `SILO_NAME`.
- `lambdas/orchestrator_lambda.py` runs `orchestrator.py`'s Flask app.
  `lambdas/lambda_silos.py` replaces `SiloClient`, invoking the silo
  functions instead of calling local ports, so the routing code is the same.
- `lambdas/wsgi_adapter.py` turns function URL events into WSGI requests.
- `llm.py` has a `bedrock` provider (the Converse API through boto3). You can
  use it standalone too, against LocalStack (`AWS_ENDPOINT_URL=http://localhost:4566`)
  or real Bedrock.
- **No PyTorch in the functions.** It would make the zip several GB. The silo
  functions embed questions with Chroma's ONNX export of the same
  all-MiniLM-L6-v2 model (`lambdas/onnx_embedder.py`). `build_lambdas.py`
  checks the ONNX vectors against the stored vectors of one of your indexes,
  and stops if they don't match.
- `localstack/build_lambdas.py` builds the zips from Linux wheels for your
  machine's CPU type (arm64 on Apple silicon), pinned to `uv.lock`, so no Docker
  build is needed. Terraform reads the architecture from `build/lambda/manifest.json`.
- Indexes go to `s3://playbook-rag-artifacts/indexes/<silo>/`. A hash of each
  index is part of its function's settings, so a rebuilt index gives new
  instances that copy it.

## Limits

- The silo zip is about 330 MB unzipped. That's over real AWS Lambda's 250 MB
  limit, so `compose.yaml` raises LocalStack's limit. To deploy to real AWS
  you'd package the silo function as a container image instead.
- The function URLs need no sign-in (`authorization_type = "NONE"`), like the
  local servers. LocalStack only listens on 127.0.0.1, but don't apply this
  as-is to a real AWS account.
- LocalStack's Bedrock doesn't stream, so neither does this (nor does the
  standalone version).
