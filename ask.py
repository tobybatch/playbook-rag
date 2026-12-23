#!/usr/bin/env python3
"""
Ask questions about one information silo (for example dxw's Playbook),
answered by a language model grounded in the content build_index.py indexed
for that silo. Only that silo's database is searched.

By default the answers come from Claude, which needs the ANTHROPIC_API_KEY
environment variable set to your Anthropic API key. To use a local Ollama
model (or any OpenAI-compatible server) instead, see llm.py, e.g.
--provider ollama --model llama3.1.

Usage:
    uv run ask.py                                                  # interactive chat over the "_default" silo
    uv run ask.py "How much holiday do I get?"                     # ask a single question and exit
    uv run ask.py --silo dxw-playbook                              # interactive chat over the "dxw-playbook" silo
    uv run ask.py --silo dxw-playbook "How much holiday do I get?"
    uv run ask.py --list-silos                                     # show which silos exist
    uv run ask.py --provider ollama --model llama3.1               # answer with a local Ollama model
"""
import argparse
import os
import sys

import chromadb

from llm import LLMClient, LLMError, add_llm_arguments, resolve_config
from silos import add_silo_argument, describe_available_silos, index_dir

COLLECTION_NAME = "documents"  # must match build_index.py
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 6

SYSTEM_PROMPT = """You are a helpful assistant answering questions about the "{silo}" knowledge base, \
using only the excerpts from it provided to you below.

Rules:
- Answer using only the information in the provided excerpts. Do not use outside knowledge.
- If the excerpts don't contain enough information to answer, say so plainly rather than guessing.
- After your answer, list the source page(s) you used as a short "Sources:" list with their URLs.
- Be concise and direct."""


class SiloNotReadyError(Exception):
    """The silo has no usable index yet (not built, or built without the expected collection)."""


def open_collection(silo: str):
    """Open a silo's Chroma collection, raising SiloNotReadyError if it hasn't been built."""
    silo_index_dir = index_dir(silo)
    if not os.path.isdir(silo_index_dir) or not os.listdir(silo_index_dir):
        raise SiloNotReadyError(
            f"No index found for silo '{silo}' at {silo_index_dir}.\n"
            f"Run 'uv run crawler.py --silo {silo}' and then 'uv run build_index.py --silo {silo}' first."
        )
    client = chromadb.PersistentClient(path=silo_index_dir)
    try:
        return client.get_collection(COLLECTION_NAME)
    except Exception:
        raise SiloNotReadyError(
            f"The index for silo '{silo}' at {silo_index_dir} has no '{COLLECTION_NAME}' collection.\n"
            f"Rebuild it with 'uv run build_index.py --silo {silo}'."
        )


def load_embedding_model():
    # Imported here so the Lambda functions, which embed with ONNX instead of
    # PyTorch, can use this module without sentence-transformers installed.
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def load_retriever(silo: str):
    try:
        collection = open_collection(silo)
    except SiloNotReadyError as e:
        sys.exit(f"{e}\n{describe_available_silos()}")
    return collection, load_embedding_model()


def retrieve(collection, model, question: str, top_k: int = TOP_K):
    query_embedding = model.encode([question], normalize_embeddings=True).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=top_k)
    hits = []
    for doc, meta, dist in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        hits.append({"text": doc, "url": meta["url"], "title": meta["title"], "distance": dist})
    return hits


def build_context_block(hits) -> str:
    parts = []
    for i, hit in enumerate(hits, 1):
        parts.append(f"[Excerpt {i} - from \"{hit['title']}\" ({hit['url']})]\n{hit['text']}")
    return "\n\n---\n\n".join(parts)


def generate_answer(client: LLMClient, hits, question: str, silo: str) -> str:
    """Ask the configured model to answer `question` using only the retrieved `hits`."""
    context = build_context_block(hits)
    return client.complete(
        system=SYSTEM_PROMPT.format(silo=silo),
        user=f"Excerpts from \"{silo}\":\n\n{context}\n\n---\n\nQuestion: {question}",
    )


def answer_question(client, collection, model, question: str, silo: str) -> str:
    hits = retrieve(collection, model, question)
    return generate_answer(client, hits, question, silo)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_silo_argument(parser)
    parser.add_argument("--list-silos", action="store_true", help="List the silos that exist and exit")
    parser.add_argument("question", nargs="*", help="Ask this one question and exit (omit for an interactive chat)")
    add_llm_arguments(parser)
    args = parser.parse_args()

    if args.list_silos:
        print(describe_available_silos())
        return

    try:
        llm_config = resolve_config(args.provider, args.model, args.base_url)
        llm_config.check()
    except LLMError as e:
        sys.exit(str(e))

    silo = args.silo
    collection, model = load_retriever(silo)
    client = LLMClient(llm_config)

    if args.question:
        question = " ".join(args.question)
        try:
            print(answer_question(client, collection, model, question, silo))
        except LLMError as e:
            sys.exit(str(e))
        return

    print(f"Ask questions about the '{silo}' silo, answered by {llm_config.label}. Type 'quit' to exit.\n")
    while True:
        try:
            question = input(f"[{silo}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"quit", "exit"}:
            break
        print()
        try:
            print(answer_question(client, collection, model, question, silo))
        except LLMError as e:
            print(f"Error: {e}")
        print()


if __name__ == "__main__":
    main()
