#!/usr/bin/env python3
"""
Package the silo and orchestrator Lambda functions as zip files for Terraform.

    uv run localstack/build_lambdas.py            # from the project folder

Writes build/lambda/silo.zip (shared by every silo function),
build/lambda/orchestrator.zip and build/lambda/manifest.json (architecture and
runtime, which Terraform reads so the functions match what was built).

The dependencies are Linux wheels for the Lambda runtime, downloaded by uv for
the target platform, so this works from macOS without Docker. They are pinned
to the versions in uv.lock. PyTorch is left out: the silo functions embed
questions with Chroma's ONNX copy of all-MiniLM-L6-v2 (see
lambdas/onnx_embedder.py), whose files are put in the zip. The first build
downloads it (~80 MB) to build/lambda/onnx-cache.

Before packaging, it checks that the ONNX model gives the same vectors as the
sentence-transformers model that built your indexes, using the first silo in
silos.json that has an index (--skip-check to skip).

The zips are reproducible (sorted entries, fixed timestamps), so Terraform
only uploads one again when something in it changed.
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LAMBDAS = os.path.join(ROOT, "lambdas")
DEFAULT_OUT = os.path.join(ROOT, "build", "lambda")

PYTHON_VERSION = "3.13"  # Lambda runtime python3.13
MODEL_NAME = "all-MiniLM-L6-v2"

TARGETS = {
    "silo": {
        "packages": ["chromadb", "onnxruntime", "tokenizers", "numpy", "tqdm", "flask", "requests"],
        "files": ["ask.py", "llm.py", "silos.py", "silo_client.py", "silo_server.py",
                  "lambdas/wsgi_adapter.py", "lambdas/onnx_embedder.py", "lambdas/index_sync.py",
                  "lambdas/silo_lambda.py"],
        "model": True,
    },
    "orchestrator": {
        "packages": ["flask", "markdown-it-py", "requests"],
        "files": ["orchestrator.py", "llm.py", "silo_client.py", "run_silos.py", "templates/orchestrator.html",
                  "lambdas/wsgi_adapter.py", "lambdas/lambda_silos.py", "lambdas/orchestrator_lambda.py"],
        "model": False,
    },
}

# Installed as Chroma dependencies but only used by its server and Kubernetes
# modes, never by a PersistentClient: left out of the silo zip to save ~60 MB.
PRUNE_PACKAGES = {"kubernetes", "uvloop", "hf_xet", "websockets", "watchfiles", "httptools"}

# Left out of the zips: not needed at run time, and they add up.
SKIP_DIRS = {"__pycache__", "tests", "test"}
SKIP_SUFFIXES = (".pyc", ".pyo")
FIXED_TIME = (2020, 1, 1, 0, 0, 0)


def run(cmd, **kwargs):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kwargs)


def lambda_architecture(value: str | None) -> str:
    machine = (value or platform.machine()).lower()
    if machine in ("arm64", "aarch64"):
        return "arm64"
    if machine in ("x86_64", "amd64"):
        return "x86_64"
    sys.exit(f"Unknown architecture {machine!r}: use --arch arm64 or --arch x86_64")


def install_dependencies(name: str, packages: list[str], arch: str, out: str, constraints: str) -> str:
    """Install Linux wheels for one function into out/<name>/deps, unless they're already there."""
    deps = os.path.join(out, name, "deps")
    uv_platform = ("aarch64" if arch == "arm64" else "x86_64") + "-manylinux_2_28"
    with open(constraints, "rb") as f:
        key = hashlib.sha256(f.read() + repr((packages, uv_platform, PYTHON_VERSION)).encode()).hexdigest()
    stamp = os.path.join(deps, ".built-from")
    if os.path.isfile(stamp) and open(stamp).read() == key:
        print(f"{name}: dependencies unchanged")
        return deps
    shutil.rmtree(deps, ignore_errors=True)
    run(["uv", "pip", "install", "--quiet", "--target", deps,
         "--python-platform", uv_platform, "--python-version", PYTHON_VERSION,
         "--constraint", constraints, *packages])
    with open(stamp, "w") as f:
        f.write(key)
    return deps


def fetch_model(out: str) -> str:
    """Download Chroma's ONNX all-MiniLM-L6-v2 once; return the folder that holds its 'onnx' folder."""
    from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

    cache = os.path.join(out, "onnx-cache", MODEL_NAME)
    ef = ONNXMiniLM_L6_V2()
    ef.DOWNLOAD_PATH = cache
    ef._download_model_if_not_exists()  # verifies the archive's SHA-256
    return cache


def check_embeddings(model_dir: str, silos: list[str]) -> None:
    """Compare ONNX vectors with the stored sentence-transformers vectors of one built index."""
    import chromadb
    import numpy as np

    sys.path.insert(0, LAMBDAS)
    sys.path.insert(0, ROOT)
    from onnx_embedder import OnnxMiniLM
    from silos import index_dir

    for silo in silos:
        path = index_dir(silo)
        if not os.path.isdir(path) or not os.listdir(path):
            continue
        try:
            collection = chromadb.PersistentClient(path=path).get_collection("documents")
            sample = collection.get(include=["embeddings", "documents"], limit=40)
        except Exception as e:  # noqa: BLE001 - any trouble opening it: try the next silo
            print(f"(couldn't read the '{silo}' index to check embeddings: {e})")
            continue
        if not sample["documents"]:
            continue
        mine = OnnxMiniLM(model_dir).encode(sample["documents"])
        stored = np.asarray(sample["embeddings"], dtype=np.float32)
        similarity = (mine * stored).sum(axis=1)  # both normalised, so this is cosine similarity
        print(f"Embedding check against '{silo}' ({len(similarity)} chunks): "
              f"cosine similarity min {similarity.min():.4f}, mean {similarity.mean():.4f}")
        if similarity.min() < 0.98:
            sys.exit("The ONNX model's vectors don't match the index's. Retrieval in Lambda would be "
                     "wrong; use --skip-check only if you know why.")
        return
    print("(no built index found, so the embedding check was skipped)")


def _pruned(name: str) -> bool:
    """True for a pruned package's folder or its .dist-info folder."""
    return name.split("-")[0].lower() in PRUNE_PACKAGES


def add_tree(zf: zipfile.ZipFile, folder: str, prefix: str = "", prune: bool = False) -> None:
    for dirpath, dirnames, filenames in os.walk(folder):
        top = dirpath == folder
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not (prune and top and _pruned(d)))
        for filename in sorted(filenames):
            if filename.endswith(SKIP_SUFFIXES) or filename == ".built-from":
                continue
            full = os.path.join(dirpath, filename)
            add_file(zf, full, prefix + os.path.relpath(full, folder).replace(os.sep, "/"))


def add_file(zf: zipfile.ZipFile, path: str, arcname: str) -> None:
    info = zipfile.ZipInfo(arcname, date_time=FIXED_TIME)
    mode = os.stat(path).st_mode & 0o777
    info.external_attr = ((mode | 0o444) & 0o755) << 16
    info.compress_type = zipfile.ZIP_DEFLATED
    with open(path, "rb") as f:
        zf.writestr(info, f.read(), compresslevel=6)


def build_zip(name: str, spec: dict, deps: str, model_dir: str | None, out: str) -> str:
    path = os.path.join(out, f"{name}.zip")
    tmp = path + ".tmp"
    with zipfile.ZipFile(tmp, "w") as zf:
        add_tree(zf, deps, prune=True)
        for relative in spec["files"]:
            # Project modules and the handlers all go at the top of the zip;
            # templates keep their folder (orchestrator.py looks in ./templates).
            arcname = os.path.basename(relative) if relative.startswith("lambdas/") else relative
            add_file(zf, os.path.join(ROOT, relative), arcname)
        if model_dir:
            add_tree(zf, os.path.join(model_dir, "onnx"), f"onnx_models/{MODEL_NAME}/onnx/")
    os.replace(tmp, path)
    with zipfile.ZipFile(path) as zf:
        unzipped = sum(i.file_size for i in zf.infolist())
    print(f"{name}: {os.path.relpath(path, ROOT)} - {os.path.getsize(path) / 1e6:.0f} MB zipped, "
          f"{unzipped / 1e6:.0f} MB unzipped")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arch", help="arm64 or x86_64 (default: this machine's, which is what "
                                       "LocalStack will run the functions on)")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Output folder (default: build/lambda)")
    parser.add_argument("--skip-check", action="store_true", help="Don't compare ONNX and stored embeddings")
    args = parser.parse_args()

    arch = lambda_architecture(args.arch)
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)

    constraints = os.path.join(out, "constraints.txt")
    run(["uv", "export", "--frozen", "--no-hashes", "--no-emit-project", "--no-dev", "--no-annotate",
         "--quiet", "-o", constraints], cwd=ROOT)

    model_dir = fetch_model(out)
    if not args.skip_check:
        with open(os.path.join(ROOT, "silos.json"), encoding="utf-8") as f:
            check_embeddings(model_dir, [s["name"] for s in json.load(f)["silos"]])

    for name, spec in TARGETS.items():
        deps = install_dependencies(name, spec["packages"], arch, out, constraints)
        build_zip(name, spec, deps, model_dir if spec["model"] else None, out)

    manifest = {"architecture": arch, "runtime": f"python{PYTHON_VERSION}"}
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Built for {manifest['runtime']} on {arch}. Next: terraform apply (see localstack/README.md).")


if __name__ == "__main__":
    main()
