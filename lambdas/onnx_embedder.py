"""
The embedding model, without PyTorch.

build_index.py and ask.py embed with sentence-transformers' all-MiniLM-L6-v2,
which needs PyTorch: far too big for a Lambda zip. Chroma ships the same model
exported to ONNX (mean pooling and normalisation included), which needs only
onnxruntime and tokenizers. Its vectors match the PyTorch ones closely enough
to search an index that build_index.py made; build_lambdas.py checks this
against one of your real indexes when it packages the functions.

The model files are put in the zip by build_lambdas.py, so nothing is
downloaded when the function runs.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_DIR = os.path.join(HERE, "onnx_models", "all-MiniLM-L6-v2")


class OnnxMiniLM:
    """Stands in for SentenceTransformer("all-MiniLM-L6-v2") where ask.retrieve() uses it."""

    def __init__(self, model_dir: str | None = None):
        from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

        self._ef = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
        # Where the model.onnx / tokenizer.json files are (an "onnx" folder inside this one)
        self._ef.DOWNLOAD_PATH = model_dir or os.environ.get("ONNX_MODEL_DIR") or DEFAULT_MODEL_DIR

    def encode(self, texts, normalize_embeddings: bool = True, **_ignored) -> np.ndarray:
        # The ONNX function always normalises, as build_index.py's embeddings are.
        return np.asarray(self._ef(list(texts)), dtype=np.float32)
