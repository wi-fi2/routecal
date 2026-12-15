"""Sentence embeddings (bge-small), computed in a separate process.

LightGBM, scikit-learn and torch each ship an OpenMP runtime. On macOS, running the embedder in a
process that has loaded LightGBM hangs or crashes (OMP "pthread_mutex_init failed"), whatever the
import order. The embedder therefore runs in its own spawned worker, which imports only numpy, torch
and sentence-transformers; the router process never loads torch.
"""

from __future__ import annotations

import atexit
import functools
from concurrent.futures import ProcessPoolExecutor

import numpy as np

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
EMBED_MAX_TOKENS = 256


@functools.lru_cache(maxsize=1)
def _model():
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(4)
    try:  # resolving a pinned revision over the network on every load is slow; use the local copy when there is one
        model = SentenceTransformer(EMBED_MODEL, revision=EMBED_REVISION, device="cpu", local_files_only=True)
    except OSError:
        model = SentenceTransformer(EMBED_MODEL, revision=EMBED_REVISION, device="cpu")
    model.max_seq_length = EMBED_MAX_TOKENS
    return model


def encode_here(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """In this process. Runs inside the worker."""
    vectors = _model().encode(list(texts), batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    return vectors.astype(np.float32)


@functools.lru_cache(maxsize=1)
def _worker() -> ProcessPoolExecutor:
    import multiprocessing

    pool = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
    atexit.register(pool.shutdown)
    return pool


def embed_texts(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Unit-norm embeddings of the first EMBED_MAX_TOKENS tokens of each text, from the worker process."""
    return _worker().submit(encode_here, list(texts), batch_size).result()
