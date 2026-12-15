"""Prompt features. Everything with fitted state is fit on the training rows of a fold and nothing else.

- structural / lexical features: computed row by row, no fitted state
- TF-IDF -> TruncatedSVD and sentence embeddings -> PCA, inside a ColumnTransformer
- neighbour difficulty: how often each tier was right on the k most similar training prompts. On the
  training rows it is computed out-of-fold (grouped by near-duplicate cluster), so no row ever sees
  its own label or a near-duplicate's.
"""

from __future__ import annotations

import functools
import hashlib
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
EMBED_MAX_TOKENS = 256

_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_CHOICE = re.compile(r"(?m)^\s*\(?[A-Ha-h][).:]\s")
_CODE = re.compile(r"```|\bdef \w+\(|\breturn\b|\bimport \w+|\bclass \w+[:(]|==|!=|\bfor \w+ in\b|[{};]\s*$", re.M)
_MATH = re.compile(r"[=+*/^<>]|\\frac|\\sqrt|\$|\bsolve\b|\bequation\b|\bcalculate\b", re.I)
_WH = re.compile(r"\b(what|which|who|whom|whose|when|where|why|how)\b", re.I)
_CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿豈-﫿]")
_BULLET = re.compile(r"(?m)^\s*(?:[-*•]|\d+[.)])\s")
_WORD = re.compile(r"\w+", re.U)

STRUCTURAL = [
    "log_chars",
    "log_words",
    "n_lines",
    "mean_word_len",
    "type_token_ratio",
    "char_entropy",
    "digit_frac",
    "upper_frac",
    "punct_frac",
    "non_ascii_frac",
    "cjk_frac",
    "n_numbers",
    "n_choices",
    "code_markers",
    "math_markers",
    "wh_words",
    "n_questions",
    "ends_with_question",
    "bullet_lines",
    "has_answer_cue",
]


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def structural_row(text: str) -> list[float]:
    n = max(len(text), 1)
    words = _WORD.findall(text)
    nw = max(len(words), 1)
    stripped = text.rstrip()
    return [
        math.log1p(len(text)),
        math.log1p(len(words)),
        float(text.count("\n") + 1),
        sum(map(len, words)) / nw,
        len({w.lower() for w in words}) / nw,
        _entropy(text),
        sum(ch.isdigit() for ch in text) / n,
        sum(ch.isupper() for ch in text) / n,
        sum((not ch.isalnum()) and (not ch.isspace()) for ch in text) / n,
        sum(ord(ch) > 127 for ch in text) / n,
        len(_CJK.findall(text)) / n,
        float(len(_NUMBER.findall(text))),
        float(len(_CHOICE.findall(text))),
        float(len(_CODE.findall(text))),
        float(len(_MATH.findall(text))),
        float(len(_WH.findall(text))),
        float(text.count("?")),
        float(stripped.endswith("?")),
        float(len(_BULLET.findall(text))),
        float(bool(re.search(r"answer\s*:?\s*$", stripped, re.I))),
    ]


def structural_features(texts: pd.Series | list[str]) -> pd.DataFrame:
    return pd.DataFrame([structural_row(t) for t in texts], columns=STRUCTURAL)


# --- embeddings --------------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _embedder():
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(4)
    try:  # resolving a pinned revision over the network on every load is slow; use the local copy when there is one
        model = SentenceTransformer(EMBED_MODEL, revision=EMBED_REVISION, device="cpu", local_files_only=True)
    except OSError:
        model = SentenceTransformer(EMBED_MODEL, revision=EMBED_REVISION, device="cpu")
    model.max_seq_length = EMBED_MAX_TOKENS
    return model


def embed_texts(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Unit-norm bge-small embeddings, first EMBED_MAX_TOKENS tokens of each text."""
    vectors = _embedder().encode(list(texts), batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    return vectors.astype(np.float32)


def texts_key(texts: list[str]) -> str:
    h = hashlib.sha256(f"{EMBED_MODEL}@{EMBED_REVISION}:{EMBED_MAX_TOKENS}".encode())
    for t in texts:
        h.update(t.encode())
        h.update(b"\0")
    return h.hexdigest()


def cached_embeddings(texts: list[str], path: Path) -> np.ndarray:
    """Embeddings for `texts`, computed once and stored with a key over the texts and the model."""
    key = texts_key(texts)
    if path.exists():
        z = np.load(path)
        if str(z["key"]) == key:
            return z["emb"]
    emb = embed_texts(texts)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, emb=emb, key=key)
    return emb


# --- neighbour difficulty ---------------------------------------------------------------------


def top_k_neighbours(query: np.ndarray, base: np.ndarray, k: int, chunk: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Indices and cosine similarities of the k nearest rows of `base` (rows are unit vectors)."""
    k = min(k, base.shape[0])
    idx = np.empty((query.shape[0], k), dtype=np.int64)
    sim = np.empty((query.shape[0], k), dtype=np.float32)
    for s in range(0, query.shape[0], chunk):
        block = query[s : s + chunk] @ base.T
        part = np.argpartition(-block, k - 1, axis=1)[:, :k]
        idx[s : s + chunk] = part
        sim[s : s + chunk] = np.take_along_axis(block, part, axis=1)
    return idx, sim


class NeighbourDifficulty:
    """Mean correctness of each tier among the k most similar training prompts, plus their mean similarity."""

    def __init__(self, k: int = 20, inner_folds: int = 5, leaky: bool = False):
        self.k = k
        self.inner_folds = inner_folds
        self.leaky = leaky  # the bug, kept for the leakage experiment: training rows see their own label

    def _features(self, query: np.ndarray, base: np.ndarray, labels: np.ndarray) -> np.ndarray:
        idx, sim = top_k_neighbours(query, base, self.k)
        rates = labels[idx].mean(axis=1)
        return np.column_stack([rates, sim.mean(axis=1)]).astype(np.float32)

    def fit(self, emb: np.ndarray, labels: np.ndarray) -> NeighbourDifficulty:
        self.emb_ = np.ascontiguousarray(emb, dtype=np.float32)
        self.labels_ = np.asarray(labels, dtype=np.float32)
        return self

    def transform(self, emb: np.ndarray) -> np.ndarray:
        return self._features(np.asarray(emb, dtype=np.float32), self.emb_, self.labels_)

    def fit_transform(self, emb: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> np.ndarray:
        self.fit(emb, labels)
        if self.leaky:
            return self.transform(emb)
        out = np.zeros((emb.shape[0], labels.shape[1] + 1), dtype=np.float32)
        for tr, va in GroupKFold(n_splits=self.inner_folds).split(emb, groups=groups):
            out[va] = self._features(self.emb_[va], self.emb_[tr], self.labels_[tr])
        return out


# --- the full feature pipeline --------------------------------------------------------------


class RouterFeatures:
    """fit_transform on a fold's training rows, transform on anything else.

    `frame` columns: text plus the structural features; `emb`: unit-norm embeddings or None.
    """

    def __init__(
        self,
        use_tfidf: bool = True,
        use_embeddings: bool = True,
        use_knn: bool = True,
        svd_dim: int = 64,
        pca_dim: int = 32,
        k: int = 20,
        leaky_knn: bool = False,
        seed: int = 0,
    ):
        self.use_tfidf = use_tfidf
        self.use_embeddings = use_embeddings
        self.use_knn = use_knn and use_embeddings
        self.svd_dim = svd_dim
        self.pca_dim = pca_dim
        self.k = k
        self.leaky_knn = leaky_knn
        self.seed = seed

    def _frame(self, frame: pd.DataFrame, emb: np.ndarray | None) -> pd.DataFrame:
        parts = [frame[["text", *STRUCTURAL]].reset_index(drop=True)]
        if self.use_embeddings:
            if emb is None:
                raise ValueError("this feature pipeline uses embeddings; pass them")
            parts.append(pd.DataFrame(emb, columns=[f"e{i}" for i in range(emb.shape[1])]))
        return pd.concat(parts, axis=1)

    def _column_transformer(self, emb_dim: int) -> ColumnTransformer:
        steps = [("struct", "passthrough", STRUCTURAL)]
        if self.use_tfidf:
            tfidf = Pipeline(
                [
                    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50_000, sublinear_tf=True, dtype=np.float32)),
                    ("svd", TruncatedSVD(self.svd_dim, random_state=self.seed)),
                ]
            )
            steps.append(("tfidf_svd", tfidf, "text"))
        if self.use_embeddings:
            steps.append(("emb_pca", PCA(self.pca_dim_, random_state=self.seed), [f"e{i}" for i in range(emb_dim)]))
        return ColumnTransformer(steps, sparse_threshold=0.0)

    def fit_transform(self, frame: pd.DataFrame, emb: np.ndarray | None, labels: np.ndarray, groups: np.ndarray) -> np.ndarray:
        emb_dim = emb.shape[1] if emb is not None else 0
        self.pca_dim_ = min(self.pca_dim, emb_dim)
        self.ct_ = self._column_transformer(emb_dim)
        x = self.ct_.fit_transform(self._frame(frame, emb))
        names = list(STRUCTURAL)
        if self.use_tfidf:
            names += [f"tfidf_svd_{i}" for i in range(self.svd_dim)]
        if self.use_embeddings:
            names += [f"emb_pca_{i}" for i in range(self.pca_dim_)]
        if self.use_knn:
            self.knn_ = NeighbourDifficulty(k=self.k, leaky=self.leaky_knn)
            x = np.hstack([x, self.knn_.fit_transform(emb, labels, groups)])
            names += [f"knn_rate_{i}" for i in range(labels.shape[1])] + ["knn_sim"]
        self.feature_names_ = names
        return x.astype(np.float32)

    def transform(self, frame: pd.DataFrame, emb: np.ndarray | None) -> np.ndarray:
        x = self.ct_.transform(self._frame(frame, emb))
        if self.use_knn:
            x = np.hstack([x, self.knn_.transform(emb)])
        return x.astype(np.float32)
