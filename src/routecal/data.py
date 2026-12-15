"""Download RouterBench at a pinned revision, convert it to Parquet, and build the study table.

The official files are pickles. Hugging Face has no Parquet conversion of this dataset (the datasets
server reports "no supported data files"), so the pickle is downloaded from the official repo at a
pinned commit, checked against a SHA-256, loaded once with an unpickler that only allows the pandas
and numpy classes a DataFrame needs, and re-saved as Parquet. Nothing downstream reads the pickle.
"""

from __future__ import annotations

import ast
import hashlib
import pickle
import urllib.request
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

REPO = "withmartian/routerbench"
REVISION = "784021482c3f320c6619ed4b3bb3b41a21424fcb"
FILENAME = "routerbench_0shot.pkl"
SHA256 = "ba4f77f19517610a707c374e99322d7750c30fc4ae7ff5527888595a1e65d36d"
URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{FILENAME}"

MODELS = [
    "WizardLM/WizardLM-13B-V1.2",
    "claude-instant-v1",
    "claude-v1",
    "claude-v2",
    "gpt-3.5-turbo-1106",
    "gpt-4-1106-preview",
    "meta/code-llama-instruct-34b-chat",
    "meta/llama-2-70b-chat",
    "mistralai/mistral-7b-chat",
    "mistralai/mixtral-8x7b-chat",
    "zero-one-ai/Yi-34B-Chat",
]

# Scores in these evals are graded (0.25 steps, or judge scores), not correct/incorrect. On
# grade-school-math, gpt-4 scores 0.5 on a response that states the right answer (847 / 7 = 121),
# so the score cannot be read as correctness. They are left out of the study; see docs/method.md.
GRADED_EVALS = {"grade-school-math", "mtbench", "mtbench-math", "mtbench-reference", "consensus_summary", "chinese_idioms"}
DROPPED_EVALS = {"test-match"}  # three rows of a harness self-test

# Tiers chosen from the study-set summary (results/models.csv); see choose_tiers.
TIERS = {"cheap": "WizardLM/WizardLM-13B-V1.2", "mid": "zero-one-ai/Yi-34B-Chat", "frontier": "gpt-4-1106-preview"}

_ALLOWED_GLOBALS = {
    ("builtins", "slice"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.numeric", "_frombuffer"),
    ("pandas.core.frame", "DataFrame"),
    ("pandas.core.internals.managers", "BlockManager"),
    ("pandas._libs.internals", "_unpickle_block"),
    ("pandas.core.indexes.base", "_new_Index"),
    ("pandas.core.indexes.base", "Index"),
    ("pandas.core.indexes.range", "RangeIndex"),
    # the same three classes under their public names, which is how pandas 3 pickles them
    ("pandas", "DataFrame"),
    ("pandas", "Index"),
    ("pandas", "RangeIndex"),
}


class _DataFrameOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if (module, name) not in _ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"refusing to load {module}.{name} from the dataset pickle")
        return super().find_class(module, name)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / FILENAME
    if not path.exists():
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        tmp.rename(path)
    digest = sha256_of(path)
    if digest != SHA256:
        raise ValueError(f"{path} has SHA-256 {digest}, expected {SHA256} (revision {REVISION})")
    return path


def load_pickle_safely(path: Path) -> pd.DataFrame:
    import warnings

    with open(path, "rb") as f, warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # numpy.core -> numpy._core rename
        obj = _DataFrameOnlyUnpickler(f).load()
    if not isinstance(obj, pd.DataFrame):
        raise TypeError(f"expected a DataFrame, got {type(obj).__name__}")
    return obj


def prompt_text(raw: str) -> str:
    """Prompts are stored as the repr of a list of strings (instructions, few-shot block, question)."""
    try:
        parts = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return raw
    if isinstance(parts, (list, tuple)) and all(isinstance(p, str) for p in parts):
        return "\n".join(p.strip("\n") for p in parts)
    return raw


def benchmark_of(eval_name: str) -> str:
    """The source benchmark an eval belongs to; the unit of leave-one-benchmark-out."""
    if eval_name.startswith("mmlu-"):
        return "mmlu"
    if eval_name in {"hellaswag", "arc-challenge", "winogrande", "mbpp", "grade-school-math"}:
        return eval_name
    if eval_name.startswith("mtbench"):
        return "mtbench"
    return "openai-evals"  # the small sets from OpenAI's evals registry: Chinese riddles, zodiac, abstract2title, ...


def to_parquet(raw_pkl: Path, out: Path) -> pd.DataFrame:
    df = load_pickle_safely(raw_pkl)
    for m in MODELS:
        df[m] = df[m].astype(float)
    df["text"] = df["prompt"].map(prompt_text)
    df["benchmark"] = df["eval_name"].map(benchmark_of)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df


def tidy_long(wide_parquet: Path, out: Path) -> None:
    """One row per (prompt, model): score and cost. Built in DuckDB straight from the Parquet file."""
    selects = " UNION ALL ".join(
        f"""SELECT sample_id, eval_name, benchmark, '{m}' AS model, "{m}" AS score, "{m}|total_cost" AS cost FROM w"""
        for m in MODELS
    )
    con = duckdb.connect()
    con.execute(f"CREATE VIEW w AS SELECT * FROM read_parquet('{wide_parquet}')")
    con.execute(f"COPY ({selects}) TO '{out}' (FORMAT PARQUET)")


def model_summary(long_parquet: Path) -> pd.DataFrame:
    """Accuracy and mean cost per model on the study set (binary-scored evals only)."""
    excluded = ", ".join(f"'{e}'" for e in sorted(GRADED_EVALS | DROPPED_EVALS))
    return duckdb.sql(
        f"""
        SELECT model, count(*) AS n, avg(score) AS accuracy, avg(cost) AS mean_cost_usd, sum(cost) AS total_cost_usd
        FROM read_parquet('{long_parquet}')
        WHERE eval_name NOT IN ({excluded})
        GROUP BY model ORDER BY mean_cost_usd
        """
    ).df()


def pareto_models(summary: pd.DataFrame) -> pd.DataFrame:
    """Models no other model beats on both cost and accuracy."""
    s = summary.sort_values(["mean_cost_usd", "accuracy"], ascending=[True, False])
    best = -np.inf
    keep = []
    for _, row in s.iterrows():
        if row.accuracy > best:
            keep.append(row.model)
            best = row.accuracy
    return s[s.model.isin(keep)]


def choose_tiers(summary: pd.DataFrame) -> dict[str, str]:
    """frontier = most accurate model; mid = most accurate Pareto model at <= 1/10 of its cost;
    cheap = most accurate Pareto model at <= 3/4 of mid's cost. Rule written before looking at routing results."""
    p = pareto_models(summary)
    frontier = p.loc[p.accuracy.idxmax()]
    mid_pool = p[p.mean_cost_usd <= frontier.mean_cost_usd / 10]
    mid = mid_pool.loc[mid_pool.accuracy.idxmax()]
    cheap_pool = p[p.mean_cost_usd <= 0.75 * mid.mean_cost_usd]
    cheap = cheap_pool.loc[cheap_pool.accuracy.idxmax()]
    return {"cheap": cheap.model, "mid": mid.model, "frontier": frontier.model}


_TEMPLATE_MIN_PROMPTS = 20


def strip_template(texts: pd.Series, min_prompts: int = _TEMPLATE_MIN_PROMPTS) -> pd.Series:
    """Remove lines that occur in many prompts (instructions, answer formats, few-shot blocks)."""
    lines = texts.str.split("\n")
    counts = lines.map(lambda ls: set(ls)).explode().value_counts()
    template = set(counts[counts >= min_prompts].index)
    return lines.map(lambda ls: "\n".join(line for line in ls if line not in template))


def near_duplicate_clusters(texts: pd.Series, threshold: float = 0.8, chunk: int = 512) -> np.ndarray:
    """Cluster ids from connected components of pairs whose template-stripped TF-IDF cosine >= threshold."""
    content = strip_template(texts.reset_index(drop=True))
    content = content.where(content.str.strip() != "", texts.reset_index(drop=True))
    x = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, dtype=np.float32).fit_transform(content)
    n = x.shape[0]
    parent = np.arange(n)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    xt = x.T.tocsc()
    for start in range(0, n, chunk):
        sims = (x[start : start + chunk] @ xt).tocoo()
        mask = (sims.data >= threshold) & (sims.row + start < sims.col)
        for i, j in zip(sims.row[mask] + start, sims.col[mask]):
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)
    roots = np.array([find(i) for i in range(n)])
    _, ids = np.unique(roots, return_inverse=True)
    return ids


def build_study(wide: pd.DataFrame, tiers: dict[str, str] = TIERS) -> pd.DataFrame:
    """One row per prompt in the binary-scored evals, with each tier's correctness and cost."""
    df = wide[~wide.eval_name.isin(GRADED_EVALS | DROPPED_EVALS)].reset_index(drop=True)
    scores = df[MODELS].to_numpy()
    if not np.isin(scores, [0.0, 1.0]).all():
        raise ValueError("study set contains non-binary scores")
    out = pd.DataFrame({"sample_id": df.sample_id, "eval_name": df.eval_name, "benchmark": df.benchmark, "text": df.text})
    for tier, model in tiers.items():
        out[f"correct_{tier}"] = df[model].astype(np.int8)
        out[f"cost_{tier}"] = df[f"{model}|total_cost"].astype(float)
    out["cluster"] = near_duplicate_clusters(out.text)
    return out


def prepare(data_dir: Path) -> pd.DataFrame:
    """The `routecal data` step: download, convert, tidy, summarise, build the study table."""
    raw = download(data_dir / "raw")
    wide_path = data_dir / "routerbench_0shot.parquet"
    wide = to_parquet(raw, wide_path) if not wide_path.exists() else pd.read_parquet(wide_path)
    long_path = data_dir / "routerbench_long.parquet"
    tidy_long(wide_path, long_path)
    study = build_study(wide)
    study.to_parquet(data_dir / "study.parquet", index=False)
    return study
