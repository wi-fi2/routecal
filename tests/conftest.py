import numpy as np
import pandas as pd
import pytest

from routecal.validate import with_structural

VOCAB = [f"w{i}" for i in range(300)]


def make_study(n: int = 360, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """A small RouterBench-shaped table. Harder prompts are longer and fail more often on cheaper tiers.
    Every tenth row is a near-duplicate of the row before it, in the same cluster."""
    rng = np.random.default_rng(seed)
    benchmarks = ["alpha", "beta", "gamma"]
    rows, cluster = [], 0
    for i in range(n):
        if i % 10 == 9:
            prev = rows[-1]
            rows.append({**prev, "sample_id": f"s{i}", "text": prev["text"] + " again", "cluster": prev["cluster"]})
            continue
        d = rng.random()
        b = benchmarks[i % 3]
        words = " ".join(rng.choice(VOCAB, size=8 + int(d * 60)))
        text = f"Question about {b}: {words}?\nA) yes\nB) no\nAnswer:"
        rows.append({
            "sample_id": f"s{i}", "eval_name": b, "benchmark": b, "text": text, "difficulty": d,
            "correct_cheap": int(rng.random() > d + 0.1), "correct_mid": int(rng.random() > 0.7 * d),
            "correct_frontier": int(rng.random() > 0.3 * d),
            "cost_cheap": 1e-5 * (1 + d), "cost_mid": 3e-5 * (1 + d), "cost_frontier": 1e-3 * (1 + d), "cluster": cluster,
        })
        cluster += 1
    study = with_structural(pd.DataFrame(rows).drop(columns="difficulty"))
    d = np.array([r["difficulty"] for r in rows])
    emb = rng.normal(size=(n, 24)).astype(np.float32)
    emb[:, 0] += 3 * d
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return study, emb


@pytest.fixture(scope="session")
def study_emb():
    return make_study()
