"""Write examples/synthetic_study.csv and examples/batch_code.csv: made-up prompts with made-up labels.

They exist so `routecal train / route / serve / drift` can be tried in a minute with no download, no
torch and no API key. Nothing here comes from RouterBench (whose licence is unclear), and the labels
are drawn from a hand-written rule, so a model trained on them says nothing about real LLMs.

    python examples/make_synthetic.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORDS = ("river stone signal garden ledger window copper orbit harvest lantern marble meadow engine "
         "canvas pocket thunder velvet compass falcon quartz harbor tunnel crystal ember summit willow "
         "anchor beacon cedar delta fabric glacier hollow island jungle kettle lagoon mirror nectar "
         "oyster prairie quiver ribbon saddle timber umbrella valley wagon yarn zephyr").split()
FIELDS = ["physics", "biology", "history", "geography", "economics", "chemistry", "law", "music"]
FUNCS = ["reverse a list", "count the vowels in a string", "merge two sorted lists", "check whether a number is prime",
         "flatten a nested list", "return the n-th Fibonacci number", "remove duplicates while keeping order"]

# How often each tier is right on each prompt type, before difficulty: cheap, mid, frontier.
BASE = {"quiz": (0.55, 0.75, 0.90), "arithmetic": (0.35, 0.60, 0.92), "code": (0.25, 0.45, 0.80),
        "story": (0.50, 0.80, 0.88), "essay": (0.45, 0.62, 0.85)}
PRICE = np.array([5e-5, 1.3e-4, 1.9e-3])  # per prompt at median length, roughly the RouterBench tiers


def words(rng, n: int) -> str:
    return " ".join(rng.choice(WORDS, size=n))


def prompt(kind: str, d: float, rng) -> str:
    """One prompt of a kind; difficulty d in [0, 1] makes it longer and busier."""
    if kind == "quiz":
        opts = "\n".join(f"{c}) {words(rng, 1 + int(3 * d))}" for c in "ABCD")
        return f"The following is a question about {rng.choice(FIELDS)}.\nWhich {words(rng, 4 + int(25 * d))}?\n{opts}\nAnswer:"
    if kind == "arithmetic":
        terms = " + ".join(str(int(x)) for x in rng.integers(2, 10 ** (1 + int(4 * d)), size=2 + int(4 * d)))
        return f"What is {terms}? Give only the number."
    if kind == "code":
        f = rng.choice(FUNCS)
        tests = "\n".join(f"assert solution({int(x)}) == {int(y)}" for x, y in rng.integers(0, 99, size=(1 + int(4 * d), 2)))
        return f"Write a Python function `solution` to {f}. {words(rng, int(20 * d))}\n```python\n{tests}\n```"
    if kind == "story":
        return f"{words(rng, 10 + int(40 * d)).capitalize()}. Then the {rng.choice(WORDS)}\nPick the most plausible ending:"
    return f"Explain in a short paragraph why the {words(rng, 2)} matters for {rng.choice(FIELDS)}. {words(rng, int(30 * d))}"


def study(n: int, seed: int, kinds: list[str]) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        kind = kinds[i % len(kinds)]
        d = float(rng.beta(2, 3))
        text = prompt(kind, d, rng)
        p = np.clip(np.array(BASE[kind]) - d * np.array([0.5, 0.4, 0.15]), 0.02, 0.98)
        correct = (rng.random(3) < p).astype(int)
        cost = PRICE * (0.5 + len(text) / 400) * rng.uniform(0.8, 1.25, size=3)
        rows.append({"sample_id": f"syn-{seed}-{i}", "eval_name": kind, "benchmark": kind, "text": text,
                     **{f"correct_{t}": int(c) for t, c in zip(("cheap", "mid", "frontier"), correct)},
                     **{f"cost_{t}": float(c) for t, c in zip(("cheap", "mid", "frontier"), cost)}, "cluster": i})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    study(2000, seed=0, kinds=list(BASE)).to_csv(HERE / "synthetic_study.csv", index=False, float_format="%.6g")
    study(200, seed=1, kinds=list(BASE))[["text"]].to_csv(HERE / "batch_like_training.csv", index=False)
    study(200, seed=2, kinds=["code"])[["text"]].to_csv(HERE / "batch_code.csv", index=False)
    print("wrote", *(p.name for p in sorted(HERE.glob("*.csv"))))
