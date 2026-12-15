import io
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from routecal import data

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_prompt_text_joins_the_stored_list():
    assert data.prompt_text(repr(["Instructions.\n", "Question?"])) == "Instructions.\nQuestion?"
    assert data.prompt_text("not a list [") == "not a list ["


def test_benchmark_of_groups_evals_into_source_benchmarks():
    assert data.benchmark_of("mmlu-anatomy") == "mmlu"
    assert data.benchmark_of("hellaswag") == "hellaswag"
    assert data.benchmark_of("mtbench-math") == "mtbench"
    assert data.benchmark_of("chinese_zodiac") == "openai-evals"


def test_unpickler_loads_a_dataframe(tmp_path):
    # Object-dtype strings, as in the RouterBench file. (pandas 3 would otherwise store strings in an
    # Arrow array, which pickles through pyarrow internals the allow-list deliberately leaves out.)
    df = pd.DataFrame({"a": [1.0, 2.0], "b": pd.Series(["x", "y"], dtype=object)})
    df.columns = pd.Index(["a", "b"], dtype=object)
    path = tmp_path / "ok.pkl"
    df.to_pickle(path)
    pd.testing.assert_frame_equal(data.load_pickle_safely(path), df)


def test_unpickler_refuses_code_execution(tmp_path):
    class Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))

    path = tmp_path / "evil.pkl"
    path.write_bytes(pickle.dumps(Evil()))
    with pytest.raises(pickle.UnpicklingError, match="refusing"):
        data.load_pickle_safely(path)


def test_unpickler_refuses_non_dataframes(tmp_path):
    buf = io.BytesIO()
    pickle.dump([1, 2, 3], buf)
    path = tmp_path / "list.pkl"
    path.write_bytes(buf.getvalue())
    with pytest.raises(TypeError):
        data.load_pickle_safely(path)


def test_strip_template_removes_lines_shared_by_many_prompts():
    texts = pd.Series([f"Answer with a letter.\nquestion {i}" for i in range(30)])
    stripped = data.strip_template(texts, min_prompts=20)
    assert stripped.iloc[3] == "question 3"


def test_near_duplicates_share_a_cluster_and_distinct_prompts_do_not():
    template = "Please answer with the letter of the correct answer."
    texts = pd.Series(
        [f"{template}\nwhich planet is closest to the sun in our solar system"]
        + [f"{template}\nwhich planet is closest to the sun in our solar system ?"]
        + [f"{template}\nunrelated question number {i} about topic {i * 7} and item {i * 13}" for i in range(40)]
    )
    ids = data.near_duplicate_clusters(texts, threshold=0.8)
    assert ids[0] == ids[1]
    assert len(set(ids[2:])) == 40  # the shared template line alone does not make prompts duplicates
    assert ids[0] not in set(ids[2:])


def test_build_study_rejects_graded_scores():
    wide = pd.DataFrame({"sample_id": ["a"], "eval_name": ["mmlu-anatomy"], "benchmark": ["mmlu"], "text": ["q"]})
    for m in data.MODELS:
        wide[m] = 0.75
        wide[f"{m}|total_cost"] = 1e-4
    with pytest.raises(ValueError, match="non-binary"):
        data.build_study(wide)


def test_tier_rule_reproduces_the_pinned_tiers():
    summary = pd.read_csv(RESULTS / "models.csv")
    assert data.choose_tiers(summary) == data.TIERS


def test_pareto_models_drop_dominated_models():
    s = pd.DataFrame({"model": ["a", "b", "c", "d"], "accuracy": [0.3, 0.2, 0.6, 0.9], "mean_cost_usd": [1.0, 2.0, 3.0, 10.0]})
    assert data.pareto_models(s).model.tolist() == ["a", "c", "d"]
    assert np.isclose(data.pareto_models(s).accuracy.max(), 0.9)


def test_committed_manifest_adds_up():
    import json

    man = json.loads((RESULTS / "manifest.json").read_text())
    assert man["source"]["sha256"] == data.SHA256 and man["source"]["revision"] == data.REVISION
    assert {x["eval"] for x in man["excluded"]["by_eval"]} == data.GRADED_EVALS | data.DROPPED_EVALS
    assert man["excluded"]["prompts"] == sum(x["prompts"] for x in man["excluded"]["by_eval"])
    assert man["source"]["prompts"] == man["excluded"]["prompts"] + man["study"]["prompts"]
    assert man["study"]["prompts"] == sum(man["study"]["by_benchmark"].values())
    for x in man["excluded"]["by_eval"]:  # graded evals really have scores other than 0 and 1
        assert (set(x["distinct_scores"]) - {0.0, 1.0}) or x["eval"] in data.DROPPED_EVALS
