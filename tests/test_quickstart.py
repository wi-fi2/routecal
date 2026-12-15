"""The keyless quick start: everything here runs from committed files, without the dataset or torch."""

import json
from pathlib import Path

import pytest

from routecal import cli, report

ROOT = Path(__file__).resolve().parents[1]


def test_committed_results_page_is_what_the_report_stage_builds():
    assert report.build(ROOT / "results") == (ROOT / "docs" / "results.md").read_text()


@pytest.fixture(scope="module")
def demo_artifact(tmp_path_factory):
    out = tmp_path_factory.mktemp("demo") / "demo.joblib"
    args = ["train", "--study", str(ROOT / "examples" / "synthetic_study.csv"), "--structural-only", "--reference-frac", "0.2",
            "--out", str(out)]
    assert cli.main(args) == 0
    return out


def test_demo_model_routes_a_prompt(demo_artifact, capsys):
    assert cli.main(["route", "--model", str(demo_artifact), "What is 17 * 23?"]) == 0
    decision = json.loads(capsys.readouterr().out)
    assert decision["tier"] in {"cheap", "mid", "frontier"} and set(decision["p_correct"]) == {"cheap", "mid"}


def test_demo_drift_is_quiet_on_similar_prompts_and_alerts_on_code_only(demo_artifact, capsys):
    similar = cli.main(["drift", str(ROOT / "examples" / "batch_like_training.csv"), "--model", str(demo_artifact)])
    capsys.readouterr()
    shifted = cli.main(["drift", str(ROOT / "examples" / "batch_code.csv"), "--model", str(demo_artifact)])
    assert (similar, shifted) == (0, 1)
    assert "code_markers" in json.loads(capsys.readouterr().out)["alerts"]
