"""routecal data | eval | train | serve | drift | route"""

from __future__ import annotations

import os

# At most four cores: set before numpy, scikit-learn or torch start their thread pools.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "4")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402


def _texts_from(path: Path) -> list[str]:
    import pandas as pd

    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix == ".csv":
        df = pd.read_csv(path)
    else:
        df = pd.read_json(path, lines=path.suffix == ".jsonl")
    for col in ("text", "prompt"):
        if col in df:
            return df[col].astype(str).tolist()
    raise SystemExit(f"{path}: needs a 'text' or 'prompt' column")


def cmd_data(args) -> None:
    from . import data
    from .features import cached_embeddings

    study = data.prepare(args.data_dir)
    summary = data.model_summary(args.data_dir / "routerbench_long.parquet")
    args.results.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.results / "models.csv", index=False, float_format="%.6g")
    tiers = data.choose_tiers(summary)
    if tiers != data.TIERS:
        print(f"warning: the tier rule now picks {tiers}, the code pins {data.TIERS}", file=sys.stderr)
    n_bench, n_clusters = study.benchmark.nunique(), study.cluster.nunique()
    print(f"study set: {len(study)} prompts, {n_bench} benchmarks, {n_clusters} near-duplicate clusters")
    if not args.no_embed:
        emb = cached_embeddings(study.text.tolist(), args.data_dir / "embeddings.npz")
        print(f"embeddings: {emb.shape}")


def cmd_eval(args) -> None:
    from .evaluate import run

    run(args.stage, args.data_dir, args.results)


def cmd_train(args) -> None:
    from .evaluate import load
    from .ops import save, train_router

    study, emb = load(args.data_dir, embeddings=not args.no_embed)
    fk = {"use_knn": False} if args.no_neighbours else None
    router = train_router(study, emb, model_name=args.model, calibration=args.calibration, max_drop=args.max_drop, feature_kwargs=fk)
    save(router, args.out)
    print(json.dumps({"artifact": str(args.out), "version": router.version, "schema": router.schema, "threshold": router.threshold,
                      **router.notes}, indent=2))


def cmd_serve(args) -> None:
    import uvicorn

    from .api import create_app
    from .ops import load

    uvicorn.run(create_app(load(args.model)), host=args.host, port=args.port)


def cmd_drift(args) -> int:
    from .ops import batch_frame, drift_report, load

    router = load(args.model)
    report = drift_report(router.reference, batch_frame(router, _texts_from(args.batch)))
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    return 1 if report["alerts"] else 0


def cmd_route(args) -> None:
    from .ops import load

    print(json.dumps(load(args.model).route([args.prompt])[0], indent=2))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="routecal", description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--results", type=Path, default=Path("results"))
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("data", help="download RouterBench (pinned), convert to Parquet, build the study table and embeddings")
    d.add_argument("--no-embed", action="store_true")
    d.set_defaults(fn=cmd_data)

    e = sub.add_parser("eval", help="run the experiments and write results/")
    stages = ["all", "leakage", "lobo", "headline", "grouped", "ablation", "explain", "drift", "plot", "report"]
    e.add_argument("--stage", default="all", choices=stages)
    e.set_defaults(fn=cmd_eval)

    t = sub.add_parser("train", help="fit the served router on every study row")
    t.add_argument("--model", default="lgbm", choices=["logreg", "hgb", "lgbm", "xgb"])
    t.add_argument("--calibration", default="isotonic", choices=["platt", "isotonic"])
    t.add_argument("--max-drop", type=float, default=0.01, help="accuracy drop vs always-frontier the threshold may cost")
    t.add_argument("--no-embed", action="store_true", help="structural + tf-idf features only; serves without torch")
    t.add_argument("--no-neighbours", action="store_true",
                   help="leave out the neighbour-difficulty feature (it hurt on held-out benchmarks; saves ~42 MB)")
    t.add_argument("--out", type=Path, default=Path("artifacts/router.joblib"))
    t.set_defaults(fn=cmd_train)

    s = sub.add_parser("serve", help="serve POST /route")
    s.add_argument("--model", type=Path, default=Path("artifacts/router.joblib"))
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)

    r = sub.add_parser("drift", help="PSI / KS of a batch of prompts against the training reference; exit 1 on an alert")
    r.add_argument("batch", type=Path, help=".parquet, .csv, .json or .jsonl with a 'text' or 'prompt' column")
    r.add_argument("--model", type=Path, default=Path("artifacts/router.joblib"))
    r.add_argument("--out", type=Path)
    r.set_defaults(fn=cmd_drift)

    q = sub.add_parser("route", help="route one prompt")
    q.add_argument("prompt")
    q.add_argument("--model", type=Path, default=Path("artifacts/router.joblib"))
    q.set_defaults(fn=cmd_route)

    args = p.parse_args(argv)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
