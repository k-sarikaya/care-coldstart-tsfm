#!/usr/bin/env python
"""A3-pilot: in-context Chronos-2 normal-behaviour model against two baselines on one farm.

Needs the A2 outputs (results/03_protocol/file_versions.csv) and, for chronos2, a GPU and
`pip install chronos-forecasting==2.3.2`. Exits with status 1 if a leakage check fails."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from care_coldstart.config import load_dataset_cfg, load_paths, load_pilot_cfg, load_protocol_cfg  # noqa: E402
from care_coldstart.pilot import Chronos2Nbm, GbmNbm, IsolationNbm, decide, prepare, run_pilot  # noqa: E402
from care_coldstart.pilot_report import build_report  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", help="restrict to these dataset ids (smoke test)")
    ap.add_argument("--histories", nargs="*", help="override pilot.histories")
    ap.add_argument("--limit", type=int, help="use only the first N datasets (smoke test)")
    ap.add_argument("--allow-cpu", action="store_true", help="run Chronos-2 on CPU (very slow)")
    ap.add_argument("--no-chronos", action="store_true", help="run the two baselines only")
    ap.add_argument("--out", default="04_pilot")
    args = ap.parse_args()

    paths, cfg, pcfg, pilot = load_paths(), load_dataset_cfg(), load_protocol_cfg(), load_pilot_cfg()
    if args.histories:
        pilot["histories"] = args.histories
    results = paths["RESULTS_ROOT"]
    prep = prepare(paths["CACHE_ROOT"], cfg, pcfg, pilot, results)
    if str(pcfg["source_pool"].get("version_rule", "all")) == "majority" and not prep.versions_applied:
        print("results/03_protocol/file_versions.csv missing: run scripts/03_coldstart_protocol.py first")
        return 1
    print(f"farm {prep.farm}: {len(prep.datasets)} datasets, {len(prep.targets)} targets, "
          f"{len(prep.covariates)} covariates, "
          f"{sum(1 for f, _ in prep.excluded if f == prep.farm)} files kept out of the source pool")
    datasets = args.datasets
    if args.limit:
        datasets = prep.datasets[: args.limit]
    print(f"datasets: {datasets or prep.datasets}")

    seed = int(pilot["seed"])
    factories = {}
    if not args.no_chronos:
        import torch
        from chronos import Chronos2Pipeline

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu" and not args.allow_cpu:
            print("NO GPU: switch the Colab runtime to a GPU (Runtime > Change runtime type), or pass --allow-cpu")
            return 1
        pipeline = Chronos2Pipeline.from_pretrained(pilot["chronos"]["model_id"], device_map=device)
        ch = pilot["chronos"]
        factories["chronos2"] = lambda: Chronos2Nbm(pipeline, horizon=int(ch["horizon_steps"]),
                                                    max_context=int(pilot["context"]["max_context_steps"]),
                                                    batch_size=int(ch["batch_size"]))
    factories["gbm"] = lambda: GbmNbm(seed=seed)
    factories["iforest"] = lambda: IsolationNbm(seed=seed)

    def progress(dataset, label):
        print(f"  done {dataset} / {label}", flush=True)

    try:
        tables = run_pilot(prep, factories, datasets=datasets, progress=progress)
    except RuntimeError as err:
        print(f"LEAKAGE CHECK FAILED: {err}")
        return 1
    out = results / args.out
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    if "chronos2" in factories:
        decision = decide(tables["summary"], tables["events"], pilot)
        (out / "decision.json").write_text(json.dumps(decision, indent=2, default=float), encoding="utf-8")
    text = build_report(tables, pilot)
    print(text)
    (out / "report_pilot.md").write_text("```text\n" + text + "\n```\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
