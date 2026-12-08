"""Freeze the selected method and its current parameters before fresh data exists."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib import import_module
import json
from pathlib import Path

import joblib

from models import DISTANCES, Experiment, aggregate_study, ny_stamp
from benchmark import Study, hash_file
from run_study import gate, select

HERE=Path(__file__).resolve().parent
SOURCE_FILES=["protocol.json","models.py","run_study.py","geography.py","freeze.py","select_route.py","../benchmark.py","../prepare_data.py"]


def run(data, geography, development, out):
    protocol=json.loads((HERE/"protocol.json").read_text())
    checked=json.loads(development.read_text())
    if checked["evidence"] != "development" or checked["months"] != protocol["development_months"]:
        raise ValueError("A frozen candidate must come from the registered development study")
    manifest=json.loads((data/"metadata/source_manifest.json").read_text())
    if any(r["month"] > "2026-10" for r in manifest["months"]):
        raise ValueError("The freeze process may not access later TLC months")
    candidate=select(checked["scores"],protocol["primary_gate"])
    routing=checked["borough_routing"]
    assert candidate==checked["candidate"]
    study=Study(data)
    cutoff=ny_stamp(datetime.now(timezone.utc).isoformat())
    study.adopt_observed_snapshot(cutoff)
    shape=json.loads(geography.read_text())
    thirty,_=aggregate_study(study,shape)
    artifacts,training={},{}
    out.mkdir(parents=True,exist_ok=True)
    for name,panel in [("262",study),("30_direct",thirty)]:
        experiment=Experiment(panel)
        fit=experiment.fit(cutoff)
        if routing:
            for distance in DISTANCES:
                experiment.calibrate_guarded(fit,distance,routing)
        file=out/f"frozen-{name}.joblib"
        joblib.dump(fit,file,compress=3)
        artifacts[name]=hash_file(file)
        training[name]={"fit_months":fit.fit_months,"calibration_months":fit.calibration_months}
    month_hashes={row["month"]:row["sha256"] for row in manifest["months"]}
    panels={month:hash_file(data/"panel"/f"{month}.npz") for month in month_hashes}
    lookup=data/"metadata/taxi_zone_lookup.csv"
    if hash_file(lookup)!=manifest["lookup_sha256"]:
        raise ValueError("TLC lookup SHA-256 differs from its source manifest")
    for r in manifest["months"]:
        if hash_file(data/"raw"/f"yellow_{r['month']}.parquet")!=r["sha256"]:
            raise ValueError(f"TLC raw input failed its hash check: {r['month']}")
    freeze={"candidate":candidate,"borough_routing":routing,"parameter_cutoff":cutoff.isoformat(),
            "frozen_at":datetime.now(timezone.utc).isoformat(),
            "development_sha256":hash_file(development),"geography_sha256":hash_file(geography),
            "source_code_sha256":{file:hash_file(HERE/file) for file in SOURCE_FILES},
            "trip_file_sha256":month_hashes,"historical_panel_sha256":panels,
            "lookup_sha256":manifest["lookup_sha256"],
            "fit_artifacts":artifacts,"training":training,
            "runtime":{key:import_module(key).__version__ for key in ["numpy","pandas","scipy","xgboost","joblib"]},
            "development_gate_diagnostic":gate(checked["scores"],candidate,protocol["primary_gate"]),
            "fresh_gate":{"status":"not_run","required_months":protocol["fresh_review_months"],
                          "latest_catalog_month_checked":"2026-10","policy":protocol["primary_gate"]}}
    (out/"frozen_candidate.json").write_text(json.dumps(freeze,indent=2)+"\n")
    print("Frozen",candidate,"at",freeze["frozen_at"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,required=True)
    cli.add_argument("--geography",type=Path,required=True)
    cli.add_argument("--development",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    run(args.data,args.geography,args.development,args.output)
