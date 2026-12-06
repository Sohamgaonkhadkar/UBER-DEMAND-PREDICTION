"""Fit a small direct residual booster on chronological out-of-fold v4 predictions."""
import argparse
import hashlib
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from xgboost import DMatrix, train

from ml.lifecycle import benchmark
from operations.direct import FEATURES, load, matrix, predict

PARAMETERS = dict(objective="reg:absoluteerror", tree_method="hist", max_depth=4, eta=.06,
                  min_child_weight=64, subsample=.85, colsample_bytree=.9, seed=42, nthread=2)
ROUNDS = 60
SHRINKAGE = .5


def fit(parts, before):
    if any(f["origins"][-1]+48*benchmark.STEP > before for f in parts):
        raise ValueError("Direct training requires fully closed labels before evaluation.")
    features = np.concatenate([matrix(f["baseline"], f["origins"]) for f in parts])
    residual = np.concatenate([(f["actual"]-f["baseline"]).ravel() for f in parts])
    return train(PARAMETERS, DMatrix(features, label=residual, feature_names=list(FEATURES), nthread=2),
                 num_boost_round=ROUNDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=benchmark.DEFAULT_DATA)
    parser.add_argument("--calibration-dir", type=Path, required=True,
                        help="A completed full calibration run using the same development archives.")
    args = parser.parse_args()
    output = args.calibration_dir
    report_path = output/"development.json"
    import json
    report = json.loads(report_path.read_text())
    if report["scope"] != "spent_chronological_development" or "direct_residual" in report["scores"]:
        raise ValueError("Choose a full, unevaluated calibration run directory.")
    folders = [benchmark.fold(args.data, month) for month in benchmark.MONTHS]
    if [f["files"] for f in folders] != [split["fingerprints"] for split in report["splits"]]:
        raise ValueError("Direct experiment inputs differ from the paired calibration evaluation.")
    evaluated, references, labels, latency, sizes = [], [], [], [], []
    for k in (1, 2):
        fold = folders[k]
        booster = fit(folders[:k], fold["origins"][0])
        predicted = predict(fold["baseline"], fold["origins"], booster, SHRINKAGE)
        for baseline, origin in zip(fold["baseline"], fold["origins"]):
            start = perf_counter_ns()
            predict(baseline[None, :, :], [origin], booster, SHRINKAGE)
            latency.append((perf_counter_ns()-start)/1e6)
        evaluated.append(predicted)
        references.append(fold["baseline"])
        labels.append(fold["actual"])
        sizes.append(len(predicted))
        report["by_fold"][fold["month"]]["direct_residual"] = benchmark.metrics(fold["actual"], predicted)
    record = benchmark.record(np.concatenate(labels), np.concatenate(evaluated), np.concatenate(references), sizes)
    report["scores"]["direct_residual"] = record
    reference_package = json.loads((output/"region_median.json").read_text())
    run = dict(reference_package["run"])
    run.pop("run_id")
    run.update(configuration=dict(params=PARAMETERS, rounds=ROUNDS, shrinkage=SHRINKAGE),
               implementation_sha256=benchmark.sha(Path(__file__)),
               runtime_features_sha256=benchmark.sha(Path(matrix.__code__.co_filename)),
               correction_features=list(FEATURES), metrics=dict(first=record["first"], overall=record["overall"]))
    run["run_id"] = hashlib.sha256(benchmark.canonical(run).encode()).hexdigest()[:16]
    final_cut = folders[-1]["origins"][-1]+48*benchmark.STEP
    booster = fit(folders, final_cut)
    serialized = bytes(booster.save_raw(raw_format="json")).decode()
    # Check the packed model against the fitted model without reopening eval labels.
    last = folders[-1]
    expected = predict(last["baseline"], last["origins"], booster, SHRINKAGE)
    np.testing.assert_array_equal(expected, predict(last["baseline"], last["origins"], load(serialized), SHRINKAGE))
    package = dict(model_id=f"direct_residual_{run['run_id']}", scope="historical", type="v4_direct_residual",
                   contract=reference_package["contract"], run=run, booster=serialized, shrinkage=SHRINKAGE,
                   correction_features=list(FEATURES))
    artifact = output/"direct_residual.json"
    benchmark.write(artifact, package)
    report["artifacts"]["direct_residual"] = dict(filename=artifact.name, model_id=package["model_id"],
        canonical_sha256=hashlib.sha256(benchmark.canonical(package).encode()).hexdigest(),
        file_sha256=benchmark.sha(artifact), calibration_p95_ms=float(np.quantile(latency, .95)))
    benchmark.write(report_path, report)
    print(json.dumps(dict(first=record["first"], overall=record["overall"],
                          paired_12h_gain_95ci=record["paired_12h_gain_95ci"]), indent=2))


if __name__ == "__main__":
    main()
