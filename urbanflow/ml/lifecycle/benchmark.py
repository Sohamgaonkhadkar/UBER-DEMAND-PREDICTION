"""Evaluate post-recursion calibration on aligned, out-of-fold v4 forecast paths."""
import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter_ns

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA = ROOT / "artifacts/v4_20261102"
MONTHS = ("2016-03", "2016-04", "2016-05")
CANDIDATES = {"region_median": [48], "region_lead_median": [1, 4, 12, 24, 48]}
STEP = pd.Timedelta(minutes=15)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def xgboost_distribution():
    try:
        return "xgboost", version("xgboost")
    except PackageNotFoundError:
        return "xgboost-cpu", version("xgboost-cpu")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def fold(data, month):
    archive = data / f"development_complete_{month}.npz"
    origin_file = data / f"origins_{month}.json"
    with np.load(archive, allow_pickle=False) as arrays:
        actual, baseline, seasonal = (arrays[k].astype(float) for k in ("actual", "calendar_feedback", "seasonal_weekly"))
    origins = pd.DatetimeIndex(pd.to_datetime(json.loads(origin_file.read_text()), utc=True))
    local = origins.tz_convert("America/New_York")
    if not len(origins) or len(origins) != len(actual) or (origins[1:] - origins[:-1] < 48*STEP).any():
        raise ValueError("Evaluation origins must be aligned, ordered and nonoverlapping.")
    if any(date.strftime("%Y-%m") != month for date in local) or any(
        date != date.floor("15min") for date in origins
    ):
        raise ValueError("Origins must be quarter-hour aligned and in the named fold.")
    for values in (actual, baseline, seasonal):
        if values.shape != (len(origins), 48, 30) or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Expected aligned finite nonnegative 48 by 30 paths.")
    return dict(month=month, actual=actual, baseline=baseline, seasonal=seasonal, origins=origins,
                files={path.name: sha(path) for path in (archive, origin_file)})


def fit_offsets(folds, bins, before):
    if any(chunk["origins"][-1] + 48*STEP > before for chunk in folds):
        raise ValueError("Calibration labels must all close by the next forecast origin.")
    residual = np.concatenate([chunk["actual"] - chunk["baseline"] for chunk in folds])
    blocks = []
    start = 0
    for stop in bins:
        # Fixed shrinkage reduces sensitivity to noisy region/lead medians.
        median = 0.5 * np.median(residual[:, start:stop], axis=(0, 1))
        blocks.append(np.tile(median, (stop-start, 1)))
        start = stop
    return np.concatenate(blocks)


def predict(base, offsets):
    return np.maximum(0, base + offsets)


def metrics(actual, prediction):
    delta = prediction - actual
    volume = float(actual.sum())
    return dict(points=actual.size, volume=volume, mae=float(np.abs(delta).mean()),
                wape=100*float(np.abs(delta).sum())/volume if volume else None,
                bias=100*float(delta.sum())/volume if volume else None)


def paired_ci(actual, base, predicted, folds):
    volume, gain = np.zeros(1000), np.zeros(1000)
    rng = np.random.default_rng(42)
    blocks = np.cumsum([0] + folds)
    for start, stop in zip(blocks[:-1], blocks[1:]):
        size = stop - start
        width = min(3, size)
        draws = rng.integers(start, stop-width+1, (1000, (size+width-1)//width))
        index = (draws[:, :, None] + np.arange(width)).reshape(1000, -1)[:, :size]
        volume += actual.sum(axis=(1, 2))[index].sum(axis=1)
        error_gain = (np.abs(actual-base)-np.abs(actual-predicted)).sum(axis=(1, 2))
        gain += error_gain[index].sum(axis=1)
    return np.quantile(100*gain/volume, [.025, .975]).tolist()


def diagnostics(actual, baseline, origins, volume_cuts):
    utc = origins.tz_localize(None).to_numpy(dtype="datetime64[ns]")
    hours = (utc[:, None] + np.arange(48)*np.timedelta64(15, "m")).reshape(-1)
    hours = pd.DatetimeIndex(hours, tz="UTC").tz_convert("America/New_York").hour.to_numpy().reshape(-1, 48)
    peak = np.isin(hours, [7, 8, 9, 16, 17, 18, 19])
    band = np.digitize(actual, volume_cuts)
    return dict(
        regions=[dict(region=r, **metrics(actual[:, :, r], baseline[:, :, r])) for r in range(30)],
        volume=[dict(band=b, **metrics(actual[band == b], baseline[band == b])) for b in range(3)],
        volume_cut_counts=volume_cuts.tolist(),
        peak=metrics(actual[peak], baseline[peak]),
        other=metrics(actual[~peak], baseline[~peak]),
    )


def record(actual, predicted, baseline, fold_sizes):
    return dict(overall=metrics(actual, predicted), first=metrics(actual[:, 0], predicted[:, 0]),
                at_lead=[dict(lead=h+1, **metrics(actual[:, h], predicted[:, h])) for h in range(48)],
                paired_12h_gain_95ci=paired_ci(actual, baseline, predicted, fold_sizes))


def run(data, serving_bundle, out, fixture=False):
    out.mkdir(parents=True, exist_ok=False)
    folders = [fold(data, month) for month in MONTHS]
    if fixture:
        for chunk in folders:
            for k in ("actual", "baseline", "seasonal", "origins"):
                chunk[k] = chunk[k][:4]
    split = [dict(month=f["month"], first=f["origins"][0].isoformat(),
                  last=f["origins"][-1].isoformat(), labels_end_exclusive=(f["origins"][-1]+48*STEP).isoformat(),
                  origins=len(f["origins"]), fingerprints=f["files"]) for f in folders]
    trials = {name: [] for name in CANDIDATES}
    for i in (1, 2):
        part = folders[i]
        for name, bins in CANDIDATES.items():
            weights = fit_offsets(folders[:i], bins, part["origins"][0])
            predictions = predict(part["baseline"], weights)
            trials[name].append((predictions, weights))
    parts = folders[1:]
    actual, baseline, seasonal = (np.concatenate([f[k] for f in parts]) for k in ("actual", "baseline", "seasonal"))
    fold_sizes = [len(f["origins"]) for f in parts]
    origins = parts[0]["origins"].append(parts[1]["origins"])
    comparisons = {"v4": baseline, "seasonal_weekly": seasonal,
                   **{n: np.concatenate([p for p, _ in paths]) for n, paths in trials.items()}}
    report = dict(scope="development_fixture" if fixture else "spent_chronological_development",
                  splits=split, paired_origins=len(origins),
                  diagnostics=diagnostics(actual, baseline, origins, np.quantile(folders[0]["actual"], [.33, .67])),
                  scores={n: record(actual, p, baseline, fold_sizes) for n, p in comparisons.items()},
                  by_fold={f["month"]: {n: metrics(f["actual"], p) for n, p in
                           {"v4": f["baseline"], "seasonal_weekly": f["seasonal"],
                            **{n: paths[i][0] for n, paths in trials.items()}}.items()} for i, f in enumerate(parts)})
    frozen = json.loads((serving_bundle/"manifest.json").read_text())["sha256"]
    for file in ("candidate_v4.joblib", "geography.json", "feature_schema.json"):
        if sha(serving_bundle/file) != frozen[file]:
            raise ValueError("Serving bundle differs from its frozen manifest.")
    research_artifacts = {"candidate_v4.joblib": data/"candidate_v4.joblib",
                          "geography.json": data.parent/"advanced_20261102/geography.json",
                          "feature_schema.json": data/"feature_schema.json"}
    if any(sha(path) != frozen[name] for name, path in research_artifacts.items()):
        raise ValueError("Training and serving frozen artifacts must match.")
    contract = dict(version=1, target="retained_completed_yellow_taxi_pickups_fixed_kmeans_30",
                    timezone="America/New_York", regions=30, horizon=48, step_minutes=15,
                    base_sha256=frozen["candidate_v4.joblib"], geography_sha256=frozen["geography.json"],
                    feature_schema_sha256=frozen["feature_schema.json"])
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    report["provenance"] = dict(code_revision=revision, implementation_sha256=sha(Path(__file__)),
                                base_sha256=contract["base_sha256"], geography_sha256=contract["geography_sha256"],
                                feature_schema_sha256=contract["feature_schema_sha256"])
    report["artifacts"] = {}
    fit_end = folders[-1]["origins"][-1] + 48*STEP
    for name, bins in CANDIDATES.items():
        offsets = fit_offsets(folders, bins, fit_end)
        latency = []
        for _ in range(3):
            for path in baseline:
                start = perf_counter_ns()
                predict(path, offsets)
                latency.append((perf_counter_ns() - start)/1e6)
        configuration = dict(method=name, lead_groups=bins, median_shrinkage=.5, seed=42)
        fingerprints = [f["files"] for f in folders]
        run_info = dict(
            code_revision=revision, implementation_sha256=sha(Path(__file__)),
            environment=dict(python=platform.python_version(), platform=platform.platform(),
                             packages=dict([xgboost_distribution(), *((name, version(name)) for name in ("numpy", "pandas", "scikit-learn"))])),
            configuration=configuration, splits=split, fit_end_exclusive=fit_end.isoformat(),
            data_fingerprint=hashlib.sha256(canonical(fingerprints).encode()).hexdigest(),
            feature_schema=json.loads((serving_bundle/"feature_schema.json").read_text())["feature_columns"],
            evidence="spent_chronological_development", metrics=dict(
                first=report["scores"][name]["first"], overall=report["scores"][name]["overall"]),
        )
        run_id = hashlib.sha256(canonical(run_info).encode()).hexdigest()[:16]
        run_info["run_id"] = run_id
        package = dict(model_id=f"{name}_{run_id}", type="v4_additive",
                       scope="fixture" if fixture else "historical", contract=contract,
                       run=run_info, offsets=offsets.tolist())
        filename = out/f"{name}.json"
        write(filename, package)
        report["artifacts"][name] = dict(filename=filename.name, model_id=package["model_id"],
                                          canonical_sha256=hashlib.sha256(canonical(package).encode()).hexdigest(),
                                          file_sha256=sha(filename), calibration_p95_ms=float(np.quantile(latency, .95)))
    write(out/"development.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--serving-bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fixture", action="store_true")
    args = parser.parse_args()
    report = run(args.data, args.serving_bundle, args.out, args.fixture)
    print(json.dumps({name: scores["overall"] for name, scores in report["scores"].items()}, indent=2))


if __name__ == "__main__":
    main()
