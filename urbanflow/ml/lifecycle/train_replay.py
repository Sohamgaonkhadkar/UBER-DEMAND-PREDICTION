"""Fit a registered candidate from complete, exported historical replay outcomes."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import pandas as pd

from ml.lifecycle.benchmark import ROOT, STEP, canonical, fit_offsets, metrics, predict, sha, write


def train(payload, schema):
    examples = payload["examples"]
    computed = hashlib.sha256(canonical(examples).encode()).hexdigest()
    if computed != payload["data_fingerprint"] or len(examples) < 3:
        raise ValueError("At least three verified replay examples are required.")
    origins = pd.DatetimeIndex(pd.to_datetime([e["origin"] for e in examples], utc=True))
    labels_available = pd.DatetimeIndex(pd.to_datetime([e["labels_available_at"] for e in examples], utc=True))
    cutoff = pd.Timestamp(payload["exported_as_of"])
    if (origins[1:]-origins[:-1] < 48*STEP).any() or (labels_available < origins+48*STEP).any() or (
        labels_available > cutoff
    ).any():
        raise ValueError("Training requires nonoverlapping, closed and available label windows.")
    baseline, actual = (np.asarray([e[key] for e in examples], dtype=float) for key in ("baseline", "actual"))
    if any(x.shape != (len(origins), 48, 30) or not np.isfinite(x).all() or (x < 0).any()
           for x in (baseline, actual)):
        raise ValueError("Replay export contains invalid paths.")
    bins = [1, 4, 12, 24, 48]
    offsets = fit_offsets([dict(actual=actual, baseline=baseline, origins=origins)], bins, cutoff)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    run = dict(code_revision=revision, implementation_sha256=sha(Path(__file__)),
               data_fingerprint=computed, fit_end_exclusive=cutoff.isoformat(),
               split=dict(first=origins[0].isoformat(), last=origins[-1].isoformat(), origins=len(origins),
                          latest_label_availability=labels_available.max().isoformat()),
               environment=dict(python=platform.python_version(), numpy=version("numpy"), pandas=version("pandas")),
               feature_schema=schema, configuration=dict(lead_groups=bins, shrinkage=.5),
               metrics=dict(scope="in_sample_training_only", v4=metrics(actual, baseline),
                            candidate=metrics(actual, predict(baseline, offsets))))
    run["run_id"] = hashlib.sha256(canonical(run).encode()).hexdigest()[:16]
    return dict(type="v4_additive", model_id=f"replay_calibration_{run['run_id']}", scope=payload["scope"],
                contract=payload["contract"], run=run, offsets=offsets.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--feature-schema", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="Write artifact checksums, training provenance and metrics.")
    args = parser.parse_args()
    payload = json.loads(args.export.read_text())
    if sha(args.feature_schema) != payload["contract"]["feature_schema_sha256"]:
        raise ValueError("Training feature schema differs from the replay model.")
    package = train(payload, json.loads(args.feature_schema.read_text())["feature_columns"])
    write(args.out, package)
    manifest = dict(model_id=package["model_id"], artifact=args.out.name, file_sha256=sha(args.out),
        artifact_sha256=hashlib.sha256(canonical(package).encode()).hexdigest(),
        scope=package["scope"], type=package["type"], contract=package["contract"], run=package["run"])
    if args.manifest:
        write(args.manifest, manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
