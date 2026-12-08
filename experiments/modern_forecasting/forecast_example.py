"""Generate a calendar-only research forecast with explicit vintage and valid times."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from benchmark import FEATURES, MODELS, Study, hash_file, ny_stamp


def project(root: Path, issued: pd.Timestamp, start: pd.Timestamp, steps: int, location: int, observed: bool = False) -> dict:
    if issued.tzinfo is None or start.tzinfo is None:
        raise ValueError("Issue and start must include an explicit timezone offset")
    cutoff, start = ny_stamp(issued), ny_stamp(start)
    if (not 1 <= steps <= 48 or start.minute % 15 != 0 or
            any((start.second, start.microsecond, start.nanosecond))):
        raise ValueError("Use a quarter-hour start and between 1 and 48 steps")
    if start < cutoff:
        raise ValueError("The first valid time must be at or after issuance")
    final_day = (cutoff.tz_localize(None).normalize() + pd.DateOffset(months=6)).date()
    if start.date() > final_day:
        raise ValueError("The start date must be within six calendar months of issuance")

    protocol_path = root / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    if cutoff < ny_stamp(protocol["final_choice_as_of"]):
        raise ValueError("The benchmark estimator was selected after the requested issue time")
    fit = root / "results/development_frozen.json"
    selection = json.loads(fit.read_text())
    if selection["protocol_sha256"] != hash_file(protocol_path):
        raise ValueError("Protocol changed since development was frozen")
    selected = selection["selected"]
    model_path = root / "results/study_estimators.joblib"
    study = Study(root)
    if observed:
        study.adopt_observed_snapshot(cutoff)
    if location not in study.lookup.index:
        raise ValueError("Use a TLC pickup zone ID from 2 to 263")
    zone_index = int(np.flatnonzero(study.zones == location)[0])
    times = pd.date_range(start, periods=steps, freq="15min")
    wall_time = times.tz_localize(None)
    periods = wall_time.to_period("M")
    outputs = np.zeros(steps)
    model = None
    if selected in MODELS:
        if selection["estimator_bundle_sha256"] != hash_file(model_path):
            raise ValueError("Estimator bundle changed since development was frozen")
        model = joblib.load(model_path)[selected]
    for month in periods.unique():
        select = periods == month
        baselines, grid = study.features(wall_time[select], cutoff)
        if model is None:
            outputs[select] = baselines[selected][:, zone_index]
        elif selected == "lightgbm_poisson":
            outputs[select] = model.booster_.predict(grid[:, zone_index], num_threads=1)
        else:
            outputs[select] = model.predict(grid[:, zone_index].reshape(-1,len(FEATURES)))
    assert np.isfinite(outputs).all() and (outputs >= 0).all()
    available = study.eligible(cutoff)
    return {
        "mode":"modern_yellow_taxi_research",
        "model":selected,
        "benchmark_selection_sha256":hash_file(fit),
        "source_manifest_sha256":hash_file(root / "metadata/source_manifest.json"),
        "artifact_sha256":hash_file(model_path) if model is not None else None,
        "location_id":location, "zone":study.lookup.loc[location,"Zone"],
        "issued_at":cutoff.isoformat(), "latest_eligible_trip_month":str(available[-1]),
        "availability_mode":"verified_download_snapshot" if observed else "conservative_publication_schedule",
        "earliest_future_start_local":cutoff.tz_convert("UTC").ceil("15min").tz_convert(cutoff.tz).isoformat(),
        "maximum_start_date_local":str(final_day), "weather_used":False,
        "prediction_intervals_available":False,
        "steps":[{"valid_at":when.isoformat(),"expected_yellow_taxi_pickups":round(float(value),4)}
                 for when,value in zip(times,outputs)],
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--issued-at",required=True)
    parser.add_argument("--start",required=True)
    parser.add_argument("--steps",type=int,default=48)
    parser.add_argument("--location-id",type=int,required=True)
    parser.add_argument("--use-observed-releases",action="store_true",
                        help="Use the verified download snapshot after its recorded acquisition time.")
    args = parser.parse_args()
    result = project(args.root,pd.Timestamp(args.issued_at),pd.Timestamp(args.start),
                     args.steps,args.location_id,args.use_observed_releases)
    print(json.dumps(result,indent=2))
