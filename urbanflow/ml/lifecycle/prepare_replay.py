"""Build sealed region counts from coordinate-bearing trips with availability logs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances_argmin

from ml.lifecycle.benchmark import sha, write

FIELDS = ("pickup_longitude", "pickup_latitude", "dropoff_longitude", "dropoff_latitude",
          "fare_amount", "trip_distance")
LIMITS = ((-74.05, -73.70), (40.60, 40.85), (-74.05, -73.70), (40.60, 40.85),
          (.50, 81.00), (.25, 24.43))


def explicit_utc(series):
    if not series.astype(str).str.contains(r"(?:Z|[+-]\d\d:\d\d)$").all():
        raise ValueError("Input times need explicit offsets.")
    return pd.to_datetime(series, utc=True, format="mixed", errors="raise")


def prepare(trips, seals, geo):
    required = {"trip_id", "pickup_at", "dropoff_at", "available_at", *FIELDS}
    if missing := required - set(trips.columns):
        raise ValueError(f"Coordinate and trip availability fields required: {sorted(missing)}")
    if trips.trip_id.isna().any() or trips.trip_id.astype(str).str.strip().eq("").any():
        raise ValueError("Stable trip IDs are required.")
    trips = trips[list(sorted(required))].drop_duplicates().copy()
    if trips.trip_id.duplicated().any():
        raise ValueError("Conflicting records for the same trip ID.")
    for key in ("pickup_at", "dropoff_at", "available_at"):
        trips[key] = explicit_utc(trips[key])
    if (trips.dropoff_at < trips.pickup_at).any() or (trips.available_at < trips.dropoff_at).any():
        raise ValueError("Trip times must be ordered pickup, dropoff, availability.")
    seals = seals[["event_time", "sealed_at"]].copy()
    seals["event_time"] = explicit_utc(seals.event_time)
    seals["sealed_at"] = explicit_utc(seals.sealed_at)
    event = seals.event_time
    if seals.empty or event.duplicated().any() or (event.dt.floor("15min") != event).any() or (
        seals.sealed_at < event+pd.Timedelta(minutes=15)
    ).any():
        raise ValueError("Seals must describe distinct aligned bins and follow bin closure.")
    trips["event_time"] = trips.pickup_at.dt.floor("15min")
    joined = trips.merge(seals, on="event_time", how="left", validate="many_to_one")
    if joined.sealed_at.isna().any() or (joined.available_at > joined.sealed_at).any():
        raise ValueError("Every source trip must have a bin seal on or after its availability.")
    keep = np.ones(len(joined), dtype=bool)
    for field, (minimum, maximum) in zip(FIELDS, LIMITS):
        keep &= pd.to_numeric(joined[field], errors="raise").between(minimum, maximum).to_numpy()
    retained = joined.loc[keep].copy()
    seal_index = pd.DatetimeIndex(seals.event_time)
    wide = np.zeros((len(seals), 30), dtype=np.int64)
    if not retained.empty:
        coordinates = retained[["pickup_longitude", "pickup_latitude"]].to_numpy(dtype=float)
        regions = pairwise_distances_argmin((coordinates-np.asarray(geo["mean"]))/geo["scale"],
                                           np.asarray(geo["centers"]))
        np.add.at(wide, (seal_index.get_indexer(retained.event_time), regions), 1)
    return [
        dict(event_time=event.isoformat(), available_at=sealed.isoformat(), counts=row.tolist())
        for event, sealed, row in zip(seals.event_time, seals.sealed_at, wide)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trips", type=Path, required=True)
    parser.add_argument("--seals", type=Path, required=True)
    parser.add_argument("--geography", type=Path, required=True)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    bins = prepare(pd.read_csv(args.trips, dtype={"trip_id": str}), pd.read_csv(args.seals),
                   json.loads(args.geography.read_text()))
    write(args.out, dict(batch_id=args.batch_id, bins=bins, source=dict(
        trip_input_sha256=sha(args.trips), source_seal_sha256=sha(args.seals),
        geography_sha256=sha(args.geography), availability="source_seals",
        target="retained_completed_yellow_taxi_pickups_fixed_kmeans_30",
    )))


if __name__ == "__main__":
    main()
