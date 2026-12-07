from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

from ml.lifecycle.benchmark import fit_offsets
from ml.lifecycle.prepare_replay import prepare


def test_calibration_refuses_probable_future_labels():
    starts = pd.DatetimeIndex(["2016-04-02T00:00:00+00:00"])
    baseline = np.full((1, 48, 30), 4.)
    fold = dict(origins=starts, baseline=baseline, actual=baseline+2)
    with pytest.raises(ValueError, match="labels must all close"):
        fit_offsets([fold], [1, 48], starts[0]+pd.Timedelta(hours=11, minutes=45))
    np.testing.assert_array_equal(
        fit_offsets([fold], [1, 48], starts[0]+pd.Timedelta(hours=12)), np.ones((48, 30))
    )


def test_raw_trip_adapter_preserves_trip_ids_and_checks_post_trip_availability():
    root = Path(__file__).resolve().parents[2]
    geography = json.loads((root/"artifacts/advanced_20261102/geography.json").read_text())
    trip = dict(trip_id="1", pickup_at="2016-07-01T00:04:00-04:00",
                dropoff_at="2016-07-01T00:20:00-04:00", available_at="2016-07-01T00:30:00-04:00",
                pickup_longitude=-73.985, pickup_latitude=40.75, dropoff_longitude=-73.97,
                dropoff_latitude=40.75, fare_amount=10, trip_distance=2)
    trips = pd.DataFrame([trip, trip, dict(trip, trip_id="2"), dict(trip, trip_id="3", fare_amount=200)])
    seals = pd.DataFrame([dict(event_time="2016-07-01T00:00:00-04:00", sealed_at="2016-07-01T00:35:00-04:00"),
                          dict(event_time="2016-07-01T00:15:00-04:00", sealed_at="2016-07-01T00:40:00-04:00")])
    first, second = prepare(trips, seals, geography)
    assert sum(first["counts"]) == 2
    assert sum(second["counts"]) == 0
    assert first["available_at"] == "2016-07-01T04:35:00+00:00"
    seals.loc[0, "sealed_at"] = "2016-07-01T00:25:00-04:00"
    with pytest.raises(ValueError, match="on or after its availability"):
        prepare(trips, seals, geography)
