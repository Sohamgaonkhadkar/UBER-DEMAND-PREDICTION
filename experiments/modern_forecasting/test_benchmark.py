from datetime import date

import holidays
import numpy as np
import pandas as pd
import pytest

from benchmark import Panel, Study, WEEK, ny_stamp, period, paired_interval
from prepare_data import ny_transition_days


def test_nyc_dst_transition_days():
    assert ny_transition_days(date(2026, 1, 1), date(2027, 1, 1)) == [
        date(2026, 3, 8), date(2026, 11, 1)
    ]


def test_rolling_and_fixed_vintage_ignore_late_snapshots():
    study = Study.__new__(Study)
    study.n_zones = 1
    study.lookup = pd.DataFrame({"Borough": ["Queens"], "Zone": ["JFK Airport"]})
    study.holidays = holidays.US(years=[2025, 2026], observed=True)
    study.panels = {}
    study.available = {}
    for month in pd.period_range("2025-04", "2026-06", freq="M"):
        ready = ny_stamp((month + 3).start_time)
        n = month.days_in_month * 96
        values = np.ones((n,1),dtype=np.float32) * month.month
        study.panels[month] = Panel(values, np.ones(n,dtype=bool),
                                   np.full((WEEK,1), month.month,dtype=np.float32),
                                   np.ones(WEEK,dtype=np.float32))
        study.available[month] = ready
    april = period("2026-04")
    study.available[april] = ny_stamp("2026-08-03T10:00:00-04:00")
    assert april not in study.eligible(ny_stamp("2026-08-03T09:59:59-04:00"))
    assert april in study.eligible(ny_stamp("2026-08-03T10:00:00-04:00"))
    targets = pd.date_range("2026-08-05", periods=48, freq="15min")
    may_vintage = ny_stamp("2026-05-01")
    august_vintage = ny_stamp("2026-08-01")
    fixed, fixed_x = study.features(targets, may_vintage)
    rolling, rolling_x = study.features(targets, august_vintage)
    study.panels[april].counts[:] = 10**6
    study.panels[april].weekly_sum[:] = 10**6
    for expected, expected_x, cutoff in [(fixed,fixed_x,may_vintage),(rolling,rolling_x,august_vintage)]:
        observed, observed_x = study.features(targets, cutoff)
        np.testing.assert_array_equal(observed_x,expected_x)
        for name, data in expected.items():
            np.testing.assert_array_equal(observed[name],data)
    assert not np.array_equal(fixed_x,rolling_x)


def test_paired_resampling_keeps_candidate_and_baseline_on_same_day():
    daily = {"actual":[10.,20.,30.,40.,50.,60.,70.],
             "selected":[1.,2.,3.,4.,5.,6.,7.],
             "baseline":[2.,4.,6.,8.,10.,12.,14.]}
    result = paired_interval(daily, "selected", "baseline")
    assert result["wape_gain_pp"] == 10.0
    assert result["interval_95_pp"] == [10.,10.]


def test_verified_publication_cannot_be_backdated():
    study = Study.__new__(Study)
    study.snapshot_completed_at = "2026-12-08T11:48:00+00:00"
    october = period("2026-10")
    study.available = {october:ny_stamp("2027-01-01")}
    with pytest.raises(ValueError):
        study.adopt_observed_snapshot(ny_stamp("2026-12-08T06:47:59-05:00"))
    assert october not in study.eligible(ny_stamp("2026-12-08T06:47:59-05:00"))
    cutoff = ny_stamp("2026-12-08T06:48:00-05:00")
    study.adopt_observed_snapshot(cutoff)
    assert october in study.eligible(cutoff)
