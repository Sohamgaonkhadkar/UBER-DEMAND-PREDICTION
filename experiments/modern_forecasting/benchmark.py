"""Run the frozen time-ordered NYC TLC feasibility benchmark."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import holidays
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

NY = ZoneInfo("America/New_York")
SLOTS = 96
WEEK = 7 * SLOTS
MODELS = ["poisson_glm", "xgboost_poisson", "lightgbm_poisson"]
BASELINES = ["seasonal_naive_52w", "recent_3m_profile", "prior_year_profile", "seasonal_blend"]
FEATURES = ["profile_recent_3m", "profile_recent_6m", "profile_prior_year",
            "profile_prior_band", "seasonal_naive_52w", "prior_scaled", "recent_ratio",
            "recent_zone_avg", "weekly_sin", "weekly_cos", "clock_sin", "clock_cos",
            "month_sin", "month_cos", "holiday", "adjacent_holiday", "is_weekend",
            "lag_missing", "is_airport", "bronx", "brooklyn", "manhattan", "queens", "staten_island"]
BOROUGHS = ["Bronx","Brooklyn","Manhattan","Queens","Staten Island"]
CONFIG = {
    "poisson_glm": {"alpha": 0.01, "max_iter": 90},
    "xgboost_poisson": {"objective":"count:poisson","tree_method":"hist","max_depth":6,
                       "learning_rate": 0.09,"n_estimators":120,"subsample":0.85,
                       "colsample_bytree":0.9,"random_state":312,"n_jobs":4,"max_bin":128},
    "lightgbm_poisson": {"objective":"poisson","num_leaves":48,"learning_rate":0.08,
                        "n_estimators":150,"min_child_samples":160,"max_bin":127,
                        "random_state":312,"n_jobs":4,"verbosity":-1,"force_col_wise":True},
}

def period(key: str) -> pd.Period:
    return pd.Period(key, freq="M")

def ny_stamp(value: str | pd.Timestamp) -> pd.Timestamp:
    t = pd.Timestamp(value)
    return t.tz_localize(NY) if t.tzinfo is None else t.tz_convert(NY)

def hash_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()

@dataclass
class Panel:
    counts: np.ndarray
    valid: np.ndarray
    weekly_sum: np.ndarray
    weekly_n: np.ndarray

class Study:
    def __init__(self, root: Path, manifest_path: Path | None = None) -> None:
        self.root = root
        manifest_path = manifest_path or root / "metadata/source_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        self.snapshot_completed_at = manifest.get("snapshot_completed_at")
        self.zones = np.array(manifest["zone_ids"])
        self.lookup = pd.read_csv(root / "metadata/taxi_zone_lookup.csv").set_index("LocationID").loc[self.zones]
        self.n_zones = len(self.zones)
        self.panels = {}
        self.available = {}
        self.source_sha256 = {}
        self.holidays = holidays.US(years=range(2024, 2029), observed=True)
        for row in manifest["months"]:
            month = period(row["month"])
            self.source_sha256[str(month)] = row["sha256"]
            self.available[month] = max(
                ny_stamp((month + 3).start_time), ny_stamp(row["object_last_modified_utc"])
            )
            with np.load(root / "panel" / f"{month}.npz") as archive:
                counts, valid = archive["counts"], archive["valid"]
                np.testing.assert_array_equal(archive["zone_ids"], self.zones)
            local = pd.date_range(month.start_time, periods=len(valid), freq="15min")
            index = local.day_of_week.to_numpy() * SLOTS + np.arange(len(valid)) % SLOTS
            means = np.zeros((WEEK, self.n_zones), dtype=np.float32)
            n = np.bincount(index[valid], minlength=WEEK).astype(np.float32)
            np.add.at(means, index[valid], counts[valid])
            self.panels[month] = Panel(counts, valid, means, n)

    def adopt_observed_snapshot(self, cutoff: pd.Timestamp) -> None:
        if self.snapshot_completed_at is None or cutoff < ny_stamp(self.snapshot_completed_at):
            raise ValueError("Verified publication can only be used from the recorded acquisition time")
        observed_at = ny_stamp(self.snapshot_completed_at)
        self.available = {month:min(ready,observed_at) for month,ready in self.available.items()}

    def eligible(self, cutoff: pd.Timestamp) -> list[pd.Period]:
        return [p for p, available in sorted(self.available.items()) if available <= cutoff]

    def profile(self, months: list[pd.Period]) -> np.ndarray:
        if not months:
            raise ValueError("No as-of eligible TLC months for the requested profile")
        total = sum(self.panels[p].weekly_sum for p in months)
        days = sum(self.panels[p].weekly_n for p in months)
        if (days == 0).any():
            raise ValueError("No coverage for a quarter-hour-of-week")
        return total / days[:, None]

    def features(self, targets: pd.DatetimeIndex, cutoff: pd.Timestamp) -> tuple[dict, np.ndarray]:
        # Targets are NY-local wall times. An issuance can carry distinct UTC offsets into this method.
        month = targets[0].to_period("M")
        assert (targets.to_period("M") == month).all()
        eligible = self.eligible(cutoff)
        latest = eligible[-3:]
        short = self.profile(latest)
        long = self.profile(eligible[-6:])
        year_prior = month - 12
        prior = self.profile([year_prior]) if year_prior in eligible else long
        seasonal_months = [p for p in [year_prior-1, year_prior, year_prior+1] if p in eligible]
        seasonal = self.profile(seasonal_months) if seasonal_months else prior
        paired = [p for p in latest if p-12 in eligible]
        if paired:
            recent_rate = self.profile(paired).mean(axis=0)
            last_year_rate = self.profile([p-12 for p in paired]).mean(axis=0)
            city_ratio = recent_rate.sum() / last_year_rate.sum()
            ratio = np.clip((recent_rate + 1.0 * city_ratio) / (last_year_rate + 1.0), 0.55, 1.65)
        else:
            ratio = np.ones(self.n_zones)
        quarter = (targets.hour * 4 + targets.minute // 15).to_numpy()
        week = targets.day_of_week.to_numpy() * SLOTS + quarter
        p0, p1, p2, p3 = short[week], long[week], prior[week], seasonal[week]
        scaled = p3 * ratio
        lag = np.full(p2.shape, np.nan, dtype=np.float32)
        lag_targets = targets - pd.Timedelta(days=364)
        lag_months = lag_targets.to_period("M")
        for previous in lag_months.unique():
            if previous in eligible:
                mask = lag_months == previous
                rows = ((lag_targets[mask] - previous.start_time) // pd.Timedelta(minutes=15)).to_numpy()
                fragment = self.panels[previous]
                lag[mask] = np.where(fragment.valid[rows, None], fragment.counts[rows], np.nan)
        missing = np.isnan(lag)
        lag = np.where(missing, p2, lag)
        baseline = {
            "seasonal_naive_52w": lag, "recent_3m_profile": p0, "prior_year_profile": p2,
            "seasonal_blend": (p0 + scaled) / 2,
        }
        f = np.empty((len(quarter), self.n_zones, len(FEATURES)), dtype=np.float32)
        for k, mat in enumerate([p0,p1,p2,p3,lag,scaled]):
            f[:, :, k] = np.log1p(mat)
        f[:, :, 6] = np.log(ratio)
        f[:, :, 7] = np.log1p(short.mean(axis=0))
        f[:, :, 8] = np.sin(2*np.pi*week/WEEK)[:, None]
        f[:, :, 9] = np.cos(2*np.pi*week/WEEK)[:, None]
        f[:, :, 10] = np.sin(2*np.pi*quarter/SLOTS)[:, None]
        f[:, :, 11] = np.cos(2*np.pi*quarter/SLOTS)[:, None]
        f[:, :, 12] = np.sin(2*np.pi*(month.month-1)/12)
        f[:, :, 13] = np.cos(2*np.pi*(month.month-1)/12)
        dates = targets.normalize()
        f[:, :, 14] = np.array([d.date() in self.holidays for d in dates])[:, None]
        f[:, :, 15] = np.array([
            (d-pd.Timedelta(days=1)).date() in self.holidays or
            (d+pd.Timedelta(days=1)).date() in self.holidays for d in dates
        ])[:, None]
        f[:, :, 16] = (targets.day_of_week.to_numpy() >= 5)[:, None]
        f[:, :, 17] = missing
        f[:, :, 18] = self.lookup.Zone.isin(["JFK Airport", "LaGuardia Airport"]).to_numpy()
        for index, borough in enumerate(BOROUGHS, start=19):
            f[:, :, index] = self.lookup.Borough.eq(borough).to_numpy()
        return baseline, f

    def training(self, months: list[pd.Period]) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(312)
        xs, ys = [], []
        for month in months:
            panel = self.panels[month]
            day = pd.date_range(month.start_time, periods=len(panel.valid), freq="15min")
            indexes = np.flatnonzero(panel.valid)
            sample = indexes.reshape(-1, 6)
            selected = sample[np.arange(len(sample)), rng.integers(0, 6, len(sample))]
            _, f = self.features(day[selected], ny_stamp(month.start_time))
            xs.append(f.reshape(-1,len(FEATURES)))
            ys.append(panel.counts[selected].reshape(-1))
        return np.concatenate(xs), np.concatenate(ys)

def blank_scores():
    return dict(ae=np.zeros(48), actual=np.zeros(48), se=np.zeros(48), err=np.zeros(48), n=np.zeros(48))

def metrics(ae, actual, se, err, n) -> dict:
    return dict(wape_pct=float(ae/actual*100), mae=float(ae/n), rmse=float(np.sqrt(se/n)), bias_pct=float(err/actual*100))

def score_months(study, estimators, months, fixed_cutoff=None):
    overall = {key: blank_scores() for key in BASELINES + MODELS}
    zone_errors = {key: np.zeros(study.n_zones) for key in BASELINES + MODELS}
    zone_actual = np.zeros(study.n_zones)
    month_rows, daily_rows, cutoff_rows = {}, {}, {}
    for month in months:
        panel = study.panels[month]
        dates = pd.date_range(month.start_time, periods=len(panel.valid), freq="15min")[panel.valid]
        targets = panel.counts[panel.valid].reshape(-1,48,study.n_zones).astype(np.float64)
        cutoff = fixed_cutoff if fixed_cutoff is not None else ny_stamp(month.start_time)
        elig = study.eligible(cutoff)
        cutoff_rows[str(month)] = dict(cutoff=cutoff.isoformat(), latest_eligible=str(elig[-1]))
        baseline, feature_grid = study.features(dates, cutoff)
        x = feature_grid.reshape(-1,len(FEATURES))
        predictions = dict(baseline)
        for key, model in estimators.items():
            if key == "lightgbm_poisson":
                pred = model.booster_.predict(x, num_threads=4)
            else:
                pred = model.predict(x)
            predictions[key] = pred.reshape(-1,study.n_zones)
        zone_actual += targets.sum(axis=(0,1))
        monthly = {}
        actual_lead = targets.sum(axis=(0,2))
        for key, values in predictions.items():
            assert np.isfinite(values).all() and (values >= 0).all()
            err = values.reshape(targets.shape) - targets
            ae = abs(err)
            ds = ae.sum(axis=(0,2))
            ss = np.square(err).sum(axis=(0,2))
            bs = err.sum(axis=(0,2))
            ns = len(targets) * study.n_zones
            zone_errors[key] += ae.sum(axis=(0,1))
            sums = overall[key]
            sums["ae"] += ds
            sums["actual"] += actual_lead
            sums["se"] += ss
            sums["err"] += bs
            sums["n"] += ns
            monthly[key] = metrics(ds.sum(), actual_lead.sum(), ss.sum(), bs.sum(), ns*48)
            daily_rows.setdefault(key, []).extend(ae.reshape(-1,96,study.n_zones).sum(axis=(1,2)).tolist())
        daily_rows.setdefault("actual", []).extend(targets.reshape(-1,96,study.n_zones).sum(axis=(1,2)).tolist())
        month_rows[str(month)] = monthly
        print("Scored", month, "fixed" if fixed_cutoff is not None else "rolling",
              {k:round(v["wape_pct"],3) for k,v in monthly.items()}, flush=True)
    output = {}
    for key, summary in overall.items():
        def at(slc):
            values = [summary[k][slc].sum() for k in ("ae","actual","se","err","n")]
            return metrics(*values)
        zone_mask = zone_actual >= 1000
        boroughs = {}
        for borough in BOROUGHS:
            mask = study.lookup.Borough.eq(borough).to_numpy()
            boroughs[borough] = float(zone_errors[key][mask].sum()/zone_actual[mask].sum()*100)
        output[key] = dict(overall=at(slice(None)),
                           cumulative={str(h):at(slice(h)) for h in [1,4,12,24,48]},
                           individual_lead={str(h):at(slice(h-1,h)) for h in [1,4,12,24,48]},
                           borough_wape_pct=boroughs,
                           zone_wape_median_pct=float(np.median(zone_errors[key][zone_mask]/zone_actual[zone_mask]*100)),
                           active_zones=int(zone_mask.sum()))
    first = next(iter(overall.values()))
    dimensions = dict(points=int(first["n"].sum()), actual_pickups=int(zone_actual.sum()),
                      origins=int(first["n"][0]//study.n_zones), days=len(daily_rows["actual"]))
    return dict(models=output, dimensions=dimensions, by_month=month_rows, availability=cutoff_rows), daily_rows

def paired_interval(daily, chosen, comparator):
    rng = np.random.default_rng(313)
    actual = np.array(daily["actual"])
    diff = np.array(daily[comparator]) - np.array(daily[chosen])
    starts = rng.integers(0,len(actual),size=(2500,(len(actual)+6)//7))
    sampled = ((starts[:,:,None]+np.arange(7))%len(actual)).reshape(len(starts),-1)[:,:len(actual)]
    draws = diff[sampled].sum(axis=1)/actual[sampled].sum(axis=1)*100
    return dict(wape_gain_pp=float(diff.sum()/actual.sum()*100),
                interval_95_pp=np.quantile(draws,[.025,.975]).tolist(), block_days=7, resamples=len(starts),
                comparator=comparator)

def develop(root: Path, manifest: Path | None) -> None:
    protocol_path = root / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    out = root / "results"
    out.mkdir(exist_ok=True)
    study = Study(root, manifest)
    fit_cutoff = ny_stamp(protocol["weights_fit_as_of"])
    selection_at = ny_stamp(protocol["final_choice_as_of"])
    fit_months = [p for p in pd.period_range(protocol["fit_first"],protocol["fit_last"],freq="M")
                  if study.available[p] <= fit_cutoff]
    dev_months = [p for p in pd.period_range(protocol["development_first"],protocol["development_last"],freq="M")
                  if study.available[p] <= selection_at]
    held = list(pd.period_range(protocol["holdout_first"],protocol["holdout_last"],freq="M"))
    assert fit_months and dev_months and max(fit_months)<min(dev_months) and max(dev_months)<min(held)
    x, y = study.training(fit_months)
    print("Fit rows",len(y),"months",list(map(str,fit_months)),flush=True)
    estimators = {
        "poisson_glm":make_pipeline(StandardScaler(),PoissonRegressor(**CONFIG["poisson_glm"])),
        "xgboost_poisson":XGBRegressor(**CONFIG["xgboost_poisson"]),
        "lightgbm_poisson":lgb.LGBMRegressor(**CONFIG["lightgbm_poisson"]),
    }
    for key, estimator in estimators.items():
        started = datetime.now()
        estimator.fit(x,y)
        print("Fit",key,round((datetime.now()-started).total_seconds(),1),"seconds",flush=True)
    fit_rows = len(y)
    del x, y
    dev, _ = score_months(study,estimators,dev_months)
    dev_key = lambda k: dev["models"][k]["overall"]["wape_pct"]
    chosen = min(dev["models"],key=dev_key)
    baseline = min(BASELINES,key=dev_key)
    selection = dict(protocol_sha256=hash_file(protocol_path), fit_months=list(map(str,fit_months)),
                     fit_rows=fit_rows, dev_months=list(map(str,dev_months)), dev=dev, selected=chosen,
                     strongest_seasonal_baseline=baseline, model_parameters=CONFIG, feature_order=FEATURES)
    estimators_path = out / "study_estimators.joblib"
    joblib.dump(estimators, estimators_path, compress=3)
    selection["estimator_bundle_sha256"] = hash_file(estimators_path)
    selection["input_month_hashes"] = {month: checksum for month,checksum in study.source_sha256.items()
                                         if month <= protocol["development_last"]}
    (out/"development_frozen.json").write_text(json.dumps(selection,indent=2)+"\n")
    print("Selection locked before holdout:",chosen,"vs baseline",baseline,flush=True)

def holdout(root: Path) -> None:
    protocol_path = root / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    out = root / "results"
    fit = out / "development_frozen.json"
    model_path = out / "study_estimators.joblib"
    selection = json.loads(fit.read_text())
    if selection["protocol_sha256"] != hash_file(protocol_path):
        raise ValueError("Protocol changed since development was frozen")
    if selection["estimator_bundle_sha256"] != hash_file(model_path):
        raise ValueError("Estimator bundle changed since development was frozen")
    study = Study(root)
    for month, expected in selection["input_month_hashes"].items():
        if study.source_sha256[month] != expected:
            raise ValueError(f"Input file changed after development freeze: {month}")
    held = list(pd.period_range(protocol["holdout_first"],protocol["holdout_last"],freq="M"))
    selection_at = ny_stamp(protocol["final_choice_as_of"])
    assert all(study.available[p] > selection_at for p in held)
    estimators = joblib.load(model_path)
    chosen = selection["selected"]
    baseline = selection["strongest_seasonal_baseline"]
    best_ml = min(MODELS,key=lambda key:selection["dev"]["models"][key]["overall"]["wape_pct"])
    scores = dict(selection=selection, holdout_months=list(map(str,held)))
    for key, cutoff in [("rolling",None),("fixed_six_month_vintage",selection_at)]:
        summary, daily = score_months(study,estimators,held,cutoff)
        summary["paired_gain"] = paired_interval(daily,chosen,baseline)
        summary["best_development_ml_vs_baseline"] = dict(candidate=best_ml, **paired_interval(daily,best_ml,baseline))
        scores[key] = summary
    (out/"benchmark.json").write_text(json.dumps(scores,indent=2)+"\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--phase",choices=["develop","holdout","all"],default="all")
    parser.add_argument("--manifest",type=Path,help="Optional development-only manifest")
    args = parser.parse_args()
    if args.phase in {"develop","all"}:
        develop(args.root,args.manifest)
    if args.phase in {"holdout","all"}:
        holdout(args.root)
