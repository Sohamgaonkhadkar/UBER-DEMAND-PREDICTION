"""Train and audit the distance policy without reading reserved targets during development."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

from seasonal import DISTANCES, METHODS, candidates, routed_forecast, seasonal_components

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "extension"))
from models import Experiment as PriorExperiment, aggregate_study, ny_stamp, weights
from benchmark import Study, hash_file
from run_study import Totals, bootstrap_days, paired

NAMES = (*METHODS, "routed")


class Experiment:
    def __init__(self, study):
        self.study = study
        self.boroughs = PriorExperiment(study).boroughs
        self.panels = {month: (panel.weekly_sum, panel.weekly_n) for month, panel in study.panels.items()}
        self.fits = {}
        self.samples = {}

    def features(self, targets, issue):
        return seasonal_components(self.panels, self.study.eligible(issue), targets)

    def sample(self, month, lead):
        key = (month, lead)
        if key in self.samples:
            return self.samples[key]
        panel = self.study.panels[month]
        dates = pd.date_range(month.start_time, periods=len(panel.valid), freq="15min")
        rng = np.random.default_rng(784 + month.ordinal)
        groups = np.arange(len(dates)).reshape(-1, 16)
        indexes = groups[:, 0] + rng.integers(0, 16, len(groups))
        indexes = indexes[panel.valid[indexes]]
        target = dates[indexes]
        issue_months = (target.floor("12h") - DISTANCES[lead]).to_period("M")
        features = np.empty((len(target), self.study.n_zones, 4), dtype=np.float32)
        for issue in issue_months.unique():
            take = issue_months == issue
            features[take] = self.features(target[take], ny_stamp(issue.start_time))
        result = features, panel.counts[indexes]
        self.samples[key] = result
        return result

    def fit(self, issue):
        if issue in self.fits:
            return self.fits[issue]
        eligible = [m for m in self.study.eligible(issue) if str(m) >= "2025-02"]
        train, calibration = eligible[:-2], eligible[-2:]
        if not train or len(calibration) != 2:
            raise ValueError("Insufficient eligible labeled months.")
        results = {}
        for lead in DISTANCES:
            xs, ys = zip(*(self.sample(month, lead) for month in train))
            x, y = np.concatenate(xs), np.concatenate(ys)
            coef = np.stack([weights(x[:, self.boroughs.membership == j], y[:, self.boroughs.membership == j])
                             for j in range(len(self.boroughs.keys))])
            xs, ys = zip(*(self.sample(month, lead) for month in calibration))
            x, y = np.concatenate(xs), np.concatenate(ys)
            unadjusted = candidates(x, self.boroughs.membership, coef, np.ones(len(coef)))["adaptive"]
            expected = self.boroughs.sum(unadjusted).sum(axis=0)
            observed = self.boroughs.sum(y).sum(axis=0)
            city = (observed.sum() + 3000) / (expected.sum() + 3000)
            factors = np.clip((observed + 300 * city) / (expected + 300), .65, 1.2)
            results[lead] = {"coefficients": coef.tolist(), "multipliers": factors.tolist(),
                             "calibration_observed": observed.tolist(), "calibration_expected": expected.tolist()}
        result = {"training_months": list(map(str, train)), "bias_calibration_months": list(map(str, calibration)),
                  "borough_order": self.boroughs.keys.tolist(), "leads": results}
        self.fits[issue] = result
        return result

    def predict(self, lead, valid, issue, fit_issue):
        fit = self.fit(fit_issue)["leads"][lead]
        return candidates(self.features(valid, issue), self.boroughs.membership,
                          np.asarray(fit["coefficients"]), np.asarray(fit["multipliers"]))


def score(experiments, crosswalk, months, vintages, routing=None):
    days = pd.date_range(months[0].start_time, months[-1].end_time.normalize(), freq="D")
    draws = bootstrap_days(days)
    totals = {}
    features_audit = defaultdict(dict)
    names = NAMES if routing else METHODS
    for mode in ("rolling", "fixed"):
        for lead, offset in DISTANCES.items():
            fixed = ny_stamp((months[0].start_time - offset).to_period("M").start_time)
            for month in months:
                panel = experiments["262"].study.panels[month]
                grid = pd.date_range(month.start_time, periods=len(panel.valid), freq="15min")
                scored = (grid.day <= 28) & panel.valid
                targets = grid[scored]
                truth = panel.counts[scored]
                requests = targets.floor("12h") - offset
                issue_months = requests.to_period("M")
                groups = [(fixed, np.ones(len(targets), dtype=bool))] if mode == "fixed" else [
                    (ny_stamp(part.start_time), issue_months == part) for part in issue_months.unique()]
                for issue, mask in groups:
                    assert issue <= ny_stamp(requests[mask].min())
                    fit_issue = max(v for v in vintages if v <= issue)
                    eligible = experiments["262"].study.eligible(issue)
                    assert all(experiments["262"].study.available[m] <= issue for m in eligible)
                    features_audit[f"{mode}/{lead}"][issue.isoformat()] = {
                        "parameters_as_of": fit_issue.isoformat(), "latest_eligible_month": str(eligible[-1])}
                    selected = targets[mask]
                    day_ids = days.get_indexer(selected[::96].normalize())
                    y = truth[mask]
                    for resolution, experiment in experiments.items():
                        forecasts = experiment.predict(lead, selected, issue, fit_issue)
                        if routing:
                            forecasts["routed"] = routed_forecast(
                                forecasts, experiment.boroughs.membership,
                                [routing[resolution][lead][b] for b in experiment.boroughs.keys])
                        observed = y if resolution == "262" else crosswalk.sum(y)
                        comparisons = [(resolution, experiment, observed, forecasts)]
                        if resolution == "262":
                            comparisons.append(("30_bottom_up", experiments["30_direct"], crosswalk.sum(y),
                                                {name: crosswalk.sum(p) for name, p in forecasts.items()}))
                        for scale, ex, actual, preds in comparisons:
                            borough_actual = ex.boroughs.sum(actual)
                            for name, predicted in preds.items():
                                borough_pred = ex.boroughs.sum(predicted)
                                sections = {"local": (actual, predicted), "borough": (borough_actual, borough_pred),
                                            "city": (borough_actual.sum(axis=1, keepdims=True),
                                                     borough_pred.sum(axis=1, keepdims=True))}
                                for level, (a, p) in sections.items():
                                    key = (mode, lead, scale, name, level)
                                    if key not in totals:
                                        totals[key] = Totals(a.shape[1], len(days))
                                    totals[key].add(a, p, day_ids)
            print("Scored", mode, lead, "routed" if routing else "components", flush=True)

    results = {}
    for mode in ("rolling", "fixed"):
        results[mode] = {}
        for lead in (*DISTANCES, "all"):
            results[mode][lead] = {}
            for scale in ("262", "30_direct", "30_bottom_up"):
                ex = experiments["262" if scale == "262" else "30_direct"]
                result = {}
                for name in names:
                    levels = {}
                    for level in ("local", "borough", "city"):
                        if lead == "all":
                            for method in ("prior_year", name):
                                key = (mode, lead, scale, method, level)
                                if key not in totals:
                                    source = [totals[mode, part, scale, method, level] for part in DISTANCES]
                                    aggregate = Totals(source[0].units, len(days))
                                    for entry in source:
                                        aggregate += entry
                                    totals[key] = aggregate
                        block = totals[mode, lead, scale, name, level]
                        baseline = totals[mode, lead, scale, "prior_year", level]
                        if level == "borough":
                            levels[level] = {str(b): dict(block.row([idx]), paired=paired(block, baseline, [idx], draws))
                                             for idx, b in enumerate(ex.boroughs.keys)}
                        else:
                            levels[level] = dict(block.row(), paired=paired(block, baseline, draws=draws))
                            if level == "local":
                                levels["local_by_borough"] = {
                                    str(b): block.row(np.flatnonzero(ex.boroughs.membership == idx))
                                    for idx, b in enumerate(ex.boroughs.keys)}
                    result[name] = levels
                results[mode][lead][scale] = result
    return results, dict(features_audit)


def select_routing(results):
    routing = {}
    for scale in ("262", "30_direct"):
        routing[scale] = {}
        for lead in DISTANCES:
            rolling = results["rolling"][lead][scale]
            fixed = results["fixed"][lead][scale]
            routing[scale][lead] = {}
            for borough in rolling["prior_year"]["borough"]:
                eligible = ["prior_year"]
                if lead != "6m":
                    for method in METHODS[1:]:
                        if all(p[method]["borough"][borough]["wape_pct"] <=
                               p["prior_year"]["borough"][borough]["wape_pct"] + 2 and
                               p[method]["borough"][borough]["mae"] <= 1.05 * p["prior_year"]["borough"][borough]["mae"]
                               for p in (rolling, fixed)) and (
                               rolling[method]["local_by_borough"][borough]["wape_pct"] <
                               rolling["prior_year"]["local_by_borough"][borough]["wape_pct"] and
                               fixed[method]["local_by_borough"][borough]["wape_pct"] <=
                               fixed["prior_year"]["local_by_borough"][borough]["wape_pct"] + .20):
                            eligible.append(method)
                routing[scale][lead][borough] = min(eligible, key=lambda method: sum(
                    mode[method]["local_by_borough"][borough]["wape_pct"] for mode in (rolling, fixed)))
    return routing


def gate(results):
    s = results["rolling"]["all"]["262"]
    pair = s["routed"]["local"]["paired"]
    boroughs = [b for b, r in s["routed"]["borough"].items()
                if r["wape_pct"] > s["prior_year"]["borough"][b]["wape_pct"] + 2 or
                r["mae"] > 1.05 * s["prior_year"]["borough"][b]["mae"]]
    return {"passed": pair["relative_gain_pct"] >= 5 and pair["gain_95ci_pp"][0] > 0 and not boroughs,
            "gain": pair, "boroughs_failing": boroughs}


def load_fresh(freeze_path, sources, protocol, geography, data):
    freeze = json.loads(freeze_path.read_text())
    for key, path in {"protocol": ROOT / "protocol.json", "training_code": Path(__file__), "inference_code": ROOT / "seasonal.py",
                      "geography": geography}.items():
        if hash_file(path) != freeze["hashes"][key]:
            raise ValueError(f"Frozen {key} digest does not match.")
    indexed = {f["month"]: f for f in sources["months"]}
    missing = set(protocol["reserved_months"]) - set(indexed)
    if missing:
        raise ValueError(f"Independent release gate is pending official months {sorted(missing)}.")
    for month, digest in freeze["source_hashes"].items():
        if indexed.get(month, {}).get("sha256") != digest or hash_file(data / "panel" / f"{month}.npz") != freeze["panel_hashes"][month]:
            raise ValueError("Frozen TLC history has changed.")
    for month in protocol["reserved_months"]:
        if ny_stamp(indexed[month]["object_last_modified_utc"]) <= ny_stamp(freeze["frozen_at"]):
            raise ValueError("Reserved targets require files first examined after the candidate freeze.")
    return freeze


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--geography", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--fresh", type=Path)
    args = cli.parse_args()
    protocol = json.loads((ROOT / "protocol.json").read_text())
    sources = json.loads((args.data / "metadata/source_manifest.json").read_text())
    freeze = load_fresh(args.fresh, sources, protocol, args.geography, args.data) if args.fresh else None
    if freeze is None and any(f["month"] > "2026-10" for f in sources["months"]):
        cli.error("Development requires a manifest ending no later than October 2026.")
    study = Study(args.data)
    geography = json.loads(args.geography.read_text())
    regions, crosswalk = aggregate_study(study, geography)
    experiments = {"262": Experiment(study), "30_direct": Experiment(regions)}
    vintages = list(map(ny_stamp, protocol["parameter_vintages"]))
    months = pd.PeriodIndex(protocol["reserved_months"] if freeze else protocol["development_months"], freq="M")
    args.output.mkdir(parents=True, exist_ok=True)

    if freeze:
        final_cutoff = ny_stamp(freeze["frozen_at"])
        for scale, experiment in experiments.items():
            experiment.fits[final_cutoff] = freeze["fits"][scale]
        scores, audit = score(experiments, crosswalk, months, [*vintages, final_cutoff], freeze["routing"])
        evidence = {"scope": "independent", "months": list(map(str, months)), "scores": scores,
                    "gate": gate(scores), "vintages": audit}
        (args.output / "independent.json").write_text(json.dumps(evidence, indent=2) + "\n")
        return

    components, _ = score(experiments, crosswalk, months, vintages)
    routing = select_routing(components)
    scores, audit = score(experiments, crosswalk, months, vintages, routing)
    evidence = {"scope": "development_selection_tuned", "months": list(map(str, months)),
                "scores": scores, "gates_diagnostic_only": gate(scores), "vintages": audit}
    fit_cutoff = ny_stamp(datetime.now(timezone.utc).isoformat())
    study.adopt_observed_snapshot(fit_cutoff)
    regions.available = study.available
    fits = {key: ex.fit(fit_cutoff) for key, ex in experiments.items()}
    evidence_path = args.output / "development.json"
    evidence_path.write_text(json.dumps(evidence, indent=2) + "\n")
    freeze = {"version": protocol["version"], "state": "experimental_frozen", "independent_gate": "pending",
              "frozen_at": datetime.now(timezone.utc).isoformat(), "routing": routing, "fits": fits,
              "source_hashes": {f["month"]: f["sha256"] for f in sources["months"]},
              "panel_hashes": {f["month"]: hash_file(args.data / "panel" / (f["month"] + ".npz")) for f in sources["months"]},
              "hashes": {"protocol": hash_file(ROOT / "protocol.json"), "training_code": hash_file(Path(__file__)),
                         "inference_code": hash_file(ROOT / "seasonal.py"), "geography": hash_file(args.geography),
                         "development": hash_file(evidence_path)},
              "reserved_months": protocol["reserved_months"], "forecast_intervals_available": False}
    (args.output / "frozen.json").write_text(json.dumps(freeze, indent=2) + "\n")
    print("Frozen routing", routing, "development diagnostic", gate(scores), flush=True)


if __name__ == "__main__":
    main()
