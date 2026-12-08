"""Score frozen feature vintages and audit a modern TLC development candidate."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from models import DISTANCES, NAMES, BOOST, Experiment, aggregate_study, components, issue_months, ny_stamp
from benchmark import Study, hash_file

HERE = Path(__file__).resolve().parent
BASE = "prior_year"


class Totals:
    def __init__(self, units, days):
        self.units = units
        self.day_loss = np.zeros((days,units))
        self.day_actual = np.zeros((days,units))
        self.mass = np.zeros((7,units))
        self.interval = np.zeros((2,2,units))
        self.interval_counts = np.zeros((3,2,units))

    def add(self, y, p, ordered_days, intervals=None, slots_per_day=96):
        if y.shape != p.shape or np.any(~np.isfinite(p)) or np.any(p<0):
            raise ValueError("Forecasts and observations must agree on a nonnegative count grid")
        e = p-y
        error = abs(e)
        self.day_loss[ordered_days] += error.reshape(-1,slots_per_day,self.units).sum(axis=1,dtype=float)
        self.day_actual[ordered_days] += y.reshape(-1,slots_per_day,self.units).sum(axis=1,dtype=float)
        self.mass += np.stack((y.sum(axis=0,dtype=float),p.sum(axis=0,dtype=float),
                               error.sum(axis=0,dtype=float),e.sum(axis=0,dtype=float),
                               np.count_nonzero(y==0,axis=0),np.full(self.units,len(y)),
                               np.square(e).sum(axis=0,dtype=float)))
        if intervals is not None:
            cover,width = intervals
            self.interval += np.stack((cover.sum(axis=0).T,width.sum(axis=0,dtype=float).T))
            for i, mask in enumerate([p<1,(p>=1)&(p<5),p>=5]):
                self.interval_counts[i,0] += (cover[:,:,1]&mask).sum(axis=0)
                self.interval_counts[i,1] += mask.sum(axis=0)

    def __iadd__(self, other):
        self.day_actual += other.day_actual
        self.day_loss += other.day_loss
        self.mass += other.mass
        self.interval += other.interval
        self.interval_counts += other.interval_counts
        return self

    def row(self, columns=None):
        take = slice(None) if columns is None else columns
        actual,pred,ae,bias,zeros,n,se = self.mass[:,take].sum(axis=1)
        result = {"actual":int(actual),"predicted":float(pred),"points":int(n),"mae":float(ae/n),
                  "rmse":float(np.sqrt(se/n)),"bias":float(bias/n),
                  "bias_pct":float(100*bias/actual) if actual else None,
                  "wape_pct":float(100*ae/actual) if actual else None,"zero_pct":float(100*zeros/n)}
        if self.interval[:, :,take].any():
            hits,width = self.interval[:,:,take].sum(axis=2)
            result["intervals"] = {str(conf):dict(coverage_pct=float(100*hits[i]/n),mean_width=float(width[i]/n))
                                   for i,conf in enumerate((80,90))}
            groups = self.interval_counts[:,:,take].sum(axis=2)
            result["interval90_by_forecast_intensity"] = [
                {"coverage_pct":float(100*covered/total) if total else None,"points":int(total)}
                for covered,total in groups]
        return result


def paired(candidate, reference, columns=None, draws=None):
    take = slice(None) if columns is None else columns
    actual = reference.day_actual[:,take].sum(axis=1)
    identical = np.array_equal(actual,candidate.day_actual[:,take].sum(axis=1))
    if not identical:
        raise ValueError("A paired comparison requires identical observed demand")
    difference = reference.day_loss[:,take].sum(axis=1)-candidate.day_loss[:,take].sum(axis=1)
    if not actual.sum():
        return None
    sampled = difference[draws].sum(axis=1)/actual[draws].sum(axis=1)*100
    gain = difference.sum()/actual.sum()*100
    denom = reference.day_loss[:,take].sum()
    return {"gain_pp":float(gain),"relative_gain_pct":float(difference.sum()/denom*100) if denom else None,
            "gain_95ci_pp":np.quantile(sampled,[.025,.975]).tolist()}


def bootstrap_days(dates):
    # Keep dates 29–31, or DST dates, as zero-weight rows. A block still spans seven calendar days.
    days = len(dates)
    rng = np.random.default_rng(713)
    starts = rng.integers(0,days,size=(2500,(days+6)//7))
    return ((starts[:,:,None]+np.arange(7))%days).reshape(len(starts),-1)[:,:days]


def section(tallies, mode, distance, resolution, experiments, draws, names):
    ex = experiments[resolution]
    out = {}
    for name in names:
        points = {}
        for level, keys in [("local",ex.study.zones),("borough",ex.boroughs.keys),("city",["NYC"])]:
            t = tallies[mode,distance,resolution,name,level]
            b = tallies[mode,distance,resolution,BASE,level]
            if level == "borough":
                points[level] = {key:dict(t.row([i]),paired=paired(t,b,[i],draws))
                                for i,key in enumerate(keys)}
            else:
                points[level] = dict(t.row(),paired=paired(t,b,draws=draws))
        out[name] = points
    return out


def development_diagnostics(study):
    # Exactly reproduce the first feasibility study's Bronx aggregation and zone-clock errors.
    ex = Experiment(study)
    mask=study.lookup.Borough.eq("Bronx").to_numpy()
    months=pd.period_range("2026-05","2026-10",freq="M")
    dates=pd.date_range(months[0].start_time,months[-1].end_time.normalize(),freq="D")
    zone=Totals(study.n_zones,len(dates))
    borough=Totals(len(ex.boroughs.keys),len(dates))
    for month in months:
        panel=study.panels[month]
        ts=pd.date_range(month.start_time,periods=len(panel.valid),freq="15min")[panel.valid]
        p=study.features(ts,ny_stamp(month.start_time))[0]["prior_year_profile"]
        y=panel.counts[panel.valid]
        rows=dates.get_indexer(ts[::96].normalize())
        zone.add(y,p,rows)
        borough.add(ex.boroughs.sum(y),ex.boroughs.sum(p),rows)
    detail = [{"id":int(z),"name":study.lookup.loc[z,"Zone"],**zone.row([i])}
              for i,z in enumerate(study.zones) if mask[i]]
    return {"total_city_pickups":zone.row()["actual"],"bronx_zone_points":zone.row(np.flatnonzero(mask)),
            "bronx_aggregated":borough.row([list(ex.boroughs.keys).index("Bronx")]),
            "bronx_zones":sorted(detail,key=lambda item:item["actual"],reverse=True)}


def evaluate(study, geo, months, protocol, out, cache=None, frozen=None, artifact_dir=None, routing=None):
    names=(*NAMES,"guarded") if routing else NAMES
    if routing and (set(routing)!=set(study.lookup.Borough) or set(routing.values())-set(NAMES)):
        raise ValueError("Routing must select a registered model for each borough")
    thirty,crosswalk=aggregate_study(study,geo)
    native={"262":Experiment(study),"30_direct":Experiment(thirty)}
    if cache:
        for scale,ex in native.items():
            path=cache/f"{scale}-fits.joblib"
            if path.exists():
                ex.fits=joblib.load(path)
    dates=pd.date_range(months[0].start_time,months[-1].end_time.normalize(),freq="D")
    draws=bootstrap_days(dates)
    vintages=list(map(ny_stamp,protocol["retrospective_parameter_vintages"]))
    release_date=ny_stamp(frozen["parameter_cutoff"]) if frozen else None
    if frozen:
        vintages.append(release_date)
        for scale,ex in native.items():
            artifact=artifact_dir/f"frozen-{scale}.joblib"
            if hash_file(artifact) != frozen["fit_artifacts"][scale]:
                raise ValueError("A frozen parameter artifact failed its integrity check")
            ex.fits[release_date]=joblib.load(artifact)
    experiments=dict(native, **{"30_bottom_up":native["30_direct"]})
    tallies={}
    audit=defaultdict(dict)

    for mode in ("rolling","fixed"):
        for distance in DISTANCES:
            fixed_cutoff=ny_stamp((months[0].start_time-DISTANCES[distance]).to_period("M").start_time)
            for month in months:
                panel=study.panels[month]
                ts=pd.date_range(month.start_time,periods=len(panel.valid),freq="15min")
                take=(ts.day<=28)&panel.valid
                ts=ts[take]
                requests=issue_months(ts,distance)
                y=panel.counts[take]
                variants= [(fixed_cutoff,np.ones(len(ts),dtype=bool))] if mode=="fixed" else [
                    (ny_stamp(p.start_time),requests==p) for p in requests.unique()]
                for cutoff, subset in variants:
                    if not subset.any():
                        continue
                    target=ts[subset]
                    earliest=(target.floor("12h")-DISTANCES[distance]).min()
                    assert cutoff <= ny_stamp(earliest)
                    usable=study.eligible(cutoff)
                    assert all(study.available[p] <= cutoff for p in usable)
                    parameter=max(vintage for vintage in vintages if vintage<=cutoff)
                    audit[mode+"/"+distance][cutoff.isoformat()]={"latest":str(usable[-1]),"parameter":parameter.isoformat()}
                    day_ids=dates.get_indexer(target[::96].normalize())
                    assert len(target)%96==0 and (day_ids>=0).all()
                    labels=y[subset]
                    for resolution,ex in native.items():
                        fit=ex.fit(parameter)
                        ref,x,seasonal=components(ex.study,target,cutoff)
                        pred=ex.predict(fit,distance,ref,x,seasonal)
                        if routing:
                            ex.calibrate_guarded(fit,distance,routing)
                            pred["guarded"]=ex.guarded(pred,routing)
                        actual=crosswalk.sum(labels) if resolution=="30_direct" else labels
                        for name,p in pred.items():
                            for level,y_view in ex.views(actual).items():
                                values=ex.views(p)[level]
                                coverage=ex.coverage(level,y_view,values,fit.intervals[distance][name][level])
                                key=(mode,distance,resolution,name,level)
                                if key not in tallies:
                                    tallies[key]=Totals(y_view.shape[1],len(dates))
                                tallies[key].add(y_view,values,day_ids,coverage)
                            if resolution=="262":
                                ex30=native["30_direct"]
                                p30=crosswalk.sum(p)
                                for level,y_view in ex30.views(crosswalk.sum(labels)).items():
                                    values=ex30.views(p30)[level]
                                    key=(mode,distance,"30_bottom_up",name,level)
                                    if key not in tallies:
                                        tallies[key]=Totals(y_view.shape[1],len(dates))
                                    tallies[key].add(y_view,values,day_ids)
            print("Scored",mode,distance,flush=True)

    for mode in ("rolling","fixed"):
        for resolution in experiments:
            for name in names:
                for level in ("local","borough","city"):
                    pieces=[tallies[mode,d,resolution,name,level] for d in DISTANCES]
                    pooled=Totals(pieces[0].units,len(dates))
                    for item in pieces:
                        pooled += item
                    tallies[mode,"all",resolution,name,level]=pooled

    scores={mode:{d:{res:section(tallies,mode,d,res,experiments,draws,names) for res in experiments}
                  for d in ["all",*DISTANCES]} for mode in ("rolling","fixed")}
    aligned = {}
    for mode in ("rolling","fixed"):
        aligned[mode]={name:paired(
            tallies[mode,"all","30_direct",name,"local"],
            tallies[mode,"all","30_bottom_up",name,"local"],draws=draws) for name in names}
    with (out/"local_metrics.csv").open("w",newline="") as stream:
        fields=["mode","resolution","model","id","name","borough","actual","predicted","points",
                "mae","rmse","bias","bias_pct","wape_pct","zero_pct"]
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        for mode in ("rolling","fixed"):
            for resolution,ex in experiments.items():
                for model in names:
                    t=tallies[mode,"all",resolution,model,"local"]
                    for i,loc in enumerate(ex.study.zones):
                        writer.writerow(dict(t.row([i]),mode=mode,resolution=resolution,model=model,
                            id=loc,name=ex.study.lookup.loc[loc,"Zone"],borough=ex.study.lookup.loc[loc,"Borough"]))
    return scores,dict(audit),aligned


def select(scores, policy):
    rolling=scores["rolling"]["all"]["262"]
    comparator=rolling[BASE]
    allowable=[]
    for name,row in rolling.items():
        if all(row["borough"][b]["wape_pct"]-baseline["wape_pct"] <= policy["max_borough_wape_increase_pp"]
               and row["borough"][b]["mae"] <= baseline["mae"]*(1+policy["max_borough_relative_mae_increase"])
               for b,baseline in comparator["borough"].items()):
            allowable.append(name)
    return min(allowable,key=lambda name:rolling[name]["local"]["wape_pct"])


def gate(scores, name, policy):
    group=scores["rolling"]["all"]["262"]
    comp,candidate=group[BASE],group[name]
    relation=candidate["local"]["paired"]
    issues=[]
    for b,baseline in comp["borough"].items():
        a=candidate["borough"][b]
        if (a["wape_pct"]-baseline["wape_pct"]>policy["max_borough_wape_increase_pp"]
                or a["mae"]>baseline["mae"]*(1+policy["max_borough_relative_mae_increase"])):
            issues.append(b)
    return {"passed":relation["relative_gain_pct"]>=100*policy["min_relative_gain"]
                       and relation["gain_95ci_pp"][0]>policy["bootstrap_lower_gain_pp_gt"] and not issues,
            "comparison":relation,"boroughs_failing_guardrails":issues}


def load_frozen(path, input_manifest, current_geo, protocol, panel_dir=None):
    frozen=json.loads(path.read_text())
    for key, digest in frozen["source_code_sha256"].items():
        if hash_file(HERE/key)!=digest:
            raise ValueError(f"Frozen source changed: {key}")
    if hash_file(current_geo)!=frozen["geography_sha256"]:
        raise ValueError("Frozen geography changed")
    src={row["month"]:row for row in input_manifest["months"]}
    for month,signature in frozen["trip_file_sha256"].items():
        if src.get(month,{}).get("sha256")!=signature:
            raise ValueError(f"Frozen source revision changed: {month}")
    if panel_dir:
        for month, signature in frozen["historical_panel_sha256"].items():
            panel=panel_dir/f"{month}.npz"
            if not panel.exists() or hash_file(panel)!=signature:
                raise ValueError(f"Frozen count panel changed: {month}")
    missing=set(protocol["fresh_review_months"])-set(src)
    if missing:
        raise ValueError(f"Fresh evaluation is blocked. Missing official months: {sorted(missing)}")
    for month in protocol["fresh_review_months"]:
        stamped=ny_stamp(src[month]["object_last_modified_utc"])
        if stamped <= ny_stamp(frozen["frozen_at"]):
            raise ValueError(f"Fresh month must have a post-freeze snapshot: {month}")
    return frozen


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,required=True)
    cli.add_argument("--geography",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--cache",type=Path,help="Optional local development fit cache created from these same inputs")
    cli.add_argument("--routing",type=Path,help="Apply routing determined using development evidence only")
    cli.add_argument("--fresh-freeze",type=Path,help="Evaluate only the frozen candidate on the locked fresh target months")
    args=cli.parse_args()
    if (args.cache or args.routing) and args.fresh_freeze:
        cli.error("The fresh evaluator forecasts using only frozen and date-gated parameters")
    protocol=json.loads((HERE/"protocol.json").read_text())
    manifest=json.loads((args.data/"metadata/source_manifest.json").read_text())
    frozen=load_frozen(args.fresh_freeze,manifest,args.geography,protocol,
                       args.data/"panel") if args.fresh_freeze else None
    if not frozen and any(row["month"]>"2026-10" for row in manifest["months"]):
        cli.error("Development must not open source panels later than October 2026")
    study=Study(args.data)
    months=pd.PeriodIndex(protocol["fresh_review_months"] if frozen else protocol["development_months"],freq="M")
    routing=frozen["borough_routing"] if frozen else (
        json.loads(args.routing.read_text())["borough_routing"] if args.routing else None)
    geo=json.loads(args.geography.read_text())
    args.output.mkdir(parents=True,exist_ok=True)
    scores,audit,aligned=evaluate(study,geo,months,protocol,args.output,args.cache,frozen,
                                  args.fresh_freeze.parent if frozen else None,routing)
    choice=frozen["candidate"] if frozen else select(scores,protocol["primary_gate"])
    result={"evidence":"fresh" if frozen else "development","months":months.astype(str).tolist(),
            "candidate":choice,"borough_routing":routing,"scores":scores,"cutoffs":audit,"direct30_vs_bottom_up30":aligned,
            "gate":gate(scores,choice,protocol["primary_gate"]),
            "fit_configuration":BOOST,"completed_at_utc":datetime.now(timezone.utc).isoformat()}
    if not frozen:
        result["original_bronx"]=development_diagnostics(study)
        result["gate"]["status"]="development_only"
    (args.output/"study.json").write_text(json.dumps(result,indent=2)+"\n")
    print("Candidate",choice,result["gate"],flush=True)

if __name__=="__main__":
    main()
