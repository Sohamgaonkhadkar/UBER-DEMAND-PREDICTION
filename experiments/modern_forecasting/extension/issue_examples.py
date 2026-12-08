"""Score exact-calendar forecast starts from single exploratory issue vintages."""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from models import DISTANCES, Experiment, components, ny_stamp
from benchmark import Study
from run_study import HERE, Totals


def run(data, out, model_name, cache=None, routing=None):
    study = Study(data)
    ex = Experiment(study)
    if cache is not None:
        ex.fits = joblib.load(cache/"262-fits.joblib")
    protocol = json.loads((HERE/"protocol.json").read_text())
    vintages = list(map(ny_stamp,protocol["retrospective_parameter_vintages"]))
    starts = [pd.Timestamp(f"2026-{m:02d}-{d:02d}") for m in range(1,5) for d in (6,13,20,27)]
    summaries = {name:{method:Totals(study.n_zones,1) for method in ["prior_year",model_name]}
                 for name in DISTANCES}
    issue_details=[]
    for issue in starts:
        cutoff = ny_stamp(issue.to_period("M").start_time)
        vintage = max(t for t in vintages if t<=cutoff)
        fit = ex.fit(vintage)
        targets_by_lead={}
        for key,distance in DISTANCES.items():
            target = issue + distance
            month = target.to_period("M")
            panel = study.panels[month]
            row = int((target-month.start_time)//pd.Timedelta(minutes=15))
            if not panel.valid[row:row+48].all():
                raise ValueError(f"Issue-day example hit an excluded daylight-saving transition: {target}")
            dates = pd.date_range(target,periods=48,freq="15min")
            refs,x,seasonal = components(study,dates,cutoff)
            preds = ex.predict(fit,key,refs,x,seasonal)
            if routing:
                preds["guarded"] = ex.guarded(preds,routing)
            truth = panel.counts[row:row+48]
            targets_by_lead[key] = ny_stamp(target).isoformat()
            for method,tally in summaries[key].items():
                tally.add(truth,preds[method],[0],slots_per_day=48)
        issue_details.append({"issued_at":ny_stamp(issue).isoformat(),
                              "data_cutoff":cutoff.isoformat(),"target_starts":targets_by_lead})
    out.write_text(json.dumps({"issues":issue_details,"metrics":{
        key:{method:total.row() for method,total in methods.items()} for key,methods in summaries.items()
    }},indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--model",required=True)
    cli.add_argument("--cache",type=Path)
    cli.add_argument("--routing",type=Path)
    args=cli.parse_args()
    route=json.loads(args.routing.read_text())["borough_routing"] if args.routing else None
    run(args.data,args.output,args.model,args.cache,route)
