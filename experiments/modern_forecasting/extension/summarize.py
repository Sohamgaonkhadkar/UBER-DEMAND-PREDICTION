"""Derive borough scores without canceling errors between local areas."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path


def run(source, output):
    sums = defaultdict(lambda:[0.,0.,0.,0.,0.])
    with source.open(newline="") as stream:
        for item in csv.DictReader(stream):
            keys=tuple(item[k] for k in ["mode","resolution","model","borough"])
            points=int(item["points"])
            values=[int(item["actual"]),float(item["predicted"]),float(item["mae"])*points,
                    float(item["zero_pct"])*points/100,points]
            sums[keys]=[a+b for a,b in zip(sums[keys],values)]
    summary={}
    for (mode,res,model,borough),(actual,pred,ae,zeros,n) in sums.items():
        summary.setdefault(mode,{}).setdefault(res,{}).setdefault(model,{})[borough]={
            "actual":int(actual),"predicted":pred,"points":int(n),"zero_pct":zeros/n*100,
            "mae":ae/n,"wape_pct":ae/actual*100,"bias_pct":(pred-actual)/actual*100}
    output.write_text(json.dumps(summary,indent=2)+"\n")

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    run(args.source,args.output)
