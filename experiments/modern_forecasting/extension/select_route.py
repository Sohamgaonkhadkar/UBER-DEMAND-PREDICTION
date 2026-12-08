"""Select one offline challenger method per borough using the development cohorts."""
import argparse
import json
from pathlib import Path

from run_study import BASE, HERE, hash_file


def run(study, borough_zone_errors, output):
    base = json.loads(study.read_text())
    protocol = json.loads((HERE/"protocol.json").read_text())
    if base["evidence"]!="development" or base["months"]!=protocol["development_months"]:
        raise ValueError("The routing input must be the frozen development cohort")
    zones = json.loads(borough_zone_errors.read_text())["rolling"]["262"]
    aggregate = base["scores"]["rolling"]["all"]["262"]
    policy = protocol["primary_gate"]
    borough_routing = {}
    for borough, reference in aggregate[BASE]["borough"].items():
        eligible = [method for method,value in aggregate.items()
                    if value["borough"][borough]["wape_pct"] - reference["wape_pct"] <= policy["max_borough_wape_increase_pp"]
                    and value["borough"][borough]["mae"] <= reference["mae"] * (1+policy["max_borough_relative_mae_increase"])]
        borough_routing[borough] = min(eligible,key=lambda method: zones[method][borough]["wape_pct"])
    result = {"borough_routing":borough_routing,"development_study_sha256":hash_file(study),
              "borough_zone_errors_sha256":hash_file(borough_zone_errors),
              "selection":"Minimum zone-level WAPE within each borough subject to guardrails on borough totals. The routing is selected on this development period. Fresh labels were not used."}
    output.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study",type=Path)
    cli.add_argument("borough_zone_errors",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    run(args.study,args.borough_zone_errors,args.output)
