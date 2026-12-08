"""Create a development-only manifest from completed ingestion records."""
import argparse
import json
from pathlib import Path
import re

from prepare_data import digest, CATALOG, FIVE_BOROUGHS, HOST
import pandas as pd

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.root
    metadata = root / "metadata"
    protocol = json.loads((root/"protocol.json").read_text())
    cutoff = protocol["development_last"]
    catalog = re.findall(r"yellow_tripdata_(20\d\d-\d\d)\.parquet",(metadata/"tlc.html").read_text())
    rows = sorted((json.loads(row) for row in (root/"ingestion.log").read_text().splitlines()),key=lambda row:row["month"])
    files = [row for row in rows if row["month"] <= cutoff]
    wanted = list(map(str,pd.period_range("2024-01",cutoff,freq="M")))
    actual = [row["month"] for row in files]
    missing = set(wanted) - set(actual)
    if missing:
        parser.exit(2, f"Waiting for development inputs: {sorted(missing)}\n")
    assert actual == wanted
    lookup = metadata / "taxi_zone_lookup.csv"
    labels = pd.read_csv(lookup).sort_values("LocationID")
    ids = labels.loc[labels.Borough.isin(FIVE_BOROUGHS),"LocationID"].tolist()
    manifest = dict(catalog=CATALOG,catalog_latest=max(catalog),lookup_sha256=digest(lookup),
                    lookup_url=f"{HOST}/misc/taxi_zone_lookup.csv",zone_ids=ids,months=files)
    (metadata/"source_manifest.development.json").write_text(json.dumps(manifest,indent=2)+"\n")
