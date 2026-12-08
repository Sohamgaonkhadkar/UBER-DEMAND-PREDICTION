"""Download TLC snapshots and aggregate 15-minute NYC Yellow Taxi pickups."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HOST = "https://d37ci6vzurychx.cloudfront.net"
CATALOG = "https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page"
SLOT_NS = 15 * 60 * 10**9
FIVE_BOROUGHS = {"Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"}
NY = ZoneInfo("America/New_York")

def download(url: str, destination: Path, headers: Path | None = None) -> None:
    partial = destination.with_suffix(destination.suffix + ".part")
    command = ["curl", "-fsSL", "--retry", "2", "--retry-delay", "2", "--max-time", "145"]
    if headers:
        command += ["--dump-header", str(headers)]
    subprocess.run([*command, "--output", str(partial), url], check=True)
    partial.replace(destination)

def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def ny_transition_days(start: date, end: date) -> list[date]:
    result = []
    while start < end:
        today = datetime.combine(start, time(), NY)
        if today.utcoffset() != (today + timedelta(days=1)).utcoffset():
            result.append(start)
        start += timedelta(days=1)
    return result

def aggregate(month: pd.Period, root: Path, indexes: np.ndarray, zone_ids: np.ndarray) -> dict:
    destination = root / "raw" / f"yellow_{month}.parquet"
    headers_file = root / "metadata" / f"{month}.headers"
    url = f"{HOST}/trip-data/yellow_tripdata_{month}.parquet"
    if not destination.exists():
        download(url, destination, headers_file)
    headers = {}
    for line in headers_file.read_text().splitlines():
        if line.startswith("HTTP/"):
            headers = {}
        elif ": " in line:
            name, value = line.split(": ", 1)
            headers[name.lower()] = value

    first = month.start_time
    following = (month + 1).start_time
    n_slots = (following - first).days * 96
    matrix = np.zeros(n_slots * len(zone_ids), dtype=np.int64)
    usetz = ny_transition_days(first.date(), following.date())
    daily_ok = np.ones(n_slots // 96, dtype=bool)
    for day in usetz:
        daily_ok[(day - first.date()).days] = False

    file = pq.ParquetFile(destination)
    stats = dict(total=0, outside_pickup_month_or_missing_timestamp=0,
                 outside_nyc_zone_or_unknown=0, ambiguous_transition_day=0, retained=0)
    cols = ["tpep_pickup_datetime", "PULocationID"]
    for batch in file.iter_batches(columns=cols, batch_size=524288, use_threads=False):
        local = batch.column(0).to_numpy(zero_copy_only=False).astype("datetime64[ns]")
        values = local.view(np.int64)
        in_period = (values >= first.value) & (values < following.value)
        loc = np.nan_to_num(batch.column(1).to_numpy(zero_copy_only=False), nan=-1).astype(np.int64)
        zone = np.full(len(loc), -1, dtype=np.int16)
        valid_id = (loc >= 0) & (loc < len(indexes))
        zone[valid_id] = indexes[loc[valid_id]]
        bin_id = (values - first.value) // SLOT_NS
        good = in_period & (zone >= 0)
        include = daily_ok[bin_id[good] // 96]
        keys = bin_id[good][include] * len(zone_ids) + zone[good][include]
        matrix += np.bincount(keys, minlength=len(matrix))
        stats["total"] += len(batch)
        stats["outside_pickup_month_or_missing_timestamp"] += int((~in_period).sum())
        stats["outside_nyc_zone_or_unknown"] += int((in_period & (zone < 0)).sum())
        stats["ambiguous_transition_day"] += int((~include).sum())
        stats["retained"] += len(keys)
    assert sum(v for k, v in stats.items() if k != "total") == stats["total"]
    assert stats["retained"] == matrix.sum() and stats["total"] == file.metadata.num_rows
    np.savez_compressed(root / "panel" / f"{month}.npz",
                        counts=matrix.reshape(-1, len(zone_ids)).astype(np.int32),
                        valid=np.repeat(daily_ok, 96), zone_ids=zone_ids)
    result = dict(month=str(month), url=url, bytes=destination.stat().st_size, sha256=digest(destination),
                  etag=headers.get("etag"), object_last_modified_utc=parsedate_to_datetime(headers["last-modified"]).isoformat(),
                  date_header=headers.get("date"), excluded_dst_dates=[str(day) for day in usetz], **stats)
    print(json.dumps(result), flush=True)
    return result

def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("."))
    cli.add_argument("--first", default="2024-01")
    cli.add_argument("--last", default="2026-10")
    cli.add_argument("--jobs", type=int, default=6)
    args = cli.parse_args()
    root = args.root
    for subdir in ["raw", "metadata", "panel"]:
        (root / subdir).mkdir(parents=True, exist_ok=True)
    catalog_file = root / "metadata" / "tlc.html"
    if not catalog_file.exists():
        download(CATALOG, catalog_file)
    catalog_months = set(re.findall(r"yellow_tripdata_(20\d\d-\d\d)\.parquet", catalog_file.read_text()))
    periods = list(pd.period_range(args.first, args.last, freq="M"))
    missing = set(map(str, periods)) - catalog_months
    if missing:
        cli.error(f"Months missing from the TLC catalog: {sorted(missing)}")
    lookup = root / "metadata" / "taxi_zone_lookup.csv"
    if not lookup.exists():
        download(f"{HOST}/misc/taxi_zone_lookup.csv", lookup)
    geography = pd.read_csv(lookup).sort_values("LocationID")
    ids = geography.loc[geography.Borough.isin(FIVE_BOROUGHS), "LocationID"].to_numpy()
    assert len(ids) == len(set(ids)) == 262
    indexes = np.full(266, -1, dtype=np.int16)
    indexes[ids] = np.arange(len(ids))
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        files = list(pool.map(lambda month: aggregate(month, root, indexes, ids), periods))
    result = dict(snapshot_completed_at=datetime.now(timezone.utc).isoformat(), catalog=CATALOG,
                  catalog_latest=max(catalog_months), lookup_url=f"{HOST}/misc/taxi_zone_lookup.csv",
                  lookup_sha256=digest(lookup), zone_ids=ids.tolist(), months=files)
    (root / "metadata" / "source_manifest.json").write_text(json.dumps(result, indent=2) + "\n")

if __name__ == "__main__":
    main()
