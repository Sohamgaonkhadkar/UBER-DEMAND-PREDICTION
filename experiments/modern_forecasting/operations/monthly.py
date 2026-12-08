"""Collect published NYC TLC months into versioned, checksum-verified research inputs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prepare_data import CATALOG, HOST, aggregate, digest, download

CONTRACT = "tlc-zone-quarter-hour-v1"
BOOTSTRAP = "2026-10"
ZONE_IDS = np.arange(2, 264, dtype=np.int64)


def now() -> datetime:
    return datetime.now(timezone.utc)


def catalog_months(body: str) -> list[str]:
    return sorted(set(re.findall(r"yellow_tripdata_(20\d\d-(?:0[1-9]|1[0-2]))\.parquet", body)))


def protected_months() -> set[str]:
    protocol = json.loads((ROOT / "distance/protocol.json").read_text())
    return set(protocol["reserved_months"])


def closed(month: str, checked_at: datetime) -> bool:
    end = (pd.Period(month, freq="M") + 1).start_time.tz_localize("America/New_York")
    return pd.Timestamp(checked_at) >= end


def source_etag(month: str) -> str | None:
    url = f"{HOST}/trip-data/yellow_tripdata_{month}.parquet"
    headers = subprocess.check_output(["curl", "-fsSIL", "--retry", "2", "--max-time", "30", url], text=True)
    matches = re.findall(r"^etag: *([^\r\n]+)", headers, re.IGNORECASE | re.MULTILINE)
    return matches[-1].strip() if matches else None


def publish(month: str, scratch: Path, state: Path, record: dict, available_at: datetime) -> str:
    """Write new versions atomically on the same filesystem as the archive."""
    if not closed(month, available_at):
        raise ValueError("A TLC month must close before it can enter the archive.")
    version = record["sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}", version):
        raise ValueError("Invalid TLC source checksum.")
    destination = state / "versions" / month / version
    if destination.is_dir():
        previous = json.loads((destination / "manifest.json").read_text())
        if previous["source"]["sha256"] != version or any(
            digest(destination / name) != content for name, content in previous["files"].items()
        ):
            raise ValueError("An existing source version is corrupt.")
        return "unchanged"

    with np.load(scratch / "panel" / f"{month}.npz", allow_pickle=False) as dataset:
        counts, valid, zones = dataset["counts"], dataset["valid"], dataset["zone_ids"]
    dates = pd.date_range(f"{month}-01", periods=len(counts), freq="15min")
    slots = dates.day_of_week.to_numpy() * 96 + np.arange(len(counts)) % 96
    sums = np.zeros((672, len(zones)), dtype=np.int64)
    np.add.at(sums, slots[valid], counts[valid])
    n = np.bincount(slots[valid], minlength=672)
    if (n <= 0).any() or sums.sum() != record["retained"] or not np.array_equal(zones, ZONE_IDS):
        raise ValueError("Incomplete profile or incompatible zone order.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=state, prefix=".staging-") as temp:
        staged = Path(temp) / "version"
        staged.mkdir()
        np.savez_compressed(staged / "actuals.npz", counts=counts, valid=valid, zone_ids=zones)
        np.savez_compressed(staged / "profile.npz", sums=sums, n=n)
        manifest = {
            "contract": CONTRACT, "month": month, "available_at": available_at.isoformat(),
            "zone_ids": zones.tolist(), "source": record,
            "files": {name: digest(staged / name) for name in ("actuals.npz", "profile.npz")},
        }
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        try:
            staged.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
            return publish(month, scratch, state, record, available_at)
    return "archived"


def sync(state: Path, scratch: Path, *, bootstrap: bool = False, inventory_only: bool = False) -> dict:
    checked = now()
    catalog = scratch / "catalog.html"
    download(CATALOG, catalog)
    months = catalog_months(catalog.read_text())
    if not months:
        raise ValueError("TLC catalog contained no Yellow Taxi Parquet links.")
    reserved = protected_months()
    selected = [month for month in months if month >= BOOTSTRAP and (bootstrap or month != BOOTSTRAP)
                and closed(month, checked) and month not in reserved]
    result = {"catalog_checked_at": checked.isoformat(), "latest_catalog_month": months[-1],
              "reserved_months": sorted(reserved), "eligible_months": selected, "results": {}}
    if inventory_only:
        return result
    state.mkdir(parents=True, exist_ok=True)
    for subdir in ("raw", "panel", "metadata"):
        (scratch / subdir).mkdir(exist_ok=True)
    indexes = np.full(266, -1, dtype=np.int16)
    indexes[ZONE_IDS] = np.arange(len(ZONE_IDS))
    for month in selected:
        known = list((state / "versions" / month).glob("*/manifest.json"))
        if known:
            etag = source_etag(month)
            if etag and any(json.loads(path.read_text())["source"]["etag"] == etag for path in known):
                result["results"][month] = "unchanged"
                continue
        record = aggregate(pd.Period(month, freq="M"), scratch, indexes, ZONE_IDS)
        result["results"][month] = publish(month, scratch, state, record, now())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--bootstrap", action="store_true", help="Include the previously examined October 2026 archive.")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="urbanflow-tlc-") as temp:
        print(json.dumps(sync(args.state, Path(temp), bootstrap=args.bootstrap, inventory_only=args.inventory_only),
                         indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
