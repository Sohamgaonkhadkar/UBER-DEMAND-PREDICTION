"""Export a portable, digest-pinned snapshot with no trip-level data."""
import argparse
import json
from pathlib import Path

import numpy as np

from study import Study, hash_file, ny_stamp


def run(data, frozen, geography, out):
    manifest = json.loads(frozen.read_text())
    if manifest["state"] != "experimental_frozen" or manifest["independent_gate"] != "pending":
        raise ValueError("Expected the frozen experimental study.")
    if hash_file(geography) != manifest["hashes"]["geography"]:
        raise ValueError("Geography diverges from the frozen study.")
    source_path = data / "metadata/source_manifest.json"
    sources = json.loads(source_path.read_text())
    if {row["month"]: row["sha256"] for row in sources["months"]} != manifest["source_hashes"]:
        raise ValueError("TLC source manifest diverges from the frozen study.")
    for month, digest in manifest["panel_hashes"].items():
        if hash_file(data / "panel" / f"{month}.npz") != digest:
            raise ValueError(f"Count panel digest mismatch for {month}.")
    study = Study(data)
    issue = ny_stamp(manifest["frozen_at"])
    study.adopt_observed_snapshot(issue)
    eligible = study.eligible(issue)
    crosswalk = json.loads(geography.read_text())
    region_of = {zone: region["region"] for region in crosswalk["regions"] for zone in region["zones"]}
    out.mkdir(parents=True, exist_ok=True)

    # Keep the newest six published months, same-month last-year references and trend partners.
    # All 2025–26 months cover the frozen six-month scope; retain early 2024 evidence in research only.
    served = [month for month in eligible if str(month) >= "2025-01"]
    if len(served) < 18:
        raise ValueError("The serving snapshot needs at least 18 released months.")
    files, months = {}, {}
    for month in served:
        filename = f"profile-{month}.npz"
        path = out / filename
        panel = study.panels[month]
        np.savez_compressed(path, sums=panel.weekly_sum.astype(np.int32), n=panel.weekly_n.astype(np.int16))
        files[filename] = hash_file(path)
        months[str(month)] = {"file": filename, "available_at": study.available[month].isoformat(),
                              "tlc_sha256": manifest["source_hashes"][str(month)]}
    payload = {
        "family": "modern_tlc_yellow", "version": manifest["version"], "state": manifest["state"],
        "independent_gate": "pending", "frozen_at": manifest["frozen_at"],
        "research_freeze_sha256": hash_file(frozen), "research_geography_sha256": hash_file(geography),
        "policy": manifest["routing"]["262"], "fit": manifest["fits"]["262"],
        "profiles": months, "files": files,
        "zones": [{"id": int(zone), "name": study.lookup.loc[zone, "Zone"],
                   "borough": study.lookup.loc[zone, "Borough"], "region": region_of[zone]}
                  for zone in study.zones],
        "regions": [{"id": g["region"], "name": f"{g['borough']} region {g['region']:02d}", "borough": g["borough"]}
                    for g in crosswalk["regions"]],
        "uncertainty": {"intervals_available": False,
                        "reason": "Experimental point forecasts. Prediction intervals require independent validation."},
    }
    (out / "registry.json").write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--frozen", type=Path, required=True)
    cli.add_argument("--geography", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    run(args.data, args.frozen, args.geography, args.output)
