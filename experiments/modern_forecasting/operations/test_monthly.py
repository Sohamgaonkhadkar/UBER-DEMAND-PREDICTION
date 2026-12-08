from datetime import datetime, timezone
import json

import numpy as np

import monthly


def test_catalog_parsing_and_independent_reservation(tmp_path, monkeypatch):
    catalog = """
      yellow_tripdata_2026-10.parquet yellow_tripdata_2026-11.parquet
      yellow_tripdata_2026-12.parquet yellow_tripdata_2027-01.parquet
      yellow_tripdata_2027-02.parquet yellow_tripdata_2027-02.parquet
      green_tripdata_2027-03.parquet yellow_tripdata_2027-13.parquet
    """
    monkeypatch.setattr(monthly, "download", lambda url, path: path.write_text(catalog))
    monkeypatch.setattr(monthly, "now", lambda: datetime(2027, 3, 5, tzinfo=timezone.utc))
    monkeypatch.setattr(monthly, "aggregate", lambda *args: (_ for _ in ()).throw(AssertionError("metadata only")))
    result = monthly.sync(tmp_path / "state", tmp_path, inventory_only=True)
    assert result["eligible_months"] == ["2027-02"]
    assert result["reserved_months"] == ["2026-11", "2026-12", "2027-01"]
    assert result["latest_catalog_month"] == "2027-02"
    assert not (tmp_path / "state").exists()


def test_version_publication_is_idempotent(tmp_path):
    month = "2027-02"
    scratch = tmp_path / "scratch"
    (scratch / "panel").mkdir(parents=True)
    counts = np.ones((28 * 96, len(monthly.ZONE_IDS)), dtype=np.int32)
    np.savez_compressed(scratch / "panel" / f"{month}.npz", counts=counts,
                        valid=np.ones(len(counts), dtype=bool), zone_ids=monthly.ZONE_IDS)
    record = {"sha256": "3" * 64, "retained": int(counts.sum()), "etag": '"fixture"'}
    state = tmp_path / "state"
    stamp = datetime(2027, 3, 5, tzinfo=timezone.utc)
    assert monthly.publish(month, scratch, state, record, stamp) == "archived"
    assert monthly.publish(month, scratch, state, record, stamp) == "unchanged"
    assert monthly.publish(month, scratch, state, {**record, "sha256": "4" * 64}, stamp) == "archived"
    versions = sorted((state / "versions" / month).glob("*/manifest.json"))
    assert len(versions) == 2
    for path in versions:
        manifest = json.loads(path.read_text())
        assert manifest["available_at"] == stamp.isoformat()
        assert all(monthly.digest(path.parent / name) == sha for name, sha in manifest["files"].items())
    assert not list(state.rglob("*.parquet"))
