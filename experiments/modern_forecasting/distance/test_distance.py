import gzip
import json

import pandas as pd
import pytest

from seasonal import lead_bucket
from study import ROOT, gate, hash_file, load_fresh, select_routing

EVIDENCE = ROOT / "evidence"


def test_calendar_boundaries_across_different_month_lengths():
    issue = pd.Timestamp("2026-12-31T23:30:00-05:00")
    assert lead_bucket(issue, pd.Timestamp("2026-12-31T23:45:00-05:00")) == "same_day"
    assert lead_bucket(issue, pd.Timestamp("2027-01-01T00:00:00-05:00")) == "1d"
    assert lead_bucket(issue, pd.Timestamp("2027-01-07T00:00:00-05:00")) == "1w"
    assert lead_bucket(issue, pd.Timestamp("2027-01-31T00:00:00-05:00")) == "1m"
    assert lead_bucket(issue, pd.Timestamp("2027-06-30T12:00:00-04:00")) == "6m"
    with pytest.raises(ValueError):
        lead_bucket(issue, pd.Timestamp("2027-07-01T00:00:00-04:00"))


def test_frozen_routing_reproduces_from_the_development_scores():
    frozen = json.loads((EVIDENCE / "frozen.json").read_text())
    with gzip.open(EVIDENCE / "development.json.gz", "rt") as file:
        development = json.load(file)
    assert development["scope"] == "development_selection_tuned"
    assert select_routing(development["scores"]) == frozen["routing"]
    assert gate(development["scores"])["passed"] is False
    assert set(frozen["routing"]["262"]["6m"].values()) == {"prior_year"}


def test_missing_reserved_months_block_before_reading_panels(tmp_path):
    protocol = json.loads((ROOT / "protocol.json").read_text())
    geography = ROOT.parent / "extension/evidence/regions.json"
    frozen = EVIDENCE / "frozen.json"
    manifest = json.loads((ROOT.parent / "evidence/source_manifest.json").read_text())
    with pytest.raises(ValueError, match="Independent release gate is pending"):
        load_fresh(frozen, manifest, protocol, geography, tmp_path)


def test_prior_candidate_artifact_remains_at_the_expected_revision():
    prior = ROOT.parent / "extension/evidence/frozen_candidate.json"
    earlier = json.loads(prior.read_text())
    frozen = json.loads((EVIDENCE / "frozen.json").read_text())
    assert earlier["candidate"] == "guarded"
    assert earlier["fresh_gate"]["status"] == "not_run" and frozen["independent_gate"] == "pending"
    assert hash_file(ROOT / "seasonal.py") == frozen["hashes"]["inference_code"]
