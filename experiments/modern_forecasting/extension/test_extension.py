import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmark import hash_file
from geography import Grouping
from models import DISTANCES, allocate, issue_months, share, weights
from run_study import Totals, bootstrap_days, gate, load_frozen, paired

HERE = Path(__file__).resolve().parent


def test_allocation_coheres_and_empty_shares_fall_back_uniformly():
    groups=Grouping(["Bronx","Bronx","Queens","Queens","Queens"])
    volumes=np.array([[0.,0.,2.,6.,0.],[2.,1.,0.,0.,0.]])
    totals=np.array([[171.,231.],[80.,223.]])
    allocated=allocate(totals,volumes,groups)
    np.testing.assert_allclose(groups.sum(allocated),totals)
    assert (allocated>=0).all()
    np.testing.assert_allclose(share(volumes,groups)[0,:2],[.5,.5])


def test_requested_calendar_offsets_survive_round_trip_and_have_causal_cutoffs():
    targets=pd.date_range("2026-05-01",periods=28*96,freq="15min")
    for key,offset in DISTANCES.items():
        issue=targets.floor("12h")-offset
        assert ((issue+offset)==targets.floor("12h")).all()
        assert (issue_months(targets,key).start_time<=issue).all()


def test_nonnegative_seasonal_weights_sum_to_one():
    rng=np.random.default_rng(7171)
    x=rng.uniform(0,20,(200,9,4))
    y=x[:,:,3]
    estimated=weights(x,y)
    np.testing.assert_allclose(estimated.sum(),1)
    assert (estimated>=0).all() and estimated[3]>0.95


def test_paired_statistics_reuse_the_same_actual_and_calendar_day():
    a,b=Totals(1,7),Totals(1,7)
    rows=np.arange(7)
    y=np.full((7*96,1),10)
    a.add(y,y+1,rows)
    b.add(y,y+2,rows)
    observed=paired(a,b,draws=bootstrap_days(pd.date_range("2026-05-01",periods=7)))
    assert observed["gain_pp"]==10 and observed["relative_gain_pct"]==50
    assert observed["gain_95ci_pp"]==[10.,10.]
    a.day_actual[0]+=1
    with pytest.raises(ValueError,match="identical"):
        paired(a,b,draws=np.array([[0,1]]))


def test_fresh_gate_requires_all_months_and_cannot_use_revised_frozen_data(tmp_path):
    protocol=json.loads((HERE/"protocol.json").read_text())
    geo=tmp_path/"geo.json"
    geo.write_text("{}")
    freeze=tmp_path/"freeze.json"
    freeze.write_text(json.dumps({"source_code_sha256":{"protocol.json":hash_file(HERE/"protocol.json")},
                    "geography_sha256":hash_file(geo),"trip_file_sha256":{"2026-10":"existing"},
                    "candidate":"adaptive","frozen_at":"2026-12-08T15:55:00Z"}))
    only_october={"months":[{"month":"2026-10","sha256":"existing"}]}
    with pytest.raises(ValueError,match="Missing official months"):
        load_frozen(freeze,only_october,geo,protocol)
    with pytest.raises(ValueError,match="source revision"):
        load_frozen(freeze,{"months":[{"month":"2026-10","sha256":"changed"}]},geo,protocol)
    future={"months":only_october["months"]+[
        {"month":m,"sha256":m,"object_last_modified_utc":"2027-04-01T00:00:00Z"}
        for m in protocol["fresh_review_months"]]}
    assert load_frozen(freeze,future,geo,protocol)["candidate"]=="adaptive"


def test_promotion_requires_five_percent_interval_and_borough_checks():
    policy=json.loads((HERE/"protocol.json").read_text())["primary_gate"]
    ref={"borough":{"Bronx":dict(wape_pct=100,mae=1)}}
    challenger={"borough":{"Bronx":dict(wape_pct=95,mae=0.95)},
                "local":{"paired":{"relative_gain_pct":5.5,"gain_95ci_pp":[.2,2.]}}}
    scores={"rolling":{"all":{"262":{"prior_year":ref,"adaptive":challenger}}}}
    assert gate(scores,"adaptive",policy)["passed"]
    challenger["local"]["paired"]["gain_95ci_pp"][0]=-.1
    assert not gate(scores,"adaptive",policy)["passed"]
    challenger["local"]["paired"]["gain_95ci_pp"][0]=.2
    challenger["borough"]["Bronx"]["mae"]=1.06
    assert gate(scores,"adaptive",policy)["boroughs_failing_guardrails"]==["Bronx"]


def test_guarded_uses_the_frozen_choice_independently_in_each_borough():
    from types import SimpleNamespace
    from models import Experiment

    study=SimpleNamespace(lookup=pd.DataFrame({"Borough":["Bronx","Queens","Bronx"]}))
    ex=Experiment(study)
    candidates={"prior_year":np.array([[1.,2.,3.]]),"adaptive":np.array([[10.,20.,30.]])}
    mixed=ex.guarded(candidates,{"Bronx":"prior_year","Queens":"adaptive"})
    np.testing.assert_array_equal(mixed,[[1.,20.,3.]])
    np.testing.assert_array_equal(ex.views(mixed)["city"],[[24.]])
