# UrbanFlow 2.0 research review

Historical v4 retains the coordinate-based 2016 geography, recursive observations and frozen June benchmark. The modern experiment uses official TLC zones and a frozen borough- and distance-aware policy. The two evaluation targets and geographic systems are separate.

![The publication-aware development vintages select routing and freeze it before independent review.](diagrams/modern-evidence.svg)

[Editable Graphviz diagram](diagrams/modern-evidence.dot) · [Historical research architecture](ARCHITECTURE.md)

## Reproduce the modern freeze

The [distance study](../experiments/modern_forecasting/distance/README.md) gives the data-preparation and rerun commands. Its May–October 2026 development data selected a candidate with 31.30% rolling 262-zone WAPE versus 32.06% for the prior-year baseline. These are selection results. The [frozen manifest](../experiments/modern_forecasting/distance/evidence/frozen.json) pins routing, fitted parameters, source file and panel hashes, geography, protocol and code. The [earlier frozen candidate](../experiments/modern_forecasting/extension/evidence/frozen_candidate.json) remains available separately.

The independent gate requires a 5% relative rolling WAPE gain, a positive paired lower confidence bound and borough-level WAPE and MAE guardrails. The independently held November 2026–January 2027 period must be complete before the evaluator opens its panels. A schedule run does not train, promote, or score against the independent period.

## Monthly data versioning

The [monthly collector](../experiments/modern_forecasting/operations/monthly.py) preserves first availability, source ETag, source and derivative SHA-256 values, geography order and masked DST dates. A repeated source leaves the prior version intact. A revised source receives a new checksum directory. The pinned geographic IDs are the 262 NYC taxi zones. The ordinary collector skips the independent review months and stores only aggregates.

Run these commands from this checkout to check the catalog and exercise an explicit bootstrap on the already examined October file.

```bash
python experiments/modern_forecasting/operations/monthly.py --state /tmp/urbanflow-modern-state --inventory-only
python experiments/modern_forecasting/operations/monthly.py --state /tmp/urbanflow-modern-state --bootstrap
python -m pytest -q experiments/modern_forecasting/operations/test_monthly.py
```

The serving repository owns the scheduled workflow and the append-only prospective archive. Forecasts are recorded before outcomes are eligible and remain attached to their original versions. Prospective scores describe a next-day monitoring cohort and provide separate evidence from the independent release gate. Official source delays, sparse zones and timestamp ambiguities limit interpretation.

[Serving workflow and release checklist](https://github.com/Sohamgaonkhadkar/UrbanFlow-AI-Spatiotemporal-Demand-Forecasting-Platform/blob/urbanflow-2-review/docs/URBANFLOW_2_REVIEW.md) · [Desktop Model Intelligence](https://github.com/Sohamgaonkhadkar/UrbanFlow-AI-Spatiotemporal-Demand-Forecasting-Platform/blob/urbanflow-2-review/docs/screenshots/urbanflow-2/model-intelligence-desktop.png) · [Mobile Forecast Studio](https://github.com/Sohamgaonkhadkar/UrbanFlow-AI-Spatiotemporal-Demand-Forecasting-Platform/blob/urbanflow-2-review/docs/screenshots/urbanflow-2/forecast-mobile.png)
