# Modern TLC forecast routing by distance

This study freezes a second modern forecasting candidate for an experimental preview. It keeps the earlier candidate, sources, and metrics in [the extension study](../extension/README.md). The official catalog still ends at October 2026. November 2026 through January 2027 are reserved for independent evaluation. [NYC TLC trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)

## Development design

May–October 2026 is development evidence. Forecast paths start at 00:00 and 12:00 New York time on days 1–28 and contain 48 quarter-hours. Same-day, one-day, one-week and one-, three- and six-month cohorts use exact calendar distances. Rolling forecasts use the first local midnight of the simulated issuance month. Each fixed-vintage cohort retains its first input/parameter vintage through the development period. Files become eligible after the later of the conservative month-plus-three cutoff and the current object timestamp. The deployed research snapshot uses the observed acquisition timestamp for files already retrieved and pins these bytes. Future observations and weather are absent.

The model compares the prior-year seasonal profile, a convex recent/weekly/annual/trend ensemble, and its bias-corrected variant. The bias multiplier is fit on two withheld earlier eligible months. It shrinks borough ratios toward a city ratio and caps their range. Routing selects models per borough and forecast-start cohort under both rolling and fixed guardrails. The forecast-view routing uses the smallest calendar bound that contains the chosen start. The six-month route uses the prior-year profile. Direct 30-region forecasts are evaluated separately; the API adds the 262-zone predictions to obtain coherent region, borough and city totals. [Protocol](protocol.json) · [Frozen routing and fitted coefficients](evidence/frozen.json)

## Development WAPE

| Start distance | 262 rolling prior-year | 262 rolling adaptive | 262 rolling routed | 262 fixed prior-year | 262 fixed adaptive | 262 fixed routed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Same day | 32.06% | 29.34% | 29.37% | 32.06% | 30.64% | 30.14% |
| One day | 32.06% | 29.36% | 31.37% | 32.06% | 31.73% | 31.90% |
| One week | 32.06% | 29.49% | 31.41% | 32.06% | 31.65% | 31.91% |
| One month | 32.06% | 29.89% | 31.52% | 32.06% | 31.55% | 31.89% |
| Three months | 32.06% | 31.28% | 32.06% | 32.06% | 32.56% | 32.06% |
| Six months | 32.06% | 32.48% | 32.06% | 31.92% | 33.24% | 31.92% |

| Spatial scoring | Rolling prior-year | Rolling routed | Fixed prior-year | Fixed routed |
| --- | ---: | ---: | ---: | ---: |
| 262 zones | 32.06% | 31.30% | 32.04% | 31.64% |
| Direct 30 regions | 20.07% | 19.24% | 20.10% | 19.64% |
| 30 regions summed from zones | 20.07% | 19.45% | 20.10% | 19.87% |

The routed rolling 262-zone gain is 2.37% relative with a paired 95% gain interval of +0.67 to +0.87 WAPE points. Routing is selected on this evidence. The Bronx's aggregate rolling WAPE was 88.33% for prior-year, 91.60% for adaptive, and 110.47% after calibration. Signed bias moved from +62.76% to +69.23% and then +94.83%. That deterioration justifies retaining the prior-year fallback for the Bronx in this policy. Same-day Queens is the only 262-zone route using calibrated multipliers. Detailed scores include borough metrics, city totals, local errors grouped by borough, and paired intervals. [Full development scores](evidence/development.json.gz)

## Reproduce and evaluate

Prepare the verified January 2024–October 2026 input panels with [the TLC ingestion instructions](../README.md). From this folder, use Python 3.12 and the [extension dependencies](../extension/requirements.txt).

```bash
python -m pip install -r ../extension/requirements.txt
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 python study.py --data /tmp/urbanflow-modern \
  --geography ../extension/evidence/regions.json --output /tmp/distance-development
python -m pytest -q test_distance.py
python export.py --data /tmp/urbanflow-modern --frozen evidence/frozen.json \
  --geography ../extension/evidence/regions.json --output /tmp/modern-serving-bundle
```

The export contains weekly aggregate counts, their availability, geography and immutable model metadata. The archived candidate is the reference for reproducing deployment. A retrained research freeze has a new timestamp. The independent evaluator requires the reserved monthly files and verifies the archived protocol, geography, code, and historical panel digests before loading the fresh panels. It preserves the 5% relative rolling WAPE criterion, positive lower paired confidence bound and borough limits on WAPE and MAE. Run from the same directory once the three reserved months are officially published.

```bash
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 python study.py --data /tmp/fresh-tlc \
  --geography ../extension/evidence/regions.json --output /tmp/distance-independent \
  --fresh evidence/frozen.json
```
