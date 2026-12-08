# Modern Yellow Taxi forecasting extension

This study continues the 262-zone feasibility work. It uses May–October 2026 for development and records a candidate for a later independent evaluation. The catalog check on December 8, 2026 found October as the last published Yellow Taxi month. November 2026 through January 2027 remain the untouched review window. [TLC catalog](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) · [Catalog check](evidence/catalog_check.json) · [Frozen candidate](evidence/frozen_candidate.json)

## Methods and geographic resolution

- **Prior-year profile** remains the preregistered reference. It averages same-calendar-month, same-weekday and same-quarter-hour counts across the previous year's eligible file.
- **Seasonal blend** combines the most recent three eligible months with the previous-year seasonal profile adjusted by a bounded recent year-over-year demand ratio.
- **Adaptive ensemble** learns convex weights for recent three-month, prior-year, six-month weekly and trend-adjusted seasonal profiles. Weights vary by start-distance cohort and borough. A regularized smooth absolute-error objective pools small zones within each borough.
- **Top-down hierarchy** fits citywide and borough seasonal ensembles separately, reconciles five borough totals to the citywide count, and allocates borough totals through time-dependent shares. A shrinkage prior pools low-support shares toward released historical borough shares.
- **Sparse-rate shrinkage** smooths adaptive zone forecasts toward a borough count apportioned by past zone shares. Trust in the local curve increases with its volume in released files.
- **Borough-specific ensemble** combines the strongest eligible method for each borough. Its routing was chosen from the May–October development outcomes, so the mixed result is selection-tuned.
- **Poisson residual learning** uses XGBoost with the seasonal blend as a log-rate offset. The model learns regularized multiplicative corrections and predicts nonnegative expected counts.

The modern 30-region crosswalk uses official zone polygons. Region merges join nearby polygons within their borough and preserve shared boundaries where possible. Eight nearest-zone water connections for disconnected components appear explicitly in the crosswalk. The 262-zone models are scored on all eligible zones. The 30-region models are fitted directly and also compared against sums of the same 262-zone forecasts for identical 30-region targets. [Official TLC polygons](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip) · [30-region crosswalk](evidence/regions.json) · [Initial model comparison](evidence/initial_study.json.gz) · [Borough routing decision](evidence/routing.json)

## Information availability

The source gate uses the later of the first local day three calendar months after the trip month begins and the current file version's last-modified timestamp. Monthly snapshots use only files eligible at the first local midnight. Quarterly candidate refits use only labels that have cleared that gate. The latest two eligible label months go to interval calibration and never to weight or booster fitting. The December freeze uses the verified October download after its recorded acquisition time. The historical timestamp reconstruction has no original per-file first-publication receipts.

Rolling forecasts use the last monthly information cutoff and last trained parameter vintage before issue. For fixed comparisons, each lead cohort shares the first eligible vintage throughout May–October. Both cases use the same target grid for direct pairing. The 1-day, 1-week, 1-, 3- and 6-month distances refer to the **start of the requested 12-hour path**, with exact calendar arithmetic. The grid uses days 1–28 and NYC midnight and noon to avoid ambiguous month-end inverses and excludes DST-transition dates. A supplementary run scores all five exact starts off each of 16 literal issue times under the same frozen input vintage at each issue. [Experiment protocol](protocol.json) · [Exact issue paths](evidence/exact_issue_vintages.json)

The forecast features contain calendar signals and delayed TLC profiles only. Forecast paths are independent of earlier predictions and can retain a single immutable vintage from issue through the last quarter hour. The tests perturb unreleased snapshots, verify chronology and exact date alignment, and fail a purported fresh run when months are missing or frozen inputs change. Feature counts, artifact digests and source revisions are pinned in the freeze manifest.

## Development results

| Method | Rolling zones | Fixed zones | Rolling direct 30 | Rolling bottom-up 30 | Paired rolling zone gain, pp (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prior-year profile | 32.06% | 32.03% | 20.07% | 20.07% | +0.00 (+0.00 to +0.00) |
| Fixed seasonal blend | 31.32% | 33.41% | 21.08% | 20.79% | +0.74 (-0.21 to +1.62) |
| Adaptive ensemble | 30.50% | 32.15% | 19.48% | 19.63% | +1.56 (+0.99 to +2.09) |
| Top-down hierarchy | 31.74% | 33.88% | 20.49% | 20.52% | +0.32 (-0.37 to +0.97) |
| Sparse-rate shrinkage | 30.59% | 32.01% | 19.46% | 19.75% | +1.47 (+0.92 to +2.01) |
| XGBoost Poisson residual | 38.33% | 41.61% | 30.01% | 28.90% | -6.27 (-7.74 to -4.76) |
| Borough-specific ensemble | 30.42% | 32.06% | 19.44% | 19.54% | +1.63 (+1.08 to +2.17) |

The comparison covers **4,225,536 distinct zone–quarter-hour outcomes** per vintage design and 21,127,680 paired predictions over the five distances. The paired bootstrap treats all distances for a target day as one draw. Every table cell compares predictions at the same spatial resolution. Lower WAPE at a coarser resolution partly reflects aggregation of local errors.

The frozen **borough-specific ensemble** improved rolling zone WAPE by 5.10% relative to the reference. Its gain was 1.63 percentage points, with a paired 95% interval of +1.08 to +2.17 points. In the fixed-vintage stress test its gain was -0.03 points (-0.83 to +0.65). The route was selected on these data and these scores cannot qualify it for release.

The directly fitted borough-specific model edged the summed zone forecasts by 0.10 WAPE points at the same 30-region resolution. Its paired 95% interval was −0.07 to +0.28 points, so the two approaches are effectively tied on this evidence. The full evidence includes their paired intervals as well as all fixed-vintage 30-region results. [Full study](evidence/study.json.gz) · [Zone and region metrics](evidence/local_metrics.csv) · [Uncancelled zone errors by borough](evidence/borough_zone_errors.json)

### City, borough and local errors

| Aggregation | Baseline WAPE | Candidate WAPE | Candidate MAE | Candidate bias | Candidate WAPE gain (95% interval, pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| NYC total | 13.51% | 13.87% | 180.270 | +7.62% | -0.36 (-1.44 to +0.66) |
| 262-zone points | 32.06% | 30.42% | 1.509 | +7.62% | +1.63 (+1.08 to +2.17) |
| Bronx | 88.33% | 88.33% | 6.242 | +62.76% | +0.00 (+0.00 to +0.00) |
| Brooklyn | 53.48% | 54.20% | 22.510 | +39.68% | -0.72 (-2.51 to +0.92) |
| Manhattan | 12.42% | 12.94% | 147.119 | +5.13% | -0.52 (-1.53 to +0.43) |
| Queens | 31.14% | 25.86% | 29.497 | +17.30% | +5.28 (+4.52 to +6.09) |
| Staten Island | 178.91% | 178.91% | 0.227 | +12.85% | +0.00 (+0.00 to +0.00) |

The original Bronx WAPE of **189.67%** corresponds to 125,197 observed pickups and 203,772 predicted across 759,552 zone–quarter-hours. 87.65% of those zone-quarters had no pickups. MAE was 0.313 pickups per zone-quarter and aggregate signed bias was +62.76%. When predictions and labels are summed before scoring, borough-total WAPE was 88.68% and MAE was 6.29 pickups per quarter hour. Low volume amplifies percentage errors, and the large positive bias shows systematic overprediction. The chosen route retains the baseline in the Bronx. [Bronx zone inputs and metrics](evidence/study.json.gz)

### Forecast-start distances

| Start after issuance | Rolling baseline | Rolling candidate | Fixed cohort baseline | Fixed cohort candidate | Single-issue sample baseline | Single-issue sample candidate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 day | 32.06% | 29.26% | 32.06% | 31.57% | 36.86% | 34.52% |
| 1 week | 32.06% | 29.39% | 32.06% | 31.48% | 37.56% | 36.42% |
| 1 month | 32.06% | 29.77% | 32.06% | 31.39% | 36.11% | 34.77% |
| 3 months | 32.06% | 31.17% | 32.06% | 32.47% | 37.45% | 36.26% |
| 6 months | 32.06% | 32.54% | 31.92% | 33.42% | 38.50% | 37.63% |

Bias is signed and expressed relative to observed pickups. MAE is expressed as pickups per quarter hour at the listed resolution. A positive paired WAPE gain favors the candidate.

## Predictive uncertainty

For forecasts at each lead, normalized absolute residuals from the calibration months set separate 80% and 90% split-conformal cutoffs. Residuals are pooled by borough and predicted rate category at local resolution and estimated independently at borough and city resolution. A count-scale adjustment widens intervals as expected volume and dispersion grow. Calibration uses retrospective forecasts with information-vintage features and the model fitted before the calibration target months. Time dependence and changing demand can reduce coverage. These are empirical coverage measurements, with no guaranteed nominal coverage over future regime shifts.

| Start distance | Rolling zone 90% coverage | Rolling mean width | Fixed zone 90% coverage | Fixed mean width |
| --- | ---: | ---: | ---: | ---: |
| All | 94.59% | 6.96 | 95.40% | 7.20 |
| 1 day | 93.20% | 6.39 | 94.55% | 6.74 |
| 1 week | 93.32% | 6.44 | 94.58% | 6.73 |
| 1 month | 93.68% | 6.57 | 94.67% | 6.72 |
| 3 months | 95.15% | 7.06 | 95.74% | 7.22 |
| 6 months | 97.62% | 8.36 | 97.44% | 8.59 |

Widths are in pickups per zone-quarter. The nominal 90% band covered 95.67% of rolling zone-quarter observations with a forecast below one pickup and 91.73% when a forecast was five or more. The 1-day fixed-vintage city band covered only 84.20%, showing that high pooled local coverage can coexist with undercoverage at city scale. The detailed score retention includes 80% coverage, city and borough intervals, and 90% coverage by predicted volume. [Detailed scores](evidence/study.json.gz)

## Review and recommended architecture

Use a separate modern model family with an immutable TLC release manifest, direct seasonal inference and audited versioned geography. Preserve coherent city and borough reports by summing the chosen zone forecasts. Support separately labeled 30-region forecasts when zone-level precision is inadequate. The release gate should retain the 262-zone baseline comparison and inspect both aggregated borough error and zone errors grouped by borough. Report absolute error and observed volume alongside WAPE in sparse zones.

The fresh acceptance gate requires at least 5% relative 262-zone rolling WAPE gain over the prior-year profile, a positive lower paired confidence bound, and no borough increase over 2 WAPE points or 5% relative MAE. The planned fresh scorer keeps the chosen ID, checks historical artifact and data hashes, and reconstructs dated weights for issue cutoffs preceding the freeze. Separately archive prospective predictions from the frozen candidate to validate them as outcome files arrive. The 7-day paired block bootstrap keeps models and all lead cohorts on the same calendar-day draws.

Production and the frozen historical model were left intact. The modern results remain offline research. The rolling/fixed forecasts show conditional performance on the examined period, and the selection gate has yet to run on independent labels.

## Reproduce

Run from this directory with Python 3.12 and the parent feasibility data already prepared using its [setup instructions](../README.md). Use the same official input hashes. A normal uncached run fits all historical parameter vintages. The first score identifies the borough routing. The second score applies that frozen rule.

```bash
python -m pip install -r requirements.txt
curl -fL https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip -o /tmp/urbanflow-modern/metadata/taxi_zones.zip
python geography.py /tmp/urbanflow-modern/metadata/taxi_zones.zip \
  /tmp/urbanflow-modern/metadata/taxi_zone_lookup.csv /tmp/regions.json
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python run_study.py --data /tmp/urbanflow-modern \
  --geography /tmp/regions.json --output /tmp/modern-extension
python summarize.py /tmp/modern-extension/local_metrics.csv /tmp/modern-extension/borough_zone_errors.json
python select_route.py /tmp/modern-extension/study.json /tmp/modern-extension/borough_zone_errors.json /tmp/borough-routing.json
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python run_study.py --data /tmp/urbanflow-modern \
  --geography /tmp/regions.json --output /tmp/modern-guarded --routing /tmp/borough-routing.json
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python freeze.py --data /tmp/urbanflow-modern --geography /tmp/regions.json \
  --development /tmp/modern-guarded/study.json --output /tmp/modern-freeze
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python issue_examples.py --data /tmp/urbanflow-modern \
  --routing /tmp/borough-routing.json --model guarded --output /tmp/exact-issue-vintages.json
python -m pytest -q ../test_benchmark.py test_extension.py
```

Fresh evaluation uses the archived freeze, followed by ingestion of the new files into a temporary audit workspace. After the three fresh TLC months appear in the catalog, prepare the same pinned history through January 2027 and use the pre-frozen candidate and bundled fit artifacts. The evaluator checks that historical panel revisions still match before reading any fresh panels. Predictions for earlier issue cutoffs reconstruct their historical parameter vintage under those hashes.

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python run_study.py --data /tmp/fresh-audit \
  --geography evidence/regions.json --output /tmp/fresh-results \
  --fresh-freeze evidence/frozen_candidate.json
```
