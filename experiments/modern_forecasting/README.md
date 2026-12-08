# UrbanFlow modern Yellow Taxi forecasting feasibility

The study evaluates NYC Yellow Taxi pickup counts across 262 TLC zones at 15-minute resolution. The target is a count of records in the official Yellow Taxi files. It measures realized pickups, which reflect traveler demand and available taxis together. The study uses its own benchmark and geography. UrbanFlow's frozen 2016 model and its release workflow remain in the historical model family.

## Source data and geography

The official catalog lists all 12 Yellow Taxi months in 2024 and 2025 and January through October in 2026. The study downloaded and hashed all 34 Parquet files. TLC describes a typical two-month publication delay. Object timestamps record the current version's last modification and cannot establish first-publication dates. The study stores URL, byte length, SHA-256, ETag, last-modified time and mutually exclusive row exclusions for each file. [TLC catalog and publication policy](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) · [Yellow Taxi data dictionary](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf) · [Source manifest](evidence/source_manifest.json)

Use official `PULocationID` keys 2–263 and the matching NYC polygons. The shapefile contains all 262 selected IDs exactly once and additionally includes Newark Airport, ID 1. Rows with Newark, unknown ID 264, outside-NYC ID 265, invalid location IDs, or pickup times outside the file's named month do not contribute to this NYC target. Parquet pickup timestamps are NY local without an offset. The benchmark excludes both daylight-saving transition dates in each applicable year. Zero counts represent no qualifying pickups inside a successfully read month and valid local day. Missing files or excluded days do not generate zero labels. [Zone lookup](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv) · [Zone shapefile](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip)

| Year | Linked and downloaded | Source records | Retained NYC pickups |
| --- | --- | ---: | ---: |
| 2024 | January–December | 41,169,720 | 40,791,093 |
| 2025 | January–December | 48,722,602 | 48,344,446 |
| 2026 | January–October | 37,945,493 | 37,764,289 |

Across the current versions, last modification was 19–84 UTC calendar days after month end, with a median of 48 days. The September 2026 file was last modified October 29, and October's file was last modified December 7. The catalog listed October as latest at the recorded download.

## Feature availability contract

| Input | Eligibility at issuance | Forecast use |
| --- | --- | --- |
| Target calendar and federal holidays | Deterministic from the requested valid time and holidays known at issuance | Always available for quarter hour, weekday, month and holiday features |
| TLC seasonal profiles and prior-year counts | For this retrospective study, the later of the first NY-local day of the third month after the pickup month begins and the current snapshot's last-modified time. For January trips the nominal date is April 1. Rolling benchmarks use the first NY-local midnight of each month | Calculate weekday × quarter-hour means and a 364-day aligned baseline only from eligible inputs. Freeze the inputs for all steps in a forecast |
| Verified TLC publication in production | Use the first successful acquisition time recorded for the exact checksum and source. A newer revision has its own timestamp and bundle version | Refresh monthly inputs without requiring recent trip data. Mark delayed or missing months and fall back to the last complete bundle |
| Observed weather | Observation valid time and first successful ingestion time must precede issuance | Optional recent-context input for future evaluation |
| Numeric weather forecast | Archived model initialization and verifiable product availability must precede issuance, and the forecast must cover the requested valid time. Store the provider, run, availability time, location/grid and units | Weather-aware variant inside the validated range. Use the calendar model when weather is unavailable or the requested start lies beyond the provider's validated reach |
| Outcome labels | Wait for the corresponding TLC source to become available and pass coverage checks. Identify source revisions and send duplicate ingestions through the existing idempotent path | Delayed scoring, monitoring and later training only |

A file's availability under the retrospective contract is conservative relative to its current object timestamp. Without historical download receipts, it remains a reconstruction. The example CLI can use the verified October file on December 8 because the actual download was recorded before the issued forecast.

## Experiment protocol

Model weights used 1,140,224 training rows from 1-in-6 sampled target times from February–October 2025, including every zone at each sampled time. Observations were masked using the simulated issue cutoff before model features were computed. January–February 2026 were the development comparison. March–April were embargoed from scoring and tuning. The method and parameters were frozen before scoring May–October 2026. The rolling run issues two disjoint 12-hour paths per day, at midnight and noon ET, with monthly availability refreshes. The fixed-vintage run uses the May 1 midnight information set for all six months. Rolling profiles may incorporate an earlier holdout month once its release is eligible. Fixed-vintage profiles never use any holdout observations.

The primary metric is cumulative 12-hour WAPE, the sum of absolute errors over all 48 steps divided by the sum of observed pickups. The JSON also reports individual-step errors, MAE, RMSE, signed bias, borough WAPE and median zone WAPE for zones with at least 1,000 observed holdout pickups. A paired circular 7-day block bootstrap compares the strongest development ML model with the strongest development seasonal baseline. Scores across all target bins give high-volume zones more influence. [Frozen protocol](protocol.json) · [Development decision](evidence/development_frozen.json) · [Full benchmark](evidence/benchmark.json)

## Results

| Model | Jan–Feb development | May–Oct rolling holdout | May–Oct fixed-vintage holdout |
| --- | ---: | ---: | ---: |
| Seasonal naïve, 364 days | 37.65% | 36.81% | 36.81% |
| Latest three eligible months | 36.54% | 31.52% | 31.56% |
| Prior-year monthly profile | 35.03% | 31.97% | 31.97% |
| Recent plus scaled prior-year profile | 35.75% | 29.73% | 30.90% |
| Regularized Poisson GLM | 50.16% | 33.48% | 32.87% |
| XGBoost Poisson | 39.24% | 33.47% | 35.36% |
| LightGBM Poisson | 39.67% | 34.11% | 35.87% |

The **prior-year monthly profile** was selected at 35.03% development WAPE from 1,483,968 points. It scored 31.97% in both holdout modes, since its eligible previous-year profile was already available at the first issue time. The six-month holdout covers 368 rolling origins, 4,627,968 zone–step values and 22,995,734 observed pickups.

XGBoost was the best ML model by development WAPE. On the rolling holdout its error was 1.50 percentage points higher than the selected profile, with a paired 95% interval of 0.45 to 2.61 points. The simple recent/seasonal blend scored best on the holdout. Treat that result as a hypothesis for a new independently held-out period. The blend was not selected on development.

The preselected profile had rolling first-step WAPE of 33.49%, 12-hour cumulative WAPE of 31.97%, and individual step-48 WAPE of 32.64%. Weighted citywide error masks large geographic variation. Manhattan WAPE was 25.73%, while Bronx WAPE was 189.67%. The median among 210 zones with at least 1,000 observed pickups was 159.21%. These gaps are material to a citywide deployment decision.

### Modern-date forecast examples

The recorded CLI runs issued on December 8, 2026, used the TLC snapshot verified that morning, and projected JFK Airport pickups for the same day and for a start six calendar months out. The future starts retain their original ISO timestamps and offsets. An additional run crossed the November fall-back hour and kept both offsets and distinct valid instants. [15-minute forecast](evidence/forecast-today-15min.json) · [12-hour forecast](evidence/forecast-today-12h.json) · [Six-month-ahead start](evidence/forecast-six-month-start.json) · [DST fold](evidence/forecast-dst-fold.json)

## Weather feasibility

The live NWS point endpoint resolved downtown Manhattan to grid OKX 33,42. On December 8 the hourly endpoint returned forecast data through December 14, and the LaGuardia station returned a temperature observation for 06:05 ET. Current API results demonstrate availability now. They cannot reconstruct an old issue-time forecast. An NWS response's generation and update fields should be persisted with the first-seen timestamp. [NWS API](https://www.weather.gov/documentation/services-web-api) · [NYC grid forecast](https://api.weather.gov/gridpoints/OKX/33,42/forecast/hourly)

The NOAA HRRR S3 archive returned six-hour run indexes for sampled dates in 2024, 2025 and 2026, with 2 m temperature, surface gust and accumulated precipitation. The example October 15 run initialized at 12:00 UTC. Its six-hour GRIB object was last modified at 12:58:55 UTC, so the run cannot be used for an issuance at 12:00 UTC. Full retrospective coverage and the associated improvement have yet to be measured. Weather remains outside the baseline study. For the next evaluation, extract only the required messages, sample on zone centroids or documented grid assignments, ingest units explicitly, and replay with archived publication metadata. Accumulated precipitation must be converted from the proper accumulation window. Avoid using realized future weather, reanalysis, or stitched forecasts that cannot establish their original issuance. [NOAA HRRR public archive](https://registry.opendata.aws/noaa-hrrr-pds/) · [Sample archived run index](https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.20261015/conus/hrrr.t12z.wrfsfcf06.grib2.idx) · [Weather checks](evidence/weather_sources.json)

## Recommended application architecture

1. **Build immutable monthly input bundles.** Poll the TLC catalog, record acquisition timestamps, hash and validate each file, and aggregate by pickup zone and quarter hour. Publish versioned profile tables, geography, the last eligible observation month, and a release manifest. Keep raw trips and backtests out of the serving container.
2. **Use direct multi-step inference.** A calendar and released-profile model can produce expected counts for every valid time in a 1–48 step path. It requires no current-day pickup history. Carry both issue and valid time through timezone conversion. Permit requested starts from today up to six calendar months out, and expose lead to the first slot. Label distant starts as seasonal outlooks. Report uncertainty only after calibration on independently reviewed issue-time backtests.
3. **Isolate registry compatibility.** Use a distinct modern model family, target/geography hashes, artifact pointer and rollback pointer. Reuse immutable artifacts, score completeness checks, paired evaluation, decision logs and idempotent outcome ingestion. The historical registry is currently bound to v4 and its 30 fitted clusters, so generalize only the shared mechanics. Enforce a comparative gate against a modern seasonal baseline and subgroup checks for high-volume zones and unusual days.
4. **Keep the existing UI surface.** Add an explicit opt-in modern mode to Forecast Studio, reusing its typography, controls, animation and chart layout. Provide a searchable TLC zone selector, the official polygon geography, and clear values for issue time, source freshness, uncertainty and origin-to-start lead. Keep the existing region identifiers, endpoints, benchmark and replay pages in historical mode.
5. **Score after publication.** Link every issued path to its input bundle, model artifact and weather run where applicable. When a complete new monthly target arrives, score once per evidence version. Track coverage, delay, error by horizon and month, borough and high-traffic zone error, and outages. Use sequential independent review before granting any production promotion.

No new independent later period was available for this six-month window at study time. Sporting events, holidays, unusual weather, slow changes in taxi supply and DST need dedicated review. The forecast ranges shown in the example files are deterministic point forecasts. No uncertainty envelope was calibrated in this pass.

## Reproduce

Use Python 3.12, the pinned study requirements, curl, and a writable data directory with roughly 3 GB available. Preserve the SHA-256 values in `evidence/source_manifest.json` to detect a revised source file. The scripts place raw files, generated panels and fitted models in the chosen data directory.

```bash
python -m pip install -r requirements.txt
mkdir -p /tmp/urbanflow-modern
cp protocol.json /tmp/urbanflow-modern/
python prepare_data.py --root /tmp/urbanflow-modern | tee /tmp/urbanflow-modern/ingestion.log
python development_manifest.py --root /tmp/urbanflow-modern
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python benchmark.py --root /tmp/urbanflow-modern \
  --phase develop --manifest /tmp/urbanflow-modern/metadata/source_manifest.development.json
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python benchmark.py --root /tmp/urbanflow-modern --phase holdout
python -m pytest -q test_benchmark.py
```

To reproduce a December 8 example with the frozen artifact and a verified October publication, use the acquisition and issue timestamps in the archived example and manifest. A fresh run must issue after that run's own recorded acquisition time to use `--use-observed-releases`.

```bash
python forecast_example.py --root /tmp/urbanflow-modern \
  --issued-at <offset-aware-issue-time> --start <offset-aware-quarter-hour> \
  --location-id 132 --steps 48 --use-observed-releases
```
