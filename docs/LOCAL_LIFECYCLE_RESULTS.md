# UrbanFlow lifecycle and forecasting results

Keep the existing research and serving repositories. This upgrade uses the same completed-trip target, 30 fitted regions, feature order, New York event time and 15-minute to 12-hour forecast contract. Research owns fitting and evidence. Serving owns the portable model contract, replay, registry, API and operational view. A future benchmark that forecasts TLC taxi-zone targets or actual ride requests would need its own task definition and release history.

The inspected default and requested branch were both `main`. Research started at `dcb17f404d0e5d9083b0db21877d54508a28a5a0` and serving at `f2c405ba295bd02fb52b4911c8b85123e52ccb31`. The research and serving changes are on `urbanflow-lifecycle`. The local release workflow and hosted read-only demo are described in [the current architecture](ARCHITECTURE.md).

## June 2016 baseline reproduction

I recomputed metrics from the sealed arrays and reran portable inference against all 55 original origins, each 13 elapsed hours apart. Each method used the same 79,200 outcome points across 30 regions and 48 leads. Frozen v4 and weather forecasts agreed with the archived paths within `1.14e-13` retained trips per point. The weekly seasonal reference agreed exactly. The original June benchmark and model artifacts remain byte-identical in Git. The [frozen audit ledger](../reports/local_lifecycle/june_audit.json) includes every individual lead.

| Forecast on June 2016 | 15-min WAPE | Cumulative 12-h WAPE | Lead-48 WAPE | 12-h MAE | 12-h bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weekly seasonal naive | 18.6495% | 15.5710% | 18.4952% | 19.5292 | −1.4633% |
| Frozen v4 | 9.7507% | 11.6086% | 13.5862% | 14.5595 | +2.5667% |
| Experimental weather | 9.6992% | 11.4395% | 13.4784% | 14.3474 | +1.7779% |

The archived v4 95% moving-block interval for cumulative June WAPE is 10.7556% to 12.5330%. The weather result is a reproduction of a reused diagnostic window. The archived May gain missed the weather experiment's own promotion threshold. No new challengers were scored against June. WAPE is forecast error. Bias is signed error divided by actual volume.

### Feature and data trace

The API interprets offset-free times in `America/New_York` and rejects ambiguous, nonexistent or misaligned inputs. An origin denotes the start of the first target bin. For example, a 12:00 issue predicts the 12:00–12:15 bin first and uses the 11:45 bin and earlier as context. The original calendar-feedback model combines a global 599-tree estimator, ordering the 46 columns by the fitted schema, with a training-only calendar profile. It feeds the resulting all-region prediction into the next step. The training cutoff is May 31, 2016 22:00 New York time, exclusive. The latest fitting label starts at 21:45. After the cutoff, truth enters inference only as historical context for later origins. The legacy feature union is not the fitted order.

The fixed K-means labels are determined by scaled point coordinates with ordered longitude and latitude. The original target retains completed Yellow Taxi trips within both pickup and dropoff coordinate rectangles, at fares from $0.50 to $81.00 and distances from 0.25 to 24.43 miles. It counts such trips in their pickup quarters. Pickup time alone cannot establish the retained label. Dropoff, final fare and distance, feed arrival, and source count finalization all matter. The dense historical panel assumes complete source days. It contains no per-trip arrival log. ERA5 fields use origin UTC hour minus three hours and stay fixed through recursion. That timestamps a meteorological observation retrospectively and cannot certify original publication availability.

I read the official June and July 2016 Parquet schemas. The July file has 10,294,080 raw rows according to its footer, with `PULocationID` and `DOLocationID` but no pickup or dropoff coordinates. The available city coordinate API returned HTTP 503 for the bounded July sample request. A zone represents an area and cannot reconstruct which individual pickups cross a fixed fitted cluster boundary or whether each pickup and dropoff passed the original coordinate bounds. I found no verified, untouched later period for the original target. The July schema check used footer metadata without reading July labels. A zone-based study would start with a distinct target, region definition and baseline.

## Chronological development experiments

The archived March–May fold forecasts are out-of-fold predictions of the v4 recipe at each fold's own cutoff. Fit on March and predict April, then fit on March–April and predict May. All four comparators use 112 aligned evaluation origins, 161,280 outcome points and 20,876,388 retained-trip counts. March contributes 57 initial fit origins. The exported packages refit the selected correction forms on all 169 archived development origins for future evaluation. The development comparisons use their fold-specific fits. They describe development evidence after those folds had already been examined historically.

| April–May | 15-min WAPE | Cumulative 12-h WAPE | Lead-48 WAPE | 12-h MAE | 12-h bias | Paired 12-h gain 95% interval, pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Weekly seasonal naive | 14.5917% | 15.3230% | 14.5788% | 19.8344 | +1.1505% | [−4.3929, −3.4095] |
| Fold-specific v4 | 8.0274% | 11.3724% | 11.6995% | 14.7207 | +0.0356% | reference |
| Regional median | 8.0267% | 11.3762% | 11.6986% | 14.7256 | +0.2432% | [−0.0153, +0.0079] |
| Regional median by lead group | 8.0479% | 11.3822% | 11.7034% | 14.7334 | +0.2616% | [−0.0269, +0.0073] |
| Pooled direct residual booster | 8.0786% | 11.3705% | 11.7353% | 14.7182 | +0.3638% | [−0.0447, +0.0503] |

The paired bootstrap uses 1,000 resamples of three consecutive origins, separately within each evaluation fold, and pools the resampled absolute error and actual counts. Positive gain means the challenger lowered WAPE. The [development ledger](../reports/local_lifecycle/development.json) includes all 48 leads, fold scores, counts, and latency summaries.

The regional diagnosis motivates calibration, but the fitted bias did not generalize consistently. v4's highest regional WAPE values were in regions 2, 24 and 28 at 37.92%, 35.45% and 32.17%. Those regions each account for less than 0.23% of evaluated volume. Region 24 was underforecast by 11.10%. Low-count rows below 34 trips had 27.72% WAPE versus 9.35% for rows with at least 171 trips. The thresholds were taken from March counts, and April–May realized volumes were used only to describe error. The v4 peak-hour slice was 10.72% WAPE, compared with 11.73% for other hours. Lead-48 WAPE exceeded first-step WAPE by 3.67 points.

An additive median correction counteracts persistent regional bias. The pooled direct residual challenger tests whether a small tree model can learn region, lead, clock and forecast-path effects from causal v4 predictions. Its nine correction features come from the v4 path and the target timestamp. All correction steps are computed without feeding corrected values into subsequent leads. It still pays for the v4 recursion and should be described as a direct residual head, not a standalone direct forecast. The head improved May WAPE by 0.0293 points and worsened April by 0.0254 points. Pooled gain was 0.0019 points, the interval crosses zero, and first-step error rose. There is insufficient evidence to release any challenger as a better model.

In the measured Linux run, cold 48-step p95 latency over 28 sampled June origins was about 668 ms for v4, 230 ms for the archived weekly implementation and 770 ms for weather. Postprocessing-only p95 over the development paths was below 0.01 ms for either median correction and about 1.83 ms for the direct residual head. The head measurement excludes the shared v4 recursion. Absolute timings are hardware, thread and load dependent. The historical release evaluator separately times the full incumbent and candidate paths under the same paired conditions.

## Reproduce the experiments

From the serving checkout, create its documented virtual environment. The experiment commands use that environment for the numeric stack and do not require training dependencies such as MLflow. For research's full original suite, install its original research lock into a dedicated environment. The lock includes the Windows-only `pywin32`; on POSIX, filter that line into a temporary requirements file.

```sh
# Full frozen June inference and positional parity, from serving.
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
PYTHONPATH=backend .venv/bin/python -m operations.audit \
  --v4-evidence ../research/artifacts/v4_20261102/june_primary_predictions.npz \
  --weather-evidence ../research/artifacts/weather_20261102/june_predictions.npz > june-audit.json

# Full aligned development comparison, from research.
cd ../research
PYTHONPATH=urbanflow ../serving/.venv/bin/python -m ml.lifecycle.benchmark \
  --serving-bundle ../serving/backend/bundle --out lifecycle-run
PYTHONPATH=urbanflow:../serving/backend ../serving/.venv/bin/python -m ml.lifecycle.direct_experiment \
  --calibration-dir lifecycle-run

# Quick first-pass fixture, four origins per fold.
PYTHONPATH=urbanflow ../serving/.venv/bin/python -m ml.lifecycle.benchmark \
  --serving-bundle ../serving/backend/bundle --out lifecycle-small --fixture
```

The full development command uses archived v4 and seasonal predictions from the original research pipeline. It validates shapes, aligned origins, fold boundaries and the frozen serving checksums. It trains the new models locally. The original v4 acquisition and training commands are linked from the research README and specified in the frozen protocol for use with the original source inputs. Refit of the original v4 from raw trips was outside this run. Each new run stores code revision and implementation hash, dependency versions, configuration, fold boundaries, data fingerprints, feature schema, evidence scores, and canonical and file artifact checksums. Local JSON and SQLite provide inspectable tracking and registry history without a separate MLflow server. JSON arrays or native XGBoost JSON package the challengers without new executable Python serialization.

For compatible raw replay data, use explicit offsets. Provide `trips.csv` with `trip_id,pickup_at,dropoff_at,available_at,pickup_longitude,pickup_latitude,dropoff_longitude,dropoff_latitude,fare_amount,trip_distance`. The include/exclude filter uses the original coordinate, fare and distance bounds. Provide source-confirmed `seals.csv` with `event_time,sealed_at` for each complete interval, including genuine zero intervals. A source trip cannot arrive before dropoff or after its bin is sealed. A stable ID suppresses exact repeats and conflicting duplicates cause validation errors. The upstream identifiers, arrival log and seals must be available for a defensible as-of replay. The public aggregate by itself cannot supply them.

```sh
PYTHONPATH=urbanflow ../serving/.venv/bin/python -m ml.lifecycle.prepare_replay \
  --trips trips.csv --seals seals.csv \
  --geography artifacts/advanced_20261102/geography.json \
  --batch-id later-window-part-1 --out batch.json
```

Use the serving runbook to ingest the validated batch, replay it, export complete outcomes, train a challenger from the export and evaluate it on later compatible data.

## Reproduced replay candidate and availability test

The [serving training runbook](https://github.com/Sohamgaonkhadkar/UrbanFlow-AI-Spatiotemporal-Demand-Forecasting-Platform/blob/urbanflow-lifecycle/docs/LOCAL_LIFECYCLE.md#train-a-candidate-from-real-replay-outcomes) stages the checked-in panel, issues three nonoverlapping 48-step forecasts and exports their complete paths. From the research root, consume that export and write a model package and its manifest.

```sh
PYTHONPATH=urbanflow ../serving/.venv/bin/python -m ml.lifecycle.train_replay \
  --export ../serving/.local-replay/training.json \
  --feature-schema ../serving/backend/bundle/feature_schema.json \
  --out ../serving/.local-replay/replay-candidate.json \
  --manifest ../serving/.local-replay/replay-training-manifest.json
```

The export contains 4,320 outcomes from June 3–4, 2016 across 30 regions and 48 leads. The median additive correction uses five lead groups and 0.5 shrinkage. Cumulative WAPE on the fitting sample was 11.4629% for frozen v4 and 10.6718% for the fitted candidate. These are in-sample diagnostics. The [run manifest](../reports/local_lifecycle/replay_training_manifest.json) records the data fingerprint, original-scale scores, package hashes, implementation hash and dependency versions. Registration alone leaves the historical registry on v4.

Regenerate the small coordinate-bearing trip fixture used by the serving regression:

```sh
PYTHONPATH=urbanflow ../serving/.venv/bin/python -m ml.lifecycle.prepare_replay \
  --trips urbanflow/tests/fixtures/availability/trips.csv \
  --seals urbanflow/tests/fixtures/availability/seals.csv \
  --geography ../serving/backend/bundle/geography.json \
  --batch-id synthetic-trip-availability \
  --out ../serving/backend/tests/fixtures/trip_availability.json
```

The fixture has two copies of one trip. It was picked up at 12:07, stayed in flight at the attempted 12:15 issuance, completed at 12:22 and arrived at 12:24. At 12:30 a source seal finalizes the 12:00 quarter. The serving test verifies that the original forecast bytes remain unchanged and the complete label contains one retained trip even after retries of the batch. [Serving availability test](https://github.com/Sohamgaonkhadkar/UrbanFlow-AI-Spatiotemporal-Demand-Forecasting-Platform/blob/urbanflow-lifecycle/backend/tests/test_operations.py)

The [serving Model Operations page and screenshots](https://github.com/Sohamgaonkhadkar/UrbanFlow-AI-Spatiotemporal-Demand-Forecasting-Platform/blob/urbanflow-lifecycle/docs/LIFECYCLE_RELEASE.md#model-operations) show these evidence sources separately. The June benchmark opens by default from the model metrics endpoint. The [serving HTTP recording](https://github.com/Sohamgaonkhadkar/UrbanFlow-AI-Spatiotemporal-Demand-Forecasting-Platform/blob/urbanflow-lifecycle/docs/lifecycle-http-verification.json) separately exercises a synthetic release through both ordinary prediction routes. It captures returned values, checksums, rejection, promotion and rollback, then confirms the persisted results across separate Uvicorn processes.

## What the work supports on a résumé

- Reproduced a 79,200-point frozen spatiotemporal benchmark across 55 origins and independently matched serving predictions to archived inference.
- Designed a durable local event-time replay and release workflow with input and model fingerprints, idempotent processing, delayed-data alerts, paired promotion gates, and rollback.
- Ran three chronological challengers over 161,280 paired development outcomes, quantified uncertainty, and used the resulting evidence to retain the incumbent.
- Trained and registered a calibration candidate from 4,320 complete replay outcomes. Demonstrated a passing synthetic release and restored the prior model through the same local registry. Synthetic release scores describe the engineering demo.
