# UrbanFlow research architecture

UrbanFlow forecasts retained completed NYC Yellow Taxi pickups for 30 fitted regions at quarter-hour resolution, up to 12 hours out. The research repository owns feature generation, fitting, evaluation and artifact packaging. The serving repository owns immutable forecast issuance, outcome processing, model decisions and visualization. [Serving architecture](https://github.com/Sohamgaonkhadkar/UrbanFlow-AI-Spatiotemporal-Demand-Forecasting-Platform/blob/urbanflow-lifecycle/docs/ARCHITECTURE.md)

## Data preparation

Completed trips need stable trip IDs and pickup and dropoff coordinates. The adapter applies coordinate, fare, and distance filters, deduplicates each source trip, and assigns pickups with the frozen scaler and nearest of 30 MiniBatch K-means centers. Dense counts include genuine zeros.

```mermaid
---
config:
  htmlLabels: false
  flowchart:
    htmlLabels: false
    nodeSpacing: 24
    rankSpacing: 32
    curve: linear
---
flowchart TD
  Trips["Filtered, deduped<br/>completed trips"] --> Region["Assign fixed region"]
  Geo["Offline scaler<br/>and 30 centers"] --> Region
  Region --> Panel["15-minute counts<br/>by region"]
  Panel --> Replay["Counts with event<br/>and seal times"]
  Seals["Source arrival<br/>and seal logs"] --> Replay
```

Pickup time determines the target quarter. The bin seal determines availability and follows both dropoff and feed arrival. The frozen aggregate has no per-trip arrival record. [Data contract and reproduction](LOCAL_LIFECYCLE_RESULTS.md#reproduce-the-experiments)

## Chronological evaluation

Ordered causal lags, rolling windows, time and calendar features feed the v4 recipe. Fit on March and evaluate on April, then fit on March–April and evaluate on May. Paired regional median corrections and the direct residual booster use aligned paths. Compare each lead and region, with paired block bootstrap intervals.

```mermaid
---
config:
  htmlLabels: false
  flowchart:
    htmlLabels: false
    nodeSpacing: 24
    rankSpacing: 32
    curve: linear
---
flowchart TD
  Features["Ordered causal<br/>features"] --> Folds["Chronological<br/>development folds"]
  Folds --> Paths["Recursive v4<br/>fold forecasts"]
  Paths --> Compare["Paired challenger<br/>evaluation"]
  Compare --> Evidence["Lead and regional<br/>error with intervals"]
```

The sealed June test is a separate run of frozen v4. Its evidence powers the serving `/model/metrics` endpoint and the opening Model Operations view. [Evaluation results](LOCAL_LIFECYCLE_RESULTS.md)

## Replay training and release handoff

```mermaid
---
config:
  htmlLabels: false
  flowchart:
    htmlLabels: false
    nodeSpacing: 24
    rankSpacing: 32
    curve: linear
---
flowchart TD
  Bins["Sealed replay bins"] --> Ledger["Issue forecasts<br/>and score later"]
  Ledger --> Export["Export complete<br/>nonoverlapping paths"]
  Export --> Fit["Fit candidate offline"]
  Fit --> Package["JSON, manifest<br/>and fingerprints"]
  Package --> Gate["Serving release gate"]
  Holdout["Independent<br/>later holdout"] --> Gate
```

| Path | Evidence |
| --- | --- |
| Frozen June 2016 benchmark | 55 origins, 79,200 outcome points, 11.6086% 12-hour cumulative WAPE. |
| April–May chronological development | 112 origins, 161,280 paired points. The strongest numerical gain was 0.0019 percentage points and its paired interval spans zero. |
| Candidate fit from completed replay outcomes | Three June origins and 4,320 outcome points. The manifest records fit-only error and the full artifact contract. |
| Release engineering demonstration | Isolated synthetic labels exercise rejection, promotion and rollback in the real prediction routes. |
| Historical promotion | Requires independent later labels compatible with the original coordinate-based target and source seals. |

Fitted challengers link to the frozen model, geography and feature schema by SHA-256. The service validates the package on registration and when resolving the active pointer. The Vercel preview opens on the sealed historical benchmark. Its separate synthetic release view reads the versioned replay recording. [Experiment reports](LOCAL_LIFECYCLE_RESULTS.md) · [Replay training manifest](../reports/local_lifecycle/replay_training_manifest.json)
