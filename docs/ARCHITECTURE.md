# UrbanFlow research architecture

UrbanFlow forecasts retained completed NYC Yellow Taxi pickups for 30 fitted regions at quarter-hour resolution, up to 12 hours out. The research repository owns feature generation, fitting, evaluation and artifact packaging. The serving repository owns immutable forecast issuance, outcome processing, model decisions and visualization. [Serving architecture](https://github.com/Sohamgaonkhadkar/UrbanFlow-AI-Spatiotemporal-Demand-Forecasting-Platform/blob/main/docs/ARCHITECTURE.md)

## Modern TLC forecasting and independent review

The modern family uses official pickup zones and publication-aware profile snapshots. Offline development learns distance and borough routing while an immutable manifest pins its coefficients, code, geography and evidence. The three reserved months require independent evaluation before promotion. A separate scheduled collector sends approved-scope monthly versions to the serving archive and skips the reserved inputs.

![As-of development snapshots train distance routes before the modern candidate is frozen for independent review.](diagrams/modern-evidence.svg)

[Editable Graphviz diagram](diagrams/modern-evidence.dot) · [Modern reproducibility and versioning](URBANFLOW_2_REVIEW.md)

## Data preparation

Completed trips need stable trip IDs and pickup and dropoff coordinates. The adapter applies coordinate, fare, and distance filters, deduplicates each source trip, and assigns pickups with the frozen scaler and nearest of 30 MiniBatch K-means centers. Dense counts include genuine zeros.

![Filtered completed trips map to frozen regions. Regional pickup counts combine with source logs to record when each bin becomes available.](diagrams/trip-preparation.svg)

[Mermaid source](diagrams/trip-preparation.mmd)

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

![Sealed bins feed replay, delayed scoring, and offline candidate training. A compatible independent holdout is required at the serving release gate.](diagrams/replay-release.svg)

[Mermaid source](diagrams/replay-release.mmd)

| Path | Evidence |
| --- | --- |
| Frozen June 2016 benchmark | 55 origins, 79,200 outcome points, 11.6086% 12-hour cumulative WAPE. |
| April–May chronological development | 112 origins, 161,280 paired points. The strongest numerical gain was 0.0019 percentage points and its paired interval spans zero. |
| Candidate fit from completed replay outcomes | Three June origins and 4,320 outcome points. The manifest records fit-only error and the full artifact contract. |
| Release engineering demonstration | Isolated synthetic labels exercise rejection, promotion and rollback in the real prediction routes. |
| Historical promotion | Requires independent later labels compatible with the original coordinate-based target and source seals. |

Fitted challengers link to the frozen model, geography and feature schema by SHA-256. The service validates the package on registration and when resolving the active pointer. The production serving application opens on the sealed historical benchmark. Its separate synthetic release view reads the versioned replay recording. [Experiment reports](LOCAL_LIFECYCLE_RESULTS.md) · [Replay training manifest](../reports/local_lifecycle/replay_training_manifest.json)
