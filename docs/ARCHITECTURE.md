# UrbanFlow research architecture

UrbanFlow forecasts retained completed NYC Yellow Taxi pickups for 30 fitted regions at quarter-hour resolution, up to 12 hours out. The research repository owns feature generation, fitting, evaluation and artifact packaging. The serving repository owns immutable forecast issuance, outcome processing, model decisions and visualization. [Serving architecture](https://github.com/Sohamgaonkhadkar/UrbanFlow-AI-Spatiotemporal-Demand-Forecasting-Platform/blob/urbanflow-lifecycle/docs/ARCHITECTURE.md)

```mermaid
flowchart TB
    Trips["Coordinate-bearing completed trips"] --> Target["Stable trip IDs, coordinate / fare / distance filters"]
    Geo["Offline fit: scaler and 30 MiniBatch K-means centers"] --> Regions
    Target --> Regions["Scale pickups and assign to nearest fixed center"]
    Regions --> Panel["Dense 15-minute counts by pickup quarter and region"]
    Panel --> Features["Ordered causal lags, rolling windows, time and calendar features"]
    Panel --> AsOf["Regional observations with event and availability times"]
    Seals["Feed arrival records and independent interval seals"] --> AsOf
    AsOf --> Ledger["Local ledger issues as-of forecasts and scores delayed labels"]
    Ledger --> Outcomes
    Features --> Folds["Chronological folds: March to April, March–April to May"]
    Folds --> Paths["Frozen-recipe v4 recursive forecasts on each evaluation fold"]
    Paths --> Comparisons["Paired median calibrations and direct residual booster"]
    Comparisons --> Estimates["All-lead error, regional slices and paired block bootstrap"]
    Features --> June["Sealed June benchmark with frozen v4"]
    June --> Evidence["Serving /model/metrics and opening Model Operations view"]
    Outcomes["Serving ledger: completed, nonoverlapping forecast windows"] --> LocalFit["Offline replay candidate fit"]
    LocalFit --> Manifest["JSON artifact, manifest, data and feature fingerprints"]
    Manifest --> Gate["Serving release gate, later compatible holdout only"]
```

Final counts use pickup time for the target and source sealing time for visibility. Each raw trip's dropoff and arrival must be at or before its bin's seal. Both pickup and dropoff coordinates are needed for the original filters. The replay adapter validates the seal chronology, deduplicates stable trip IDs and emits all 30 region counts, including zeros. The frozen aggregate predates the ledger and has no per-trip arrival record. [Data contract and reproduction](LOCAL_LIFECYCLE_RESULTS.md#reproduce-the-experiments)

| Path | Evidence |
| --- | --- |
| Frozen June 2016 benchmark | 55 origins, 79,200 outcome points, 11.6086% 12-hour cumulative WAPE. |
| April–May chronological development | 112 origins, 161,280 paired points. The strongest numerical gain was 0.0019 percentage points and its paired interval spans zero. |
| Candidate fit from completed replay outcomes | Three June origins and 4,320 outcome points. The manifest records fit-only error and the full artifact contract. |
| Release engineering demonstration | Isolated synthetic labels exercise rejection, promotion and rollback in the real prediction routes. |
| Historical promotion | Requires independent later labels compatible with the original coordinate-based target and source seals. |

Fitted challengers link to the frozen model, geography and feature schema by SHA-256. The service validates the package on registration and when resolving the active pointer. The Vercel preview opens on the sealed historical benchmark. Its separate synthetic release view reads the versioned replay recording. [Experiment reports](LOCAL_LIFECYCLE_RESULTS.md) · [Replay training manifest](../reports/local_lifecycle/replay_training_manifest.json)
