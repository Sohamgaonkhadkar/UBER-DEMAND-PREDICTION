# UrbanFlow research architecture

The research task forecasts completed New York City Yellow Taxi pickups for 30 fixed regions at 15-minute resolution. Forecast targets extend to 12 hours. The production baseline is the frozen v4 calendar-feedback XGBoost model. The lifecycle work adds offline candidate evaluation, packaging and a serving-side gate. [Serving architecture](https://github.com/Sohamgaonkhadkar/UrbanFlow-AI-Spatiotemporal-Demand-Forecasting-Platform/blob/urbanflow-lifecycle/docs/ARCHITECTURE.md)

```mermaid
flowchart LR
    Archive["Frozen March to May v4 forecasts and labels"] --> Folds["Chronological development folds"]
    Folds --> Fit["Median corrections and direct residual booster"]
    Fit --> Compare["Paired WAPE and uncertainty"]
    Compare --> Package["Checksummed candidate artifact"]
    Package --> Gate["Serving-side release gate"]
    Later["Compatible later holdout with as-of labels"] --> Gate
    Fixture["Synthetic release fixture"] --> Demo["Recorded replay demo"]
    June["Sealed June 2016 benchmark"] --> Audit["Independent v4 reproduction"]
```

## Two evaluation paths

| Path | Inputs and output |
| --- | --- |
| Frozen benchmark audit | Reproduce all June predictions and measure errors by lead. The original evidence remains unchanged. |
| Lifecycle candidate research | Fit each correction on earlier archived origins and test it on later aligned development folds. Write JSON artifacts and paired results. |
| Compatible future evaluation | Use independently finalized counts with event and availability timestamps, then evaluate a candidate on a later untouched holdout. |
| Release engineering demo | Use isolated synthetic labels to exercise candidate rejection, promotion and rollback. |

## Current state of the forecasting problem

Frozen v4 remains the default at 11.6086% cumulative 12-hour WAPE on the sealed June benchmark. On April–May development folds, the direct residual head reached 11.3705% versus 11.3724% for fold-specific v4. The paired interval spans zero and first-step error rose. The two median corrections also failed to improve cumulative error. [Full experiment results](LOCAL_LIFECYCLE_RESULTS.md)

The benchmark assigns trips to regions from pickup coordinates and filters both pickup and dropoff coordinates. The available July 2016 files contain zone IDs and cannot recreate that contract. A compatible later holdout still needs source-confirmed trips and finalization timestamps. [Replay input contract](LOCAL_LIFECYCLE_RESULTS.md#reproduce-the-experiments)

`urbanflow/ml/lifecycle/` owns the calibration fits, direct residual experiment, replay-training export consumer, and sealed-count preparation. Serving imports JSON candidates through a checked model contract and records active and previous models in SQLite. The Vercel view exposes a read-only recording of the local replay. [Serving release notes](https://github.com/Sohamgaonkhadkar/UrbanFlow-AI-Spatiotemporal-Demand-Forecasting-Platform/blob/urbanflow-lifecycle/docs/LIFECYCLE_RELEASE.md)
