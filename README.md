# UrbanFlow · Spatiotemporal demand research

UrbanFlow predicts retained NYC Yellow Taxi pickups across 30 fitted regions in 15-minute intervals. This repository contains the spatial processing, causal features, model selection, held-out evaluation and candidate training. The companion serving repository packages inference, event-time replay, monitoring and the checksummed model registry.

[Research architecture](docs/ARCHITECTURE.md) · [Experiments and replay results](docs/LOCAL_LIFECYCLE_RESULTS.md) · [Serving system](https://github.com/Sohamgaonkhadkar/UrbanFlow-AI-Spatiotemporal-Demand-Forecasting-Platform/tree/main) · [Local replay and release runbook](https://github.com/Sohamgaonkhadkar/UrbanFlow-AI-Spatiotemporal-Demand-Forecasting-Platform/blob/main/docs/LOCAL_LIFECYCLE.md)

## UrbanFlow 2.0 review

The modern research family models official Yellow Taxi zones separately from the frozen 2016 benchmark. The final distance-aware candidate remains experimental. The independent evaluation reserves November 2026 through January 2027 and requires reviewed evidence before promotion.

[Modern experiments and freeze](experiments/modern_forecasting/distance/README.md) · [Versioning and evaluation](docs/URBANFLOW_2_REVIEW.md) · [Application screenshots and release checklist](https://github.com/Sohamgaonkhadkar/UrbanFlow-AI-Spatiotemporal-Demand-Forecasting-Platform/blob/urbanflow-2-review/docs/URBANFLOW_2_REVIEW.md)

## Data processing and spatial clustering

The dense January–June 2016 panel contains 66,874,467 retained trips in 524,040 region/quarter-hour rows. Each contribution is a completed trip, assigned by pickup time. Both trip endpoints must pass geographic filters. Fare and distance must also satisfy the research protocol. June comes from NYC Open Data `uacg-pexx`. Trip completion and feed delivery determine when an operational count can be available.

A fitted scaler transforms longitude and latitude. Each pickup takes the nearest of 30 fixed MiniBatch K-means centers. The same map is used during training, inference and replay. Dense counts retain zero bins under the source-completeness assumption. Replay additionally records event time and the time the source sealed the bin.

![Filtered trips map to frozen regions, are counted by quarter, and become available after the source seal.](docs/diagrams/trip-preparation.svg)

[Editable data diagram](docs/diagrams/trip-preparation.mmd) · [Frozen scaler and centers](artifacts/advanced_20261102/geography.json) · [Data and availability protocol](docs/LOCAL_LIFECYCLE_RESULTS.md)

![All 30 fitted regional centroids and central NYC detail](docs/figures/verified-region-centroids.png)

The figure inverse-transforms the frozen centers and displays the model's region IDs as points. [Figure generator](docs/figures/render_centroids.py) · [Standardized-coordinate cluster figure](docs/legacy/pickup-clusters-original.png) · [Figure provenance](docs/legacy/provenance.json)

## Model development and evaluation

Frozen v4 combines a global XGBoost absolute-error estimator, 599 boosted trees and 46 ordered features. Inputs include causal lags, rolling statistics, finite EWMA, New York calendar signals and seasonal anchors. At each lead all 30 predictions are blended with a training-only calendar profile. The blended counts update the lag state for the next step. Warmup requires 1,536 preceding bins. The selected model was frozen before the June test. Its exclusive training cutoff was May 31, 2016 at 22:00 New York time.

![Chronological development uses causal features, freezes the selected model and cutoff, then runs the sealed June test and publishes its evidence.](docs/diagrams/training-evaluation.svg)

[Editable training diagram](docs/diagrams/training-evaluation.mmd) · [Frozen v4 artifact](artifacts/v4_20261102/candidate_v4.joblib) · [Fitted feature schema](artifacts/v4_20261102/feature_schema.json) · [Protocol and selection report](reports/research_driven_forecasting_v4.md)

## Verified forecasting results

The frozen June 2016 benchmark evaluates **79,200 predictions** across **55 non-overlapping origins**, **30 regions** and **48 leads**. Cumulative WAPE pools the selected leads. Individual lead-48 WAPE measures error in the final bin alone.

| Frozen v4 measure | Value |
|---|---:|
| 15-minute WAPE | 9.7507% |
| 12-hour cumulative WAPE | 11.6086% |
| Individual lead-48 WAPE | 13.5862% |
| 12-hour MAE | 14.5595 |
| 12-hour RMSE | 23.9458 |
| 12-hour R² | 0.960489 |
| 12-hour bias | +2.5667% |

The moving-block 95% interval for cumulative WAPE is **10.7556–12.5330%**. The separate 52-feature weather variant scored **9.6992%** first-step and **11.4395%** cumulative WAPE on the reused June diagnostic window. Six ERA5 inputs precede each origin by at least three hours. The archive does not establish their original publication availability. [June audit](reports/local_lifecycle/june_audit.json) · [Frozen predictions](artifacts/v4_20261102/june_primary_predictions.npz) · [Weather experiment](reports/weather_integration_20261102.md)

![June error by individual lead and cumulative score by forecast origin](reports/v4_20261102/final_horizon_and_event.png)

[Fixed June trajectory examples](reports/v4_20261102/fixed_june_examples.png) · [Chronological development figure](reports/v4_20261102/development_results.png)

## Challenger experiments and replay training

The April–May paired development comparison uses 161,280 outcome points. The direct residual head reduced cumulative WAPE from **11.3724% to 11.3705%**, a **0.0019 percentage-point** gain. Its paired 95% interval of **−0.0447 to +0.0503** points spans zero. First-step error rose. Frozen v4 remains champion, and a compatible independent later holdout is still unavailable.

![Incumbent and candidate forecasts align to the same later origins, are scored as pairs, and require independent compatible data for historical release.](docs/diagrams/challenger-evaluation.svg)

[Editable challenger diagram](docs/diagrams/challenger-evaluation.mmd) · [Paired development ledger](reports/local_lifecycle/development.json) · [Evaluation and release criteria](docs/LOCAL_LIFECYCLE_RESULTS.md)

The replay fit uses 4,320 completed historical outcomes from three non-overlapping forecasts. Its manifest reports fitting-sample error and artifact hashes. The serving release demo uses separately scoped synthetic labels to exercise rejection, promotion and rollback.

![The replay ledger exports completed forecasts for offline fitting. A checksummed candidate package and independent later holdout enter the serving release gate.](docs/diagrams/replay-release.svg)

[Editable replay-training diagram](docs/diagrams/replay-release.mmd) · [Replay training manifest](reports/local_lifecycle/replay_training_manifest.json) · [Serving release decisions](https://github.com/Sohamgaonkhadkar/UrbanFlow-AI-Spatiotemporal-Demand-Forecasting-Platform/blob/main/README.md#registration-and-release-decisions)

## Mathematical formulation

The equations describe the implemented target, fitted geography, causal features and recursive v4 forecast.

### 1. Regional count target

For retained trip records indexed by $`i`$, let $`p_i`$ be the pickup coordinate,
$`t_i`$ the pickup timestamp, and $`a(p_i)`$ the fixed region assignment. With
$`\Delta=15`$ minutes and $`r\in\{0,\ldots,29\}`$:

```math
y_{r,t}=\sum_i \mathbf{1}[a(p_i)=r]\,\mathbf{1}[t\leq t_i\lt t+\Delta].
```

The count is formed after the original fare, distance and **both pickup and
dropoff** geographic filters. The target becomes observable only after completion and delivery. The 48-step forecast begins at origin $`\tau`$ and covers
the bins starting at $`\tau,\tau+\Delta,\ldots,\tau+47\Delta`$.

### 2. Standardization, clustering and geographic reconstruction

Coordinate order is explicitly longitude then latitude:

```math
p_i=\left[\mathrm{lon}_i,\mathrm{lat}_i\right]^{\mathsf{T}},
\qquad z_i=(p_i-\mu)\oslash\sigma.
```

Here $`\mu`$ and $`\sigma`$ are the frozen scaler mean and scale, and $`\oslash`$
denotes elementwise division. The K-means objective underlying the original
spatial clustering is:

```math
\min_{S_0,\ldots,S_{29}}\;\sum_{r=0}^{29}\sum_{z_i\in S_r}
\Vert z_i-c_r\Vert_2^2.
```

The fitted mapping used for regional aggregation and centroid display is:

```math
a(p_i)=\underset{r\in\{0,\ldots,29\}}{\mathrm{argmin}}
\Vert z_i-c_r\Vert_2^2,
\qquad p_r^{\mathrm{center}}=\mu+\sigma\odot c_r.
```

The centers are fixed for v4; inference does not recluster the city. Mini-batch
updates approximate this objective and do not guarantee the identical solution
of an unrelated full-batch K-means run. The centroid figure uses the inverse transform.

### 3. Causal lags, rolling statistics and EWMA

Let $`\widetilde y`$ denote the available history: observations strictly before
the origin and final model predictions at subsequent recursive steps. Then:

```math
\mathrm{lag}_{\ell}(r,t)=\widetilde y_{r,t-\ell\Delta},
\qquad
m_{r,t}^{(w)}=\frac{1}{w}\sum_{j=1}^{w}\widetilde y_{r,t-j\Delta}.
```

```math
s_{r,t}^{(w)}=
\sqrt{\frac{1}{w-1}\sum_{j=1}^{w}
\left(\widetilde y_{r,t-j\Delta}-m_{r,t}^{(w)}\right)^2}.
```

The fitted extended lag set is
$`\ell\in\{1,2,3,4,8,12,24,48,96,192,288,672,1344\}`$.
Rolling mean/sample-standard-deviation windows are $`w\in\{4,24,96,672\}`$.
At this resolution **24 steps are six hours**; 96 and 672 elapsed steps are
24 hours and seven days. Separate seasonal features use New York civil-clock
lookups so daylight-saving transitions are handled explicitly.

The v4 `ewma` feature uses a normalized, finite 32-bin history.

```math
\mathrm{ewma}_{r,t}=
\frac{\sum_{j=0}^{31}0.6^j\,\widetilde y_{r,t-(j+1)\Delta}}
{\sum_{j=0}^{31}0.6^j}.
```

The model requires a complete 1,536-bin warmup window.

### 4. Cyclic time encoding

For the New York quarter-hour slot $`q=4h+\lfloor m/15\rfloor`$ and weekday $`d`$:

```math
q_{\sin}=\sin\left(\frac{2\pi q}{96}\right),\quad
q_{\cos}=\cos\left(\frac{2\pi q}{96}\right),\qquad
d_{\sin}=\sin\left(\frac{2\pi d}{7}\right),\quad
d_{\cos}=\cos\left(\frac{2\pi d}{7}\right).
```

The ordered [feature schema](artifacts/v4_20261102/feature_schema.json) remains
authoritative. The selected configuration enables seasonal/calendar features;
optional neighbor-feature, interaction, extra-statistic and weather families are
disabled in this frozen candidate.

### 5. Calendar adaptation and final recursive feedback

Let $`P_r(t)`$ be the fixed training-only weekday/quarter-hour calendar profile.
Its origin-local gain uses only the eight bins preceding $`\tau`$:

```math
g_{r,\tau}=\mathrm{clip}\left(
\frac{\sum_{j=1}^{8}y_{r,\tau-j\Delta}+100}
{\sum_{j=1}^{8}P_r(\tau-j\Delta)+100},\;0.6,\;1.6\right).
```

For zero-based lead $`k\in\{0,\ldots,47\}`$, the adapted calendar component is:

```math
c_{r,k}=P_r(\tau+k\Delta)
\left[1+(g_{r,\tau}-1)e^{-k/12}\right].
```

Let $`b_{r,k}`$ be `base.predict` on the current causal features, expressed on the
original count scale. Let $`s_{r,k}`$ be the seasonal anchor, combining smoothed
same-clock profiles one, seven and fourteen days earlier with weights
$`0.25,0.50,0.25`$. The stored v4 coefficients give:

```math
\lambda_k=0.3\frac{k}{47},\qquad
a_{r,k}=(1-\lambda_k)b_{r,k}+\lambda_k s_{r,k},\qquad
w_k=0.6\left(1-e^{-k/12}\right).
```

```math
\widehat y_{r,k}=\max\left(0,
(1-w_k)a_{r,k}+w_k c_{r,k}\right),\qquad
\widetilde y_{r,\tau+k\Delta}\leftarrow\widehat y_{r,k}.
```

The selected base has no additional bias correction. Every **final blended
prediction** is appended before computing the next step. At $`k=0`$ the two blend
weights are zero. The next feature row uses that blended trajectory as history.

### 6. Evaluation equations

For $`N`$ evaluated origin/region/lead observations and $`e_i=\widehat y_i-y_i`$:

```math
\mathrm{MAE}=\frac{1}{N}\sum_{i=1}^{N}|e_i|,\qquad
\mathrm{RMSE}=\sqrt{\frac{1}{N}\sum_{i=1}^{N}e_i^2}.
```

```math
\mathrm{WAPE}(\%)=100\,
\frac{\sum_{i=1}^{N}|e_i|}{\sum_{i=1}^{N}|y_i|},\qquad
R^2=1-\frac{\sum_{i=1}^{N}e_i^2}
{\sum_{i=1}^{N}(y_i-\overline{y})^2}.
```

The primary June aggregate uses $`N=55\times30\times48=79{,}200`$.
Cumulative horizon-$`h`$ metrics pool leads $`0`$ through $`h-1`$; individual-lead
metrics restrict evaluation to a single lead. WAPE requires positive aggregate
actual demand; $`R^2`$ requires nonzero actual variance. A zero denominator yields an undefined score. The bootstrap interval describes measured WAPE across origins.

## Reproduce the experiments

Use Python 3.14. The tested research environment is recorded in [requirements-local-lock.txt](requirements-local-lock.txt). From the repository root on Windows, create the environment and run the tests.

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-local-lock.txt
.venv\Scripts\python.exe -m pytest -q
```

The training and validation contracts live under `urbanflow/ml/v4` and `urbanflow/ml/lifecycle`. Raw files and intermediate caches are omitted from Git. Follow the frozen acquisition and cutoff protocol before any original-v4 refit. To run the challenger experiments, place the serving checkout alongside this one and use its tested Python environment.

```sh
PYTHONPATH=urbanflow ../serving/.venv/bin/python -m ml.lifecycle.benchmark \
  --serving-bundle ../serving/backend/bundle --out lifecycle-run
PYTHONPATH=urbanflow:../serving/backend ../serving/.venv/bin/python -m ml.lifecycle.direct_experiment \
  --calibration-dir lifecycle-run
```

The [replay training runbook](https://github.com/Sohamgaonkhadkar/UrbanFlow-AI-Spatiotemporal-Demand-Forecasting-Platform/blob/main/docs/LOCAL_LIFECYCLE.md#train-a-candidate-from-real-replay-outcomes) stages the historical panel, issues forecasts, exports sealed outcomes and builds a candidate package. [Research reproduction commands](docs/LOCAL_LIFECYCLE_RESULTS.md#reproduce-the-experiments) · [Frozen acquisition and training procedure](urbanflow/ml/v4/README.md) · [License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
