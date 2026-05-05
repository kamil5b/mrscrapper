# E-Commerce Price Prediction — Outage Day Recovery

## Problem Statement

A scraping outage caused all product prices to go missing for a period of time. The goal is to reconstruct those missing prices using historical pricing data captured before the outage. The test file contains only `capturedAt`, `shopId`, `itemId`, and `modelId` — every other field is `NaN`. All features used for prediction must be derived entirely from training history.

---

## Repository Structure

```
├── src/
│   ├── preprocessing.py     # Cleaning, splitting, feature aggregation, temporal & derived features
│   ├── features.py          # Feature set definitions (GLOBAL_FEATURES, SHOP_PRODUCT_FEATURES, etc.)
│   ├── training.py          # LightGBM, XGBoost, CatBoost trainers + ID encoders
│   ├── evaluation.py        # Metrics (RMSLE, MAPE, sMAPE, MdAPE, MAE, RMSE), spike analysis
│   ├── persistence.py       # Save/load models and agg_store
│   ├── pipeline.py          # run_pipeline(), build_experiment(), infer(), MODEL_REGISTRY
│   └── visualization.py     # Feature importance, delta plots, error line plots
├── api/
│   ├── app.py               # FastAPI application, router registration
│   ├── db.py                # SQLite store for CSVs, datasets, and model run paths
│   ├── storage.py           # In-memory model registry cache (warm session only)
│   ├── schemas.py           # Pydantic request/response models
│   └── routes/
│       ├── upload.py        # POST /upload
│       ├── data_processing.py # POST /data-processing
│       ├── train.py         # POST /train
│       └── test_csv.py      # POST /test-csv
├── main.py                  # CLI entry point: `train` and `predict` modes
├── main_api.py              # API entry point: starts uvicorn server
├── Data_Exploration.ipynb   # EDA: distributions, drift, volatility, category analysis
├── MrScrapper_Test.ipynb    # Full experiment: all model training runs and result outputs
├── requirements.txt
└── README.md
```

---

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Place data files

```
data/
├── ecommerce_price_prediction-train.csv
└── ecommerce_price_prediction-test-3-days.csv   # or the full 16-day test file
```

### 3. Train all models

```bash
python main.py train
```

This runs the full pipeline: clean → split (7-day val) → aggregate features → train all models → evaluate → save artifacts to `artefacts/run_01/`.

### 4. Run inference on test file

```bash
python main.py predict lgbm_sp_v2
```

Available model keys: `naive`, `lgbm_global`, `lgbm_sp`, `lgbm_sp_v2`, `xgb_global`, `xgb_sp`, `xgb_sp_v2`, `catboost_global`, `catboost_sp`, `catboost_sp_v2`, `catboost_sp_v3`, `ensemble`.

### 5. Reproduce model artifacts

Since model files are not committed (large binaries), re-run `python main.py train`. Training is deterministic with `seed=422`. Expected runtime on CPU: ~10–20 minutes for all models.

### 6. Run the REST API

```bash
python main_api.py
```

Or with Docker:

```bash
docker build -t price-anomaly .
docker run -p 8000:8000 price-anomaly
```

API docs available at `http://localhost:8000/docs` (Swagger UI).

---

## REST API

The service exposes a full pipeline over HTTP — upload a CSV, process it, train models, and run inference without touching the CLI.

### Endpoints

#### `POST /upload`
Upload a raw CSV file. Returns a `csvId` used in subsequent calls.

```
Content-Type: multipart/form-data
Body: file=<csv file>

Response: { "id": "<csvId>" }
```

#### `POST /data-processing`
Clean, split, and build aggregation features from an uploaded CSV.

```json
{
  "csvId": "<csvId from /upload>",
  "dataType": "train" | "test",
  "valOptions": {
    "valDays": 7,
    "preventColdStart": false
  }
}
```

- For `dataType: "train"`: cleans, clips outliers, optionally splits into train/val, builds `agg_store`, runs full feature engineering. Returns `train` and (optionally) `validation` dataset IDs.
- For `dataType: "test"`: cleans, then loads the latest `agg_store` from the DB and runs full feature engineering (merge historical features, temporal, derived). The result is a fully-featured dataset ready for inference — no feature work happens at `/test-csv` time. **Must be called after the train `/data-processing` so the `agg_store` exists.**

#### `POST /train`
Train one or more models on a processed train dataset.

```json
{
  "csvId": "<train dataset id from /data-processing>",
  "models": ["lgbm_global", "lgbm_sp_v2", "catboost_global"],
  "seed": 422,
  "parallelTraining": false
}
```

- `models`: any combination of `naive`, `lgbm_global`, `lgbm_sp`, `lgbm_sp_v2`, `xgb_global`, `xgb_sp`, `xgb_sp_v2`, `catboost_global`, `catboost_sp`, `catboost_sp_v2`, `catboost_sp_v3`, `ensemble`.
- `parallelTraining`: when `true`, all standard models are submitted to a `ThreadPoolExecutor` and trained concurrently. `naive` and `ensemble` always run sequentially (`ensemble` depends on `lgbm_global` + `lgbm_sp` finishing first).
- Returns evaluation metrics per model if a validation split was created during `/data-processing`.
- Models are saved to disk under `artefacts/<run_id>/` and the path is recorded in the DB — surviving server restarts.

#### `POST /test-csv`
Run inference on a processed test dataset. Supports multiple models in a single request.

```json
{
  "csvId": "<test dataset id from /data-processing>",
  "models": ["naive", "lgbm_global", "lgbm_sp_v2"],
  "withEvaluation": false
}
```

- `models`: one or more model keys. All are run and returned together.
- `withEvaluation`: set to `true` only if the test CSV has a non-null `price` column (e.g. a labelled validation set).
- If a model key is not found or fails, it is **skipped** (not an error) — other models still complete. The `skipped` field in the response lists any skipped keys and reasons.
- If `model_registry_store` is empty (server restart), the latest run is **automatically reloaded from disk** via the path recorded in the DB.

```json
{
  "y_preds": [
    { "modelName": "naive",       "result": [19900000, 25500000, ...] },
    { "modelName": "lgbm_global", "result": [20100000, 24800000, ...] },
    { "modelName": "lgbm_sp_v2",  "result": [19950000, 25100000, ...] }
  ],
  "evaluations": null,
  "skipped": null
}
```

#### `GET /health`
Liveness check. Returns `{ "status": "ok" }`.

### Full curl Flow

**Step 1 — Upload train CSV**
```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@data/ecommerce_price_prediction-train.csv"
# { "id": "csv-train-id" }
```

**Step 2 — Upload test CSV**
```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@data/ecommerce_price_prediction-test-3-days.csv"
# { "id": "csv-test-id" }
```

**Step 3 — Process train CSV** (clean + split + agg_store + full feature engineering)
```bash
curl -X POST http://localhost:8000/data-processing \
  -H "Content-Type: application/json" \
  -d '{
    "csvId": "csv-train-id",
    "dataType": "train",
    "valOptions": { "valDays": 7, "preventColdStart": false }
  }'
# { "data": [ { "dataType": "train", "id": "train-id" },
#             { "dataType": "validation", "id": "val-id" } ] }
```

**Step 4 — Process test CSV** (clean + load agg_store + full feature engineering)
```bash
curl -X POST http://localhost:8000/data-processing \
  -H "Content-Type: application/json" \
  -d '{
    "csvId": "csv-test-id",
    "dataType": "test"
  }'
# { "data": [ { "dataType": "test", "id": "test-id" } ] }
```

**Step 5 — Train models**
```bash
curl -X POST http://localhost:8000/train \
  -H "Content-Type: application/json" \
  -d '{
    "csvId": "train-id",
    "models": ["lgbm_global", "lgbm_sp_v2", "catboost_global"],
    "seed": 422,
    "parallelTraining": true
  }'
# { "message": "Training complete.", "evaluations": [...] }
```

**Step 6 — Run inference (multi-model)**
```bash
curl -X POST http://localhost:8000/test-csv \
  -H "Content-Type: application/json" \
  -d '{
    "csvId": "test-id",
    "models": ["naive", "lgbm_global", "lgbm_sp_v2"],
    "withEvaluation": false
  }'
# {
#   "y_preds": [
#     { "modelName": "naive",       "result": [...] },
#     { "modelName": "lgbm_global", "result": [...] },
#     { "modelName": "lgbm_sp_v2",  "result": [...] }
#   ],
#   "evaluations": null,
#   "skipped": null
# }
```

**Step ordering note:** Step 4 (test processing) must come after step 3 (train processing) because it reads the `agg_store` built in step 3. Steps 4 and 5 are independent of each other and can run in either order.

> **Persistence:** Models are saved to disk under `artefacts/<run_id>/` after every `/train` call, and the run path is recorded in the DB. On server restart, the first `/test-csv` call automatically reloads the latest run from disk — no retraining needed.

---

## Approach

### The Core Challenge

The test file arrives with **only four columns populated**: `capturedAt`, `shopId`, `itemId`, `modelId`. Every feature used for prediction — price ranges, rolling averages, shop ratings, category tiers — must be computed from training history alone and joined via these keys. This makes the `agg_store` (the dictionary of historical aggregation tables) the single most critical artifact: it is built once on training data and serialized to disk, then loaded at inference time.

### Feature Engineering

All features fall into one of five groups:

| Group | Examples |
|---|---|
| **Temporal** | `hour`, `day_of_week`, `is_weekend`, `is_harbolnas`, `days_since_epoch` |
| **Model-level** | `model_price_mean/std/median`, `model_roll_mean_7/14`, `last_known_price`, `days_since_last_seen` |
| **Item-level** | `item_price_min/max_ever`, `price_range_ever`, `last_price_position`, review/rating counts |
| **Shop-level** | `shop_price_mean`, `shop_cv`, `shop_rating_mean`, `shop_is_official`, follower count |
| **Category-level** | `cat_price_tier`, `cat_price_rank`, `cat_discount_rate`, `cat_recent_promo_rate`, `is_always_promo` |

The target is `log1p(price)` to handle the wide price range (IDR 1.2M–390M after clipping). Predictions are back-transformed with `expm1`.

Cold-start fallback is applied in two passes: before derived features (price means fall back item → shop → global) and after (CV and `days_since_last_seen` are filled).

### Tier 1 — Global Marketplace Model

Uses `GLOBAL_FEATURES` (66 features). The model sees **no raw entity IDs**. All entity-level information is carried through aggregation statistics. This generalises well to new or sparse entities and produces stable predictions across the full price range.

### Tier 2 — Shop / Product Level Model

Two variants were tested:

- **SP v1** (`SHOP_PRODUCT_FEATURES`): includes raw `modelId`, `itemId`, `shopId` as integer-encoded categorical features. LightGBM and XGBoost can use these directly as split candidates. In theory this captures entity-specific patterns — in practice it degraded performance versus global models because the raw IDs add noise without enough repeated observations to learn reliable embeddings.

- **SP v2** (`SHOP_PRODUCT_FEATURES_V2`): drops raw IDs entirely. Instead uses a richer set of aggregation features (model median, item price range, shop CV, all rolling stats). This is the **recommended Tier 2 approach** — the entity information is already fully encoded in the agg features, and removing the noisy raw IDs gives the model a cleaner signal.

### Ensemble

An adaptive blending of `lgbm_global` and `lgbm_sp` weighted by `model_obs_count`:

```
w_sp = clip(obs_count / (obs_count + 50), 0, 1)
pred = expm1((1 - w_sp) * log_global + w_sp * log_sp)
```

Products with sparse history lean global; well-observed products lean SP. In practice, the ensemble matched global performance rather than improving on it, indicating the SP model with raw IDs was not adding useful signal.

---

## Key Data Findings

### Dataset Overview

| | |
|---|---|
| Training rows | 303,982 (after dedup: ~250,000 clean) |
| Training date range | 2025-01-01 → 2025-03-22 (79 days) |
| Test date range | 2025-03-22 → 2025-03-24 (3 days provided) |
| Unique modelIds in train | 6,286 |
| Unique itemIds in train | 1,594 |
| Unique shopIds in train | 219 |
| Price range (post-clip) | IDR 1.2M – 390M |

### Price Distribution

- Prices follow a heavy right-skewed distribution — log-transform of the target is essential.
- Clipping at 1st/99th percentile (IDR 1.2M – 390M) removes ~1.8% of rows but substantially improves model stability. Extreme prices up to IDR 1.66B exist in the raw data.

### Temporal Price Drift (Critical Finding)

The most significant finding from EDA. The **most recent 3–7 days show a sharp mean price drop of ~19%** compared to the earlier training period:

| Val Window | Train Mean | Val Mean | Mean Drift |
|---|---|---|---|
| 3 days | IDR 53.4M | IDR 42.8M | **−19.9%** |
| 7 days | IDR 54.4M | IDR 44.2M | **−18.8%** |
| 14 days | IDR 54.5M | IDR 49.1M | −9.9% |
| 30 days | IDR 51.8M | IDR 52.8M | +1.8% |

This drift is **not random noise** — it is explained by a rising discount rate in the final weeks (30.9% → 43.8% promo rate) and a shift in category composition toward lower-priced segments. This is why models trained on the full history exhibit a consistent upward bias on recent data, and the naive baseline (`last_known_price`) outperforms trained models on the 7-day validation window.

### Category Structure

26 categories across 4 price tiers:

| Tier | Label | Median Price Range | Always-Promo |
|---|---|---|---|
| 4 | ULTRA-PREMIUM | IDR 80M–420M | 0 / 5 |
| 3–4 | PREMIUM | IDR 30M–70M | 2 / 6 |
| 1–3 | MID | IDR 7M–30M | 6 / 11 |
| 1 | BUDGET | IDR 3.5M–10M | 2 / 4 |

8 of 26 categories have ≥80% promotion rate — treated as `is_always_promo = 1`. Category `100535` (PREMIUM tier) has 100% promo rate across all observations.

### Price Volatility by Entity Level

| Level | Median CV | Extreme Volatility (CV > 1) |
|---|---|---|
| modelId | 0.00 (most models never change price) | 0.03% |
| itemId | 0.00 | 0.06% |
| shopId | 0.32 | 6.39% |

The overwhelming majority of models have **zero price volatility** — they hold a single price for their entire observation history. This explains why `last_known_price` is the single most predictive feature and why the naive baseline is so competitive. Price changes, when they do occur, happen at the shop level and are typically driven by promotions.

### ID Overlap: Train vs Test

| Entity | Train Unique | Test Unique | Cold Start |
|---|---|---|---|
| modelId | 6,286 | 3,871 | 2 (0.05%) |
| itemId | 1,594 | 953 | 0 |
| shopId | 219 | 150 | 0 |

Nearly all test entities have training history. Cold-start is not a material concern for the 3-day test file. The full 16-day test may surface more cold-start cases.

### Spike Analysis (Val Set: 56,788 rows)

All models produce spikes (>50% prediction error) at roughly the same rate (~2%), suggesting spikes are driven by **data characteristics** (items undergoing genuine price changes) rather than model failure. The naive baseline actually has the lowest spike rate (1.95%), confirming that price-stable products dominate the dataset.

---

## Validation Results

All models evaluated on a 7-day hold-out (2025-03-15 → 2025-03-22, 56,788 rows). Primary metric: RMSLE.

| Model | RMSLE | MAPE | sMAPE | MAE (IDR) | RMSE (IDR) |
|---|---|---|---|---|---|
| **Naive Baseline** | **0.1764** | 5.00% | 2.45% | 714,225 | 6,141,532 |
| LightGBM \| SP \| v2 | 0.1870 | 6.06% | 3.76% | 1,513,750 | 9,922,932 |
| CatBoost \| SP \| v2 | 0.1964 | 5.29% | 3.93% | 1,616,166 | 11,786,701 |
| CatBoost \| SP \| v3 | 0.1968 | 6.34% | 4.83% | 2,082,870 | 12,064,259 |
| LightGBM \| Global | 0.1973 | 6.29% | 3.75% | 1,477,117 | 10,226,574 |
| CatBoost \| Global | 0.1974 | 5.57% | 4.01% | 1,619,957 | 11,693,308 |
| Adaptive Ensemble | 0.1977 | 6.37% | 3.83% | 1,483,649 | 10,226,520 |
| XGBoost \| SP \| v2 | 0.2273 | 8.81% | 3.53% | 1,230,226 | 6,724,015 |
| XGBoost \| SP | 0.2310 | 9.17% | 3.74% | 1,397,361 | 6,852,501 |
| LightGBM \| SP | 0.2326 | 9.21% | 3.69% | 1,392,492 | 7,118,536 |
| CatBoost \| SP | 0.2422 | 10.70% | 4.73% | 2,014,389 | 9,441,260 |
| XGBoost \| Global | 0.2901 | 14.93% | 4.27% | 1,827,606 | 8,855,627 |

**Best trained model: LightGBM | SP | v2 (RMSLE 0.1870)** — used for final test submission.

---

## Discussion: When to Use Each Tier

### Tier 1 (Global) is better when:
- Entity history is sparse (new products, new shops)
- The prediction task requires coverage guarantees across the full catalogue
- Generalisation to unseen combinations matters more than per-entity precision
- The dataset has strong global signals (category, temporal patterns) that dominate entity-level effects

### Tier 2 (SP / Product-Level) is better when:
- Entities have rich, stable history (most modelIds in this dataset qualify)
- The goal is to recover exact prices for specific known products
- Entity-level aggregation features can be recomputed without leakage
- The prediction horizon is short enough that historical stats remain relevant

### Why Naive Wins on the Val Split

The naive baseline (`last_known_price`) scores best on RMSLE because:
1. Most models hold a single stable price — `last_known_price` is simply correct.
2. The 7-day val window sits inside a high-discount promotional period, which shifts the distribution downward in a way trained models did not fully anticipate.
3. RMSLE rewards near-zero errors on stable items, and the naive baseline achieves exactly zero error on them by definition.

This does **not** mean the naive baseline is preferable for production use. On products that do change price, or on the full 16-day test window, trained models will significantly outperform a stale last-price approach.

### Proposed Tier 3: Hybrid Anchor-Conditioned Model

For the interview session, when the 100 anchor samples become available alongside the full test file, the recommended approach is:

1. Run `lgbm_sp_v2` (best trained model) on all test rows to get raw predictions.
2. For anchor rows, compute per-`shopId` or per-`cat_id` bias ratios: `ratio = last_known_price / predicted`.
3. Apply a shrinkage-weighted correction: `scale = w * entity_ratio + (1 - w) * 1.0`, where `w = n_anchors / (n_anchors + 5)`.
4. Multiply test predictions by their corresponding entity scale factor.

This requires no retraining and takes seconds to compute — it simply adjusts for any systematic day-level or shop-level bias the model carries.
