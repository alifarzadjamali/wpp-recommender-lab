# Recommendation lab

[![CI](https://github.com/alifarzadjamali/wpp-recommender-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/alifarzadjamali/wpp-recommender-lab/actions/workflows/ci.yml)

A public rebuild of the engineering behind a recommendation platform I delivered to World Privilege Plus (WPP), a rewards business with more than 4 million members, in 2025–2026. The delivered system covered data preparation, model training, predictions and business reporting, used Python, FastAPI, DuckDB and Parquet, and was handed over to the business. Its code and data are private.

This repository reproduces the parts that can be shown in public, on public data:

- an offline lab that compares three recommenders on one time split, with cold-start cohorts;
- a FastAPI service that loads a trained model bundle at startup and serves recommendations and similar items, with Prometheus metrics;
- a Docker image, a compose file and CI that tests the code and queries a running container.

No WPP data, credentials or client-specific business logic are in this repository or its Git history. The service is written fresh on the public [Retailrocket](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) schema and a small invented demo dataset.

## Architecture

```mermaid
flowchart LR
    E[Event log<br/>demo or Retailrocket] --> L[data/<br/>schema checks, time split]
    L --> R[run.py<br/>V1 · V2 · V3 offline comparison]
    R --> C[artifacts/comparison.csv]
    L --> B[service/build.py<br/>fit V1 on training slice]
    B --> M[model.pkl + manifest.json<br/>SHA-256 checked]
    M --> S[FastAPI service]
    S --> H["/health"]
    S --> U["/recommend/{user_id}"]
    S --> I["/similar/{item_id}"]
    S --> P["/metrics (Prometheus)"]
```

The service serves V1, the hybrid baseline, because it ranked best for users with history in the full Retailrocket run below and needs no GPU or torch at serving time. The image installs only `requirements-service.txt`.

## Run the service

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m service.build --source demo            # writes artifacts/service/
python -m service                                 # http://127.0.0.1:8000/docs
curl "localhost:8000/recommend/u1?k=5"
```

Or with Docker, which bakes a demo bundle into the image:

```bash
docker compose up --build
```

| Endpoint | Returns |
| --- | --- |
| `GET /health` | Status and the loaded model's source, training cutoff, user and item counts |
| `GET /recommend/{user_id}?k=10` | Top-k unseen items. `known_user: false` means the popularity fallback was used |
| `GET /similar/{item_id}?k=10` | Items with similar latent factors and co-visits; items without training events fall back to their category (`strategy` says which) |
| `GET /metrics` | Request counts and latency by route template, fallback counts, model info |

Design choices:

- **Startup loading.** The bundle is loaded once in the FastAPI lifespan. A missing or tampered bundle stops the service at startup instead of failing on the first request.
- **Checksummed artifact.** `manifest.json` stores the bundle's SHA-256 and format version; loading refuses a mismatch. Pickles can run code when loaded, so the service only loads bundles built by `service/build.py`.
- **Metric labels.** Requests are labelled by route template (`/recommend/{user_id}`), not by the raw path, so user and item IDs cannot explode metric cardinality.
- **Same split as the offline lab.** The bundle is fitted on the training slice of the same 70/15/15 time split that `run.py` evaluates.

To serve Retailrocket instead, build a bundle with `python -m service.build --source retailrocket --path data/retailrocket --output artifacts/bundles/retailrocket` and start compose with `RECSYS_BUNDLE_DIR=/bundles/retailrocket`.

## Offline results on Retailrocket

From the full-event-log run documented in [docs/retailrocket-results.md](docs/retailrocket-results.md) (held-out test, cutoff 10):

| Group | Model | Users | Recall | NDCG |
| --- | --- | ---: | ---: | ---: |
| Warm users | V1 baseline | 264 | 0.02155 | 0.01355 |
| Warm users | V2 neural | 264 | 0.00343 | 0.00320 |
| Warm users | V3 HSTU-style | 264 | 0.00126 | 0.00051 |
| New users after one event | V1 baseline | 191 | 0.26091 | 0.15766 |
| New users after one event | V2 neural | 191 | 0.03578 | 0.01878 |
| New users after one event | V3 HSTU-style | 191 | 0.03334 | 0.01666 |

V1 wins under that run's training budget and split. These are offline ranking scores on sparse data; they do not measure clicks caused by recommendations. The linked report has the full table and its limits.

## Limitations

- Retailrocket is a shop event log, not a rewards programme, so these scores say nothing about the delivered WPP system.
- Recall and NDCG are low in absolute terms because the data is sparse and only 264 warm users were sampled.
- The neural models had a small training budget; V1 winning here does not show that it would win with full training.
- The service loads one fixed bundle. There is no online retraining, authentication or A/B testing.

## Layout

| Folder | What lives there |
| --- | --- |
| `data/` | Readers, schema checks, time split, and a tiny demo dataset |
| `analytics/` | EDA tables and ranking metrics |
| `dashboard/` | Streamlit app |
| `models/` | V1 hybrid baseline, V2 neural two-tower, V3 HSTU-style sequence model |
| `service/` | Model bundle build and load, FastAPI app, Prometheus metrics |
| `tests/` | Tests for splits, ranking, model output, the bundle, the API and an end-to-end smoke run |

The models all score the same catalog at the same cutoff. The dashboard reads saved comparison results, so opening a page does not train three models.

## Try the offline lab

Use Python 3.11 or 3.12. From the repo root:

```bash
python -m venv .venv
# On Windows: .venv\Scripts\activate
# On macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
python run.py --source demo --epochs 3
streamlit run dashboard/app.py
```

The comparison lands in `artifacts/comparison.csv`. The demo data is invented, so its scores say nothing about real users.

We also ran the full Retailrocket event log locally. The [results and limits](docs/retailrocket-results.md) explain what won under that run's training budget.

On larger data, the neural models use a fixed random sample of up to 300,000 training pairs by default. The evaluator samples up to 300 users **per cohort** so warm users and cold items remain visible even when most visitors have no history. These limits and the training device are recorded in `artifacts/run.json`. Change them with `--max-train-pairs` and `--max-users` if you have more time and memory.

## Use public data

[Retailrocket](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) is the closest public match we found. It has visitor views, add-to-cart events, transactions, item properties, and a category tree. Download its original files from Kaggle and put `events.csv`, `item_properties_part1.csv`, and `item_properties_part2.csv` in `data/retailrocket/`. Then run:

```bash
python run.py --source retailrocket --path data/retailrocket --max-events 100000 --epochs 3
```

Remove `--max-events` for the full event log if your machine has enough memory and time. The evaluator scores the full catalog for each sampled user, so the full data can be slow. A small head sample is useful for checking the pipeline, but it is not a benchmark. Retailrocket is published under [CC BY-NC-SA 4.0](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset); check the license before commercial use. We do not ship a copy of it.

The WPP reader still works with a local parquet file:

```bash
python run.py --source wpp --path data/wpp.parquet --epochs 3
```

WPP needs `member_id_str`, `merchant`, and `createdAt`. Its optional `name`, `categories`, `is_anonymous`, and `session_id` columns are used when present. The WPP catalog is built only from events before the training cutoff. There is no public WPP data or WPP category map in this repo.

## What the three versions do

V1 is the baseline hybrid: latent factors from a sparse user-item matrix, co-visits, optional sessions, categories, popularity, and recency. V2 learns user and item towers from interaction histories and category features. V3 uses pointwise causal attention, relative position bias, and gated pooling from Meta's [HSTU research](https://arxiv.org/abs/2402.17152). It is a small HSTU-style model, not Meta's production implementation. It omits temporal bias, fused GPU kernels, and their large-scale training setup; see [Meta's code](https://github.com/meta-recsys/generative-recommenders) for those pieces. Its performance here has to be measured, not assumed from the paper.

The report includes precision, recall, MAP, NDCG, and catalog coverage at 10. It also has rows for new users, users with short histories, and items with no training events. The `new_user` row has zero history, so all three models fall back to popularity. `new_user_after_one` gives the model that user's first held-out event and tests it on later events. Cold items can use category metadata if that metadata existed before the cutoff. Items absent from the frozen catalog cannot be ranked; their held-out event count appears as `unavailable_events`.

We use a global time split: 70% train, 15% validation, 15% test. Training uses only the first slice. The dashboard's weight sliders evaluate V1 on validation and do not alter the saved comparison. Full-catalog ranking excludes items already seen in training. Results depend on the dataset, cutoff, and training budget; the newer model is not guaranteed to win.

## Data and license notes

This code is MIT licensed. That license does not cover WPP data or external datasets. See [the data notes](docs/data.md) for the schema mapping and limits of the public replacement.
