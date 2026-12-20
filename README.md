# Local LLM Studio

A local-first ecommerce support workbench built around a 4-bit **Gemma 4 E4B**
model, a fine-tuned tool-calling adapter, and a 594-product store database.
Both inference and retrieval run on the machine.

Two modes share one interface:

- **Base · general** — ordinary general-purpose chat, with no store tools.
- **Finetuned · store** — a native tool-calling agent grounded in the local
  product, customer, order, and refund records.

## Demo

**YouTube walkthrough:** [Watch here](https://youtu.be/tyoU6eLFwsM)

<!--
After recording, replace the line above with something like:
[![Watch the Local LLM Studio demo](docs/screenshots/demo-thumbnail.png)](https://youtu.be/YOUR_VIDEO_ID)
-->

## Screenshots

Add images to [`docs/screenshots/`](docs/screenshots/README.md), then replace
these placeholders.

| Chat with product cards | Product detail |
|:---:|:---:|
| _Add `docs/screenshots/chat.png`_ | _Add `docs/screenshots/product-detail.png`_ |

| Benchmarks | System |
|:---:|:---:|
| _Add `docs/screenshots/benchmarks.png`_ | _Add `docs/screenshots/system.png`_ |

## Highlights

- **Two distinct chat modes** in one shell: general chat and grounded store chat.
- **Store tools:** `search_products`, `get_product`, `get_order`, `list_orders`,
  `get_customer`, and `list_refunds`.
- **Rich product cards:** image carousel, struck-through original price derived
  from `discountPercentage`, current price, rating, stock, category, and SKU.
- **Full product detail sheet:** gallery, description, facts, all reviews,
  metadata, and an **All API fields** JSON view.
- **Natural-language catalogue search:** plural, punctuation, apostrophe and
  category aliases are normalized. For example, `men's tshirts`,
  `mens shirts`, `clothing for men`, and `electronics` all work.
- **Streaming interface:** incremental Markdown, tool-call trace, stop control,
  copy feedback, jump-to-latest, and a response-throughput sparkline.
- **Charts:** benchmark trend, benchmark latency, capacity, and live response
  throughput.
- **Inspector telemetry:** TTFT, tokens, tok/s, memory, peak memory, KV prefix
  reuse, and hits/misses.
- **Logs view** for UI and server events.
- **Local assets:** self-hosted fonts, ECharts, and Anime.js; no external CDN is
  required for the interface itself.

Product images use the DummyJSON CDN URLs stored in the database. Everything
else, including inference and search, runs locally.

## Requirements

- macOS on Apple Silicon (MLX).
- Python 3.11 or newer.
- The Gemma 4 E4B MLX model. Model weights and adapters are intentionally not
  committed to this repository.

## Quick start

```bash
git clone <your-repo-url> local_llm_studio
cd local_llm_studio

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the model from
[`mlx-community/gemma-4-e4b-it-4bit`](https://huggingface.co/mlx-community/gemma-4-e4b-it-4bit)
and place it at:

```text
models/pretrained/gemma-4-e4b-it-4bit/
```

The fine-tuned adapter is read from the name in
`models/finetuned/ACTIVE_ADAPTER` (`ecom-lora-v2.1-colab-full`). If you do not
have the adapter, start the Base-only general-chat mode:

```bash
python -m studio serve --no-adapter
```

With the adapter installed:

```bash
python -m studio serve
```

Open **http://127.0.0.1:8000**.

Useful flags:

```bash
python -m studio serve --port 8001
python -m studio serve --lazy        # load the finetuned model on first use
python -m studio serve --no-adapter  # Base general chat only
```

`--lazy` defers the second model until it is first needed, saving roughly
4.2 GB at startup.

## What is in the store database?

`data/store.db` is generated from the snapshots in `data/sources/`.

| Table | Rows |
|---|---:|
| `products` | 594 |
| `categories` | 238 |
| `reviews` | 1,182 |
| `customers` | 300 |
| `orders` | 800 |
| `order_items` | 1,925 |
| `payments` | 800 |
| `shipments` | 640 |
| `refunds` | 250 |

The catalogue contains:

- **194 DummyJSON products** with the complete source API record, images, and
  DummyJSON reviews.
- **400 products imported from the archived pre-DummyJSON catalogue**, with
  representative images reused from current products in the closest category.
  Fields the archived catalogue never recorded, such as dimensions or return
  policy, remain null.
- **238 categories** after merging the two taxonomies by name: 24 top-level
  categories and 214 subcategories.

Customer, order, payment, shipment and refund rows are synthetic demo data
attached to the current catalogue. They contain no real customer information.

To rebuild the database deterministically:

```bash
python -m studio store-rebuild
```

Source snapshots:

- `data/sources/dummyjson-products.json`
- `data/sources/dummyjson-categories.json`
- `data/sources/dummyjson-source.json`
- `data/sources/legacy-catalog.json`

## Architecture

```text
Browser UI (vanilla HTML/CSS/JS)
        │
        ▼
FastAPI server ── Base mode ──► general chat
        │
        └─ Store mode ──► agent loop ──► six store tools ──► data/store.db
                              │
                              └── streamed Markdown, tool trace, metrics
```

Both models are MLX engines. The fine-tuned engine adds a LoRA adapter and
runs a native tool-call loop with a deterministic router fallback for explicit
lookups. Store tools are read-only SQLite queries.

The frontend lives in `studio/web/` and has no build step. It includes local
vendor copies of ECharts and Anime.js and self-hosted Fontshare fonts.

## Checks

```bash
python -m studio check       # integration checks
python -m studio store-eval  # routing/search evaluation
```

Local verification at the time of writing: `studio check` 10/10 and
`store-eval` 18/18.

## Project layout

```text
studio/
  serving/     FastAPI endpoints, SSE streaming, request models
  inference/   MLX engines, tool-calling agent, prefix cache
  store/       SQLite build, search, routing, tools, evaluations
  web/         Chat and dashboard interface, local vendor assets and fonts
data/          store DB + source snapshots
docs/          screenshot placeholders
models/        local model weights and adapters (gitignored)
reports/       generated benchmark/evaluation reports (gitignored)
colab/         fine-tuning and adapter conversion notebooks
```

Model weights, adapters, large training datasets, backups, logs and generated
reports stay local and are gitignored. The serving database and its source
snapshots are included so the store UI works immediately after the model is
installed.

## Known limits

- MLX requires Apple Silicon.
- The fine-tuned adapter predates the latest catalogue merge and full
  evaluation rerun. Its native tool-calling schema still works, but accuracy on
  the merged catalogue has not been exhaustively benchmarked.
- Product images load from the DummyJSON CDN.
- Customer, order, payment and refund records are synthetic demo data.
