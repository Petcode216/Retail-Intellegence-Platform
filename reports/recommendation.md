# Product recommendations (M7)

> Code: `ml/recommendation/train.py` · Run: `uv run python -m ml.recommendation.train` · Numbers: `reports/recommendation_metrics.json` · MLflow experiment `recommendation`
> History: purchases before the val cutoff 2011-06-13 (catalog 3,174 products). Truth: products each known customer bought in the next 90 days (1,341 customers; 1,282 bought something new to them). Top-10 lists. Decisions: D8, D25.

## Result
Two jobs, two winners:

| Track | Model | Precision@10 | Recall@10 | NDCG@10 | Hit rate@10 | Catalog coverage |
|---|---|---|---|---|---|---|
| All purchases (incl. repeats) | Popularity (last 90 days) | 0.146 | 0.051 | 0.158 | 64% | 0.3% |
| | Item-item CF (binary, 20 neighbors) | 0.259 | 0.108 | 0.278 | 73% | 41% |
| | Hybrid (5 own + CF) | 0.297 | 0.144 | 0.348 | 83% | 51% |
| | **Buy again (selected)** | **0.357** | **0.174** | **0.411** | **88%** | 41% |
| New-to-customer (discovery) | Popularity (unseen only) | 0.067 | 0.032 | 0.072 | 42% | 1.5% |
| | **Item-item CF, binary, 20 neighbors (selected)** | **0.118** | **0.076** | **0.139** | **55%** | 32% |

- **Repeat demand dominates:** for wholesale buyers, a list of what they already buy (ranked by how often) puts at least one next-quarter purchase in the top 10 for **88%** of customers. That's the "reorder" widget.
- **Discovery is harder but CF clearly helps:** item-item collaborative filtering roughly **doubles** popularity on new-to-customer products (NDCG 0.139 vs 0.072, hit rate 55% vs 42%) and spreads recommendations over a third of the catalog instead of the same ten best-sellers.
- Fewer neighbors worked better (20 > 50 > 200; 10 slightly below 20, so 20 is a real optimum, not a grid edge): weak similarities add noise.
- The UI's per-customer `recommendations` use the **discovery** model (excludes owned products); new products with no history (~7% of next-quarter lines, EDA F) can only appear through popularity.

## Bought together (product pages)
Pairs from invoices before the cutoff: 6,420 product pairs seen together in ≥ 20 invoices; per product, the top 5 by **lift** (how much more often than chance) feed `ProductDetail.boughtTogether`. Production rebuilds them on all data (M9).

## Figure
![NDCG by track](figures/rec_tracks.png)
