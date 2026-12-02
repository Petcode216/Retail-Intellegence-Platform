"""
recommendation.train: top-10 product recommendations per customer from purchase history
(implicit feedback), evaluated on what customers actually bought in the next 90 days.

Where it sits:  `python -m ml.recommendation.train` -> run()
                    -> data/processed/{customer_transactions, reversed_purchases, products}.parquet
                    -> history_at(T) -> fit_recommender -> recommend -> evaluate (truth = [T, T+90d))
                    -> reports/recommendation_metrics.json + figures + MLflow "recommendation"
                bought_together() builds product-page pairs; M9 reuses fit/recommend at the score cutoff.
Inputs:         purchase lines (customer, product, date)
Outputs:        per customer: ranked StockCodes; per product: co-purchased products with lift
Concepts:       implicit feedback, user-item matrix (scipy.sparse), item-item cosine similarity,
                top-k neighbor pruning, popularity baseline and cold start, buy-again,
                precision/recall/NDCG/hit-rate@k, catalog coverage, association-rule lift
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import scipy.sparse as sp

from ml import config, viz
from ml.features.snapshot import history_at
from ml.tracking import start_run

log = logging.getLogger(__name__)
K = 10
REPORT_PATH = Path(__file__).resolve().parents[2] / "reports" / "recommendation_metrics.json"
EPS = 1e-6  # tiny popularity bonus: breaks score ties deterministically toward popular items


# ------------------------------------------------------------------------------------------
# Model
# ------------------------------------------------------------------------------------------


@dataclass
class RecModel:
    cfg: dict
    items: np.ndarray  # StockCode per column
    users: pd.Index  # CustomerID per row
    X: sp.csr_matrix  # users x items interaction weights
    pop: np.ndarray  # recent popularity per item (distinct buyers in the last 90 days, scaled 0..1)
    S: sp.csr_matrix | None  # items x items similarity (item CF only)


def interaction_matrix(hist: pd.DataFrame, weighting: str = "log1p") -> tuple[sp.csr_matrix, pd.Index, np.ndarray]:
    """Customer x product matrix. Value = how strongly a customer 'likes' a product, from
    behavior only (implicit feedback): log1p(#distinct days bought) or 1 (binary)."""
    pairs = hist.groupby(["CustomerID", "StockCode"])["Date"].nunique().rename("days").reset_index()
    users = pd.Index(sorted(pairs["CustomerID"].unique()))
    items = np.array(sorted(pairs["StockCode"].unique()))
    rows = users.get_indexer(pairs["CustomerID"])
    cols = np.searchsorted(items, pairs["StockCode"])
    vals = np.log1p(pairs["days"].to_numpy(float)) if weighting == "log1p" else np.ones(len(pairs))
    X = sp.csr_matrix((vals, (rows, cols)), shape=(len(users), len(items)))
    return X, users, items


def item_similarity(X: sp.csr_matrix, n_neighbors: int) -> sp.csr_matrix:
    """Cosine similarity between product columns, keeping each product's top-n neighbors.

    cos(i, j) = (x_i . x_j) / (|x_i| |x_j|): 'customers who bought i also bought j', normalized
    so best-sellers don't look similar to everything. Pruning to n neighbors removes noisy weak
    links and keeps the matrix sparse."""
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=0))).ravel()
    norms[norms == 0] = 1.0
    Xn = X @ sp.diags(1.0 / norms)
    S = (Xn.T @ Xn).tocsr().astype(np.float32)
    S.setdiag(0)  # a product is not its own recommendation
    S.eliminate_zeros()
    # Keep top-n per row.
    rows, cols, vals = [], [], []
    for i in range(S.shape[0]):
        start, end = S.indptr[i], S.indptr[i + 1]
        if end == start:
            continue
        r_cols, r_vals = S.indices[start:end], S.data[start:end]
        top = np.argsort(-r_vals, kind="stable")[:n_neighbors]
        rows.extend([i] * len(top)); cols.extend(r_cols[top]); vals.extend(r_vals[top])
    return sp.csr_matrix((vals, (rows, cols)), shape=S.shape)


def fit_recommender(cfg: dict, hist: pd.DataFrame, cutoff: pd.Timestamp) -> RecModel:
    X, users, items = interaction_matrix(hist, cfg.get("weighting", "log1p"))
    recent = hist[hist["InvoiceDate"] >= cutoff - config.HORIZON]
    pop_counts = recent.groupby("StockCode")["CustomerID"].nunique()
    pop = pd.Series(items).map(pop_counts).fillna(0).to_numpy(float)
    pop = pop / pop.max() if pop.max() > 0 else pop
    S = item_similarity(X, cfg["n_neighbors"]) if cfg["family"] in ("item_cf", "hybrid") else None
    return RecModel(cfg, items, users, X, pop, S)


def _scores(model: RecModel, rows: np.ndarray) -> np.ndarray:
    fam = model.cfg["family"]
    base = np.tile(model.pop * EPS, (len(rows), 1))
    if fam == "popularity":
        return base + model.pop  # same list for everyone
    if fam == "buy_again":
        return base + model.X[rows].toarray()  # the customer's own strongest products
    if fam in ("item_cf", "hybrid"):
        cf = (model.X[rows] @ model.S).toarray()
        if fam == "item_cf":
            return base + cf
        # hybrid: the customer's own top products first (a large offset puts them on top),
        # then CF suggestions. `n_repeat` caps how many own products enter the top-k.
        own = model.X[rows].toarray()
        n_rep = model.cfg["n_repeat"]
        own_rank = np.argsort(-own, axis=1, kind="stable")[:, :n_rep]
        bonus = np.zeros_like(own)
        np.put_along_axis(bonus, own_rank, 1e3, axis=1)
        bonus[own == 0] = 0
        return base + cf + bonus
    raise ValueError(fam)


def recommend(model: RecModel, customer_ids, k: int = K, exclude_seen: bool = False,
              batch: int = 1000, with_scores: bool = False) -> dict:
    """Top-k StockCodes per customer. exclude_seen=True gives discovery recommendations.
    with_scores=True returns (StockCode, score) pairs instead (batch scoring for the UI)."""
    ids = pd.Index(customer_ids)
    rows_all = model.users.get_indexer(ids)
    out = {}
    for s in range(0, len(ids), batch):
        cid, rows = ids[s:s + batch], rows_all[s:s + batch]
        known = rows >= 0
        sc = np.tile(model.pop + model.pop * EPS, (len(rows), 1))  # unknown customer -> popularity
        if known.any():
            sc[known] = _scores(model, rows[known])
            if exclude_seen:
                seen = model.X[rows[known]].toarray() > 0
                block = sc[known]; block[seen] = -np.inf; sc[known] = block
        top = np.argsort(-sc, axis=1, kind="stable")[:, :k]
        for c, t, row_scores in zip(cid, top, sc):
            # Drop excluded (-inf) products: when fewer than k products are eligible, return a
            # shorter list rather than padding it with products the customer already owns.
            t = t[np.isfinite(row_scores[t])]
            out[c] = (list(zip(model.items[t].tolist(), row_scores[t].round(6).tolist()))
                      if with_scores else model.items[t].tolist())
    return out


# ------------------------------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------------------------------


def ranking_metrics(recs: dict, truth: dict, k: int = K, catalog_size: int | None = None) -> dict:
    """precision@k, recall@k, NDCG@k, hit rate@k averaged over customers with a non-empty truth.

    NDCG rewards hits near the top: each hit at rank r adds 1/log2(r+1), divided by the best
    possible score for that customer (all truth items at the top)."""
    p, r, n, h = [], [], [], []
    shown = set()
    for c, items in truth.items():
        if not items:
            continue
        rec = recs.get(c, [])[:k]
        shown.update(rec)
        hits = [1.0 if i in items else 0.0 for i in rec]
        dcg = sum(hh / np.log2(rank + 2) for rank, hh in enumerate(hits))
        idcg = sum(1 / np.log2(rank + 2) for rank in range(min(len(items), k)))
        p.append(sum(hits) / k); r.append(sum(hits) / len(items)); n.append(dcg / idcg); h.append(float(any(hits)))
    m = {"precision": float(np.mean(p)), "recall": float(np.mean(r)), "ndcg": float(np.mean(n)),
         "hit_rate": float(np.mean(h)), "n_users": len(p)}
    if catalog_size:
        m["coverage"] = len(shown) / catalog_size  # share of the catalog that ever gets recommended
    return m


def build_truth(customer_tx: pd.DataFrame, hist: pd.DataFrame, cutoff: pd.Timestamp) -> tuple[dict, dict]:
    """Products each (already known) customer bought in [T, T+90d): all, and new-to-customer."""
    win = customer_tx[(customer_tx["InvoiceDate"] >= cutoff) & (customer_tx["InvoiceDate"] < cutoff + config.HORIZON)]
    known = set(hist["CustomerID"].unique())
    win = win[win["CustomerID"].isin(known)]
    bought = win.groupby("CustomerID")["StockCode"].agg(set).to_dict()
    seen = hist.groupby("CustomerID")["StockCode"].agg(set).to_dict()
    new = {c: items - seen.get(c, set()) for c, items in bought.items()}
    return bought, {c: s for c, s in new.items() if s}


def candidate_configs() -> list[dict]:
    cands = [{"name": "popularity", "family": "popularity", "n_neighbors": 0},
             {"name": "buy_again", "family": "buy_again", "n_neighbors": 0}]
    for w in ("binary", "log1p"):
        for nn in (10, 20, 50, 200):  # 10 added after 20 won at the grid edge
            cands.append({"name": f"item_cf_{w}_{nn}", "family": "item_cf", "weighting": w, "n_neighbors": nn})
    for rep in (3, 5):
        cands.append({"name": f"hybrid_rep{rep}", "family": "hybrid", "weighting": "log1p", "n_neighbors": 50, "n_repeat": rep})
    return cands


# ------------------------------------------------------------------------------------------
# Product pages: bought together
# ------------------------------------------------------------------------------------------


def bought_together(sales: pd.DataFrame, top_n: int = 5, min_count: int = 20) -> pd.DataFrame:
    """Pairs of products that appear in the same invoice more often than chance.

    support(i, j) = share of invoices containing both; lift = P(i and j) / (P(i) P(j)):
    lift > 1 means 'bought together more than if independent'. min_count drops pairs seen
    in fewer than 20 invoices (lift on tiny counts is noise)."""
    inv = sales[["InvoiceNo", "StockCode"]].drop_duplicates()
    invoices = pd.Index(inv["InvoiceNo"].unique())
    items = np.array(sorted(inv["StockCode"].unique()))
    B = sp.csr_matrix((np.ones(len(inv), dtype=np.float32),
                       (invoices.get_indexer(inv["InvoiceNo"]), np.searchsorted(items, inv["StockCode"]))),
                      shape=(len(invoices), len(items)))
    C = (B.T @ B).tocoo()
    n_inv = len(invoices)
    item_cnt = np.asarray(B.sum(axis=0)).ravel()
    keep = (C.row != C.col) & (C.data >= min_count)
    i, j, c = C.row[keep], C.col[keep], C.data[keep]
    df = pd.DataFrame({"StockCode": items[i], "other": items[j], "count": c.astype(int),
                       "support": c / n_inv, "lift": c * n_inv / (item_cnt[i] * item_cnt[j]),
                       "confidence": c / item_cnt[i]})
    return (df.sort_values(["StockCode", "lift"], ascending=[True, False])
              .groupby("StockCode").head(top_n).reset_index(drop=True))


# ------------------------------------------------------------------------------------------
# Figures + orchestration
# ------------------------------------------------------------------------------------------


def plot_tracks(board: pd.DataFrame, chosen: dict):
    import matplotlib.pyplot as plt
    viz.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, track, title in ((axes[0], "all", "All purchases: NDCG@10"), (axes[1], "new", "New-to-customer: NDCG@10")):
        b = board[board["track"] == track]
        b = b.sort_values("ndcg").groupby("family").tail(1).sort_values("ndcg")
        colors = [viz.BLUE if n == chosen[track] else viz.MUTED for n in b["name"]]
        ax.barh(b["name"], b["ndcg"], color=colors, height=0.65)
        for y, v in enumerate(b["ndcg"]):
            ax.annotate(f"{v:.3f}", xy=(v, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9)
        ax.set_title(title); ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return viz.save(fig, "rec_tracks")


def run() -> dict:
    tx = pd.read_parquet(config.PROCESSED_DIR / "customer_transactions.parquet")
    rev = pd.read_parquet(config.PROCESSED_DIR / "reversed_purchases.parquet")
    T = config.VAL_CUTOFF
    hist = history_at(tx, rev, T)
    truth_all, truth_new = build_truth(tx, hist, T)
    n_catalog = hist["StockCode"].nunique()
    log.info("val: %d customers with purchases in window (%d with new items), catalog %d",
             len(truth_all), len(truth_new), n_catalog)

    rows = []
    for cfg in candidate_configs():
        model = fit_recommender(cfg, hist, T)
        for track, truth, excl in (("all", truth_all, False), ("new", truth_new, True)):
            if track == "new" and cfg["family"] == "buy_again":
                continue  # buy-again can only recommend seen products: not a discovery method
            recs = recommend(model, list(truth), exclude_seen=excl)
            m = ranking_metrics(recs, truth, catalog_size=n_catalog)
            rows.append({"name": cfg["name"], "family": cfg["family"], "track": track, **m})
            with start_run("recommendation", f"{cfg['name']}_{track}", params={k: v for k, v in cfg.items() if k != "name"} | {"track": track},
                           tags={"stage": "select", "eval_cutoff": str(T.date())}):
                mlflow.log_metrics({f"val_{k}": v for k, v in m.items()})
    board = pd.DataFrame(rows)

    # Selection (D25): best NDCG@10 per track; ties (within 0.001) -> simpler (fewer neighbors).
    chosen = {}
    for track in ("all", "new"):
        b = board[board["track"] == track]
        near = b[b["ndcg"] >= b["ndcg"].max() - 0.001].copy()
        near["nn"] = near["name"].map({c["name"]: c["n_neighbors"] for c in candidate_configs()})
        chosen[track] = str(near.sort_values(["nn", "ndcg"], ascending=[True, False]).iloc[0]["name"])
    log.info("selected: %s", chosen)

    sales = pd.read_parquet(config.PROCESSED_DIR / "transactions_cleaned.parquet")
    pairs = bought_together(sales[sales["InvoiceDate"] < T])
    figs = [plot_tracks(board, chosen)]
    cfgs = {c["name"]: c for c in candidate_configs()}
    report = {
        "eval_cutoff": str(T.date()), "n_users_all": len(truth_all), "n_users_new": len(truth_new),
        "catalog_size": n_catalog,
        "selected": {t: cfgs[n] for t, n in chosen.items()},
        "leaderboard": board.round(4).sort_values(["track", "ndcg"], ascending=[True, False]).to_dict(orient="records"),
        "bought_together_pairs_val": int(len(pairs)),
        "bought_together_example": pairs.head(5).round(4).to_dict(orient="records"),
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=str))
    with start_run("recommendation", "selected", params={"all": chosen["all"], "new": chosen["new"]}, tags={"stage": "selected"}):
        mlflow.log_dict(report, "recommendation_metrics.json")
        for f in figs:
            mlflow.log_artifact(str(f), "figures")
    print(board.sort_values(["track", "ndcg"], ascending=[True, False]).round(4).to_string(index=False))
    return report


def load_selected() -> dict:
    return json.loads(REPORT_PATH.read_text())["selected"]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run()
