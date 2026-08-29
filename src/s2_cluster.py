# -*- coding: utf-8 -*-
"""s2 - Yearly clustering on CPC vectors.

Clustering runs on CPC code frequencies, not on text embeddings: UMAP is applied
outside BERTopic and BERTopic's own reduction is disabled, so BERTopic only
produces the c-TF-IDF + MMR keywords for each cluster.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def cpc_codes(raw: str, level: str) -> list[str]:
    """'B30B15/02, B22F5/007' -> codes truncated to the requested level."""
    codes = [c.strip() for c in str(raw).split(",") if c.strip()]
    if level == "class":
        return [c[0:3] for c in codes]           # B30
    if level == "subclass":
        return [c[0:4] for c in codes]           # B30B
    if level == "maingroup":
        return [c.split("/")[0] for c in codes]  # B30B15
    if level == "subgroup":
        return codes                             # B30B15/02
    raise ValueError(f"unknown cpc_level: {level}")


def cpc_matrix(series: pd.Series, level: str) -> pd.DataFrame:
    """Frequency matrix; column order follows first appearance of each code."""
    from collections import Counter
    return pd.DataFrame([Counter(cpc_codes(x, level)) for x in series]).fillna(0)


def make_umap(cfg: dict):
    from umap import UMAP
    u = cfg["cluster"]["umap"]
    return UMAP(n_neighbors=u["n_neighbors"], n_components=u["n_components"],
                min_dist=u["min_dist"], metric=u["metric"],
                random_state=u["random_state"])


def make_hdbscan(cfg: dict, min_cluster_size: int):
    from hdbscan import HDBSCAN
    h = cfg["cluster"]["hdbscan"]
    return HDBSCAN(
        min_cluster_size=int(min_cluster_size),
        metric=h["metric"],
        cluster_selection_method=h["cluster_selection_method"],
        alpha=h.get("alpha", 1.0),
        prediction_data=True,
        gen_min_span_tree=True,  # required for relative_validity_ (DBCV)
    )


def make_topic_model(cfg: dict, hdbscan_model, embedding_model):
    from bertopic import BERTopic
    from bertopic.dimensionality import BaseDimensionalityReduction
    from bertopic.representation import MaximalMarginalRelevance
    from sklearn.feature_extraction.text import CountVectorizer

    v = cfg["cluster"]["vectorizer"]
    vectorizer_model = CountVectorizer(stop_words=v["stop_words"],
                                       ngram_range=tuple(v["ngram_range"]),
                                       min_df=v["min_df"])
    mmr = MaximalMarginalRelevance(
        diversity=cfg["cluster"]["representation"]["mmr_diversity"])
    return BERTopic(
        embedding_model=embedding_model,
        umap_model=BaseDimensionalityReduction(),  # reduction already done
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        representation_model={"MMR": mmr},  # dict form adds the MMR column
        top_n_words=cfg["cluster"]["top_n_words"],
        verbose=False,
    )


def load_embedding_model(cfg: dict):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(cfg["cluster"]["embedding_model"])


def min_cluster_size_for(cfg: dict, year: int) -> int:
    mcs = cfg["cluster"]["hdbscan"]["min_cluster_size"]
    return int(mcs.get(year, mcs.get(str(year), mcs["default"])))


def performance(topic_model) -> dict:
    sizes = topic_model.get_topic_freq()
    real = sizes[sizes["Topic"] != -1]
    total = int(sizes["Count"].sum())
    n_real = int(real["Count"].sum())
    outlier = int(sizes.loc[sizes["Topic"] == -1, "Count"].sum())
    return {
        "total_topics": int(len(real)),
        "outlier_percentage": (outlier / total * 100) if total else 0.0,
        "largest_topic_percentage": (real["Count"].max() / n_real * 100) if n_real else 0.0,
        "average_topic_size": (n_real / len(real)) if len(real) else 0.0,
        "DBCV": float(topic_model.hdbscan_model.relative_validity_),
    }


def _load_snapshots(cfg: dict):
    snap = common.stage_dir(cfg, "snapshots", create=False)
    master = pd.read_csv(snap / "master.csv", encoding="utf-8-sig", low_memory=False)
    membership = pd.read_csv(snap / "membership.csv", encoding="utf-8-sig")
    return master, membership


def _subset(master: pd.DataFrame, membership: pd.DataFrame, year: int) -> pd.DataFrame:
    ids = set(membership.loc[membership["snapshot_year"] == year, "번호"])
    # Keep master's row order: UMAP output depends on it.
    return master[master["번호"].isin(ids)].reset_index(drop=True)


def run(cfg: dict, years: list[int] | None = None) -> pd.DataFrame:
    master, membership = _load_snapshots(cfg)
    out_topics = common.stage_dir(cfg, "topics")
    out_metrics = common.stage_dir(cfg, "metrics")
    level = cfg["cluster"]["cpc_level"]

    if years is None:
        years = sorted(membership["snapshot_year"].unique().tolist())

    common.log(cfg, f"[s2] mode={cfg['run']['mode']} cpc_level={level}")
    embedding_model = load_embedding_model(cfg)

    rows = []
    for year in years:
        sub = _subset(master, membership, year)
        if sub["요약(원문)"].isna().any():
            raise ValueError(f"{year}: missing abstracts; check s1 output")
        docs = sub["요약(원문)"].astype(str).tolist()

        mcs = min_cluster_size_for(cfg, year)
        common.log(cfg, f"[s2] {year} docs={len(sub):,} min_cluster_size={mcs}")

        embeddings = make_umap(cfg).fit_transform(cpc_matrix(sub["공통특허분류"], level))
        topic_model = make_topic_model(cfg, make_hdbscan(cfg, mcs), embedding_model)
        topics, probs = topic_model.fit_transform(docs, embeddings)

        # Store the patent id instead of the abstract text (licence + size).
        assignment = pd.DataFrame({"번호": sub["번호"].to_numpy(), "Topic": topics})
        if probs is not None and getattr(probs, "ndim", 1) == 1:
            assignment["Probability"] = probs
        assignment.to_csv(out_topics / f"{year}_assignment.csv",
                          index=False, encoding="utf-8-sig")
        topic_model.get_topic_info().to_csv(out_topics / f"{year}_info.csv",
                                            index=False, encoding="utf-8-sig")

        m = performance(topic_model)
        m.update({"year": year, "n_docs": len(sub), "min_cluster_size": mcs})
        rows.append(m)
        common.log(cfg, f"[s2]   -> {m['total_topics']} topics, DBCV={m['DBCV']:.3f}, "
                        f"outliers {m['outlier_percentage']:.1f}%")

    metrics = pd.DataFrame(rows)[[
        "year", "n_docs", "min_cluster_size", "total_topics",
        "outlier_percentage", "largest_topic_percentage", "average_topic_size", "DBCV",
    ]]
    metrics.to_csv(out_metrics / "cluster_metrics.csv", index=False, encoding="utf-8-sig")

    common.record(cfg, "s2_cluster", {
        "cpc_level": level,
        "embedding_model": cfg["cluster"]["embedding_model"],
        "topics_per_year": {int(r.year): int(r.total_topics) for r in metrics.itertuples()},
        "dbcv_per_year": {int(r.year): round(float(r.DBCV), 4) for r in metrics.itertuples()},
    })
    common.log(cfg, f"[s2] written to {out_topics}")
    common.log(cfg)
    return metrics


def run_grid(cfg: dict, years: list[int] | None = None) -> pd.DataFrame:
    """Sweep year x input representation x min_cluster_size (paper Fig. 5/6/A1)."""
    master, membership = _load_snapshots(cfg)
    out_metrics = common.stage_dir(cfg, "metrics")

    g = cfg["cluster"]["grid"]
    start, stop, step = g["min_cluster_size"]
    mcs_list = list(range(start, stop, step))
    doc_types = g["doc_types"]
    if years is None:
        years = sorted(membership["snapshot_year"].unique().tolist())

    total = len(years) * len(doc_types) * len(mcs_list)
    common.log(cfg, f"[s2-grid] {total} combinations")

    embedding_model = load_embedding_model(cfg)
    records, n = [], 0

    for year in years:
        sub = _subset(master, membership, year)
        docs = sub["요약(원문)"].astype(str).tolist()

        for doc_type in doc_types:
            if doc_type in ("class", "subclass", "maingroup", "subgroup"):
                source = cpc_matrix(sub["공통특허분류"], doc_type)
            elif doc_type == "abstract":
                source = embedding_model.encode(docs, show_progress_bar=False)
            elif doc_type == "claim":
                source = embedding_model.encode(
                    sub["대표 청구항"].astype(str).tolist(), show_progress_bar=False)
            else:
                raise ValueError(f"unknown doc_type: {doc_type}")

            embeddings = make_umap(cfg).fit_transform(source)

            for mcs in mcs_list:
                topic_model = make_topic_model(cfg, make_hdbscan(cfg, mcs), embedding_model)
                topic_model.fit_transform(docs, embeddings)
                rec = performance(topic_model)
                rec.update({"year": year, "document_type": doc_type,
                            "min_cluster_size": mcs})
                records.append(rec)
                n += 1
                common.log(cfg, f"[s2-grid] {n}/{total} {year} {doc_type} mcs={mcs} "
                                f"topics={rec['total_topics']} DBCV={rec['DBCV']:.3f}")

    grid = pd.DataFrame(records)[[
        "year", "document_type", "min_cluster_size", "total_topics",
        "outlier_percentage", "largest_topic_percentage", "average_topic_size", "DBCV",
    ]]

    # Combinations excluded from the DBCV averages (paper section 4.2).
    f = g["filter"]
    grid["available"] = (
        (grid["total_topics"] >= f["min_topics"])
        & (grid["total_topics"] <= f["max_topics"])
        & (grid["largest_topic_percentage"] < f["max_largest_pct"])
    ).astype(int)

    grid.to_csv(out_metrics / "dbcv_grid.csv", index=False, encoding="utf-8-sig")
    common.record(cfg, "s2_cluster_grid", {
        "n_combinations": int(len(grid)),
        "n_available": int(grid["available"].sum()),
        "filter": f,
    })
    common.log(cfg, f"[s2-grid] written to {out_metrics / 'dbcv_grid.csv'}")
    return grid


def main() -> None:
    ap = argparse.ArgumentParser(description="s2 yearly clustering")
    ap.add_argument("--config", default=None)
    ap.add_argument("--mode", default=None, choices=["alive", "filing"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--years", default=None, help="e.g. 2013,2014")
    args = ap.parse_args()

    cfg = common.load_config(args.config, mode=args.mode, tag=args.tag)
    years = [int(y) for y in args.years.split(",")] if args.years else None

    if args.grid or cfg["cluster"]["grid"]["enabled"]:
        run_grid(cfg, years)
    else:
        run(cfg, years)


if __name__ == "__main__":
    main()
