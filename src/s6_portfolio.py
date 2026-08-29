# -*- coding: utf-8 -*-
"""s6 - Recency and Retention ratios per firm, topic and analysis year.

    Recency   = share of the firm's patents in that topic filed in the analysis year
    Retention = weighted share filed earlier, w(y) = 1 / (y - weight_base_year)

The weight rises for older filing years, so a firm that keeps long-held patents
scores higher. Quadrants are assigned from the direction of change along a
transition, not from absolute thresholds.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import s4_link  # noqa: E402

OUTLIER = -1


def quadrant(d_recency: float, d_retention: float) -> str:
    if d_recency > 0 and d_retention < 0:
        return "Aggressive Exploration"
    if d_recency < 0 and d_retention > 0:
        return "Protective Exploitation"
    if d_recency > 0 and d_retention > 0:
        return "Balanced Expansion"
    if d_recency < 0 and d_retention < 0:
        return "Declining Focus"
    return "Unchanged"


def ratios(filing_years, analysis_year: int, cfg: dict):
    fy = pd.to_numeric(pd.Series(filing_years), errors="coerce").dropna().astype(int)
    n = len(fy)
    if n == 0:
        return float("nan"), float("nan"), 0
    recency = (fy == analysis_year).sum() / n
    return recency, common.retention_ratio(fy, analysis_year, cfg), n


def run(cfg: dict) -> pd.DataFrame:
    wide, years = s4_link.load_assignments(cfg)
    master = pd.read_csv(common.input_dir(cfg, "snapshots") / "master.csv",
                         encoding="utf-8-sig", low_memory=False)
    out = common.stage_dir(cfg, "portfolio")

    p = cfg["portfolio"]
    weight_base = int(p["weight_base_year"])
    min_patents = int(p["min_patents"])

    info = master[["번호", "year", "출원인대표명"]].copy()
    info["firm"] = info["출원인대표명"].astype(str).str.split("|").str[0]
    data = wide.merge(info[["번호", "year", "firm"]], on="번호", how="left")

    firms = p.get("firms") or []
    if not firms:
        sizes = data["firm"].value_counts()
        firms = sizes[sizes >= int(p["min_firm_patents"])].index.tolist()
    common.log(cfg, f"[s6] mode={cfg['run']['mode']} firms={len(firms)} "
                    f"weight w(y)=1/(y-{weight_base})")

    rows = []
    for firm in firms:
        fdf = data[data["firm"] == firm]
        if fdf.empty:
            common.log(cfg, f"[s6] {firm}: no patents, skipped")
            continue
        for year in years:
            col = f"Topic_{year}"
            sub = fdf[fdf[col].notna() & (fdf[col] != OUTLIER)]
            for topic, g in sub.groupby(col):
                recency, retention, n = ratios(g["year"], year, cfg)
                if n < min_patents:
                    continue
                rows.append({"firm": firm, "year": year, "topic": int(topic),
                             "n_patents": n, "recency_ratio": recency,
                             "retention_ratio": retention})
        common.log(cfg, f"[s6] {firm}: {sum(r['firm'] == firm for r in rows)} firm-topic cells")

    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "metrics.csv", index=False, encoding="utf-8-sig")

    moves = transitions(cfg, metrics, years)
    moves.to_csv(out / "transitions.csv", index=False, encoding="utf-8-sig")

    counts = moves["pattern"].value_counts().to_dict() if not moves.empty else {}
    common.log(cfg, "[s6] patterns: "
                    + "  ".join(f"{k}={v}" for k, v in counts.items()))

    common.record(cfg, "s6_portfolio", {
        "weight_base_year": weight_base,
        "min_patents": min_patents,
        "firms": list(firms),
        "n_cells": int(len(metrics)),
        "n_transitions": int(len(moves)),
        "patterns": {k: int(v) for k, v in counts.items()},
    })
    common.log(cfg, f"[s6] written to {out}")
    common.log(cfg)
    return metrics


def transitions(cfg: dict, metrics: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    """Attach firm metrics to the s4 topic links and classify each move."""
    links = common.input_dir(cfg, "links")
    lookup = {(r.firm, r.year, r.topic): r for r in metrics.itertuples()}
    rows = []

    for y_from, y_to in zip(years, years[1:]):
        f = links / f"transitions_{y_from}_{y_to}.csv"
        if not f.exists():
            continue
        tr = pd.read_csv(f, encoding="utf-8-sig")
        # 'None' marks patents absent that year; topics arrive as floats via csv.
        for col in ("from_topic", "to_topic"):
            tr[col] = pd.to_numeric(tr[col], errors="coerce")
        tr = tr.dropna(subset=["from_topic", "to_topic"])
        tr = tr[(tr["from_topic"] != OUTLIER) & (tr["to_topic"] != OUTLIER)]

        for firm in metrics["firm"].unique():
            for r in tr.itertuples():
                a = lookup.get((firm, y_from, int(r.from_topic)))
                b = lookup.get((firm, y_to, int(r.to_topic)))
                if a is None or b is None:
                    continue
                d_rec = b.recency_ratio - a.recency_ratio
                d_ret = b.retention_ratio - a.retention_ratio
                rows.append({
                    "firm": firm,
                    "from_year": y_from, "from_topic": int(r.from_topic),
                    "to_year": y_to, "to_topic": int(r.to_topic),
                    "shared_patents": int(r.count),
                    "from_n": a.n_patents, "to_n": b.n_patents,
                    "d_recency": d_rec, "d_retention": d_ret,
                    "pattern": quadrant(d_rec, d_ret),
                })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="s6 recency / retention portfolio metrics")
    ap.add_argument("--config", default=None)
    ap.add_argument("--mode", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--from", dest="source", default=None,
                    help="run directory to read inputs from")
    ap.add_argument("--weight-base-year", type=int, default=None)
    ap.add_argument("--all-firms", action="store_true",
                    help="ignore the firm list in the config")
    args = ap.parse_args()

    cfg = common.load_config(args.config, mode=args.mode, tag=args.tag,
                             source=args.source)
    if args.weight_base_year is not None:
        cfg["portfolio"]["weight_base_year"] = args.weight_base_year
    if args.all_firms:
        cfg["portfolio"]["firms"] = []
    run(cfg)


if __name__ == "__main__":
    main()
