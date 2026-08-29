# -*- coding: utf-8 -*-
"""s5 - Coupled PageRank over the technology / firm / country layers.

For each analysis year the network holds every topic up to that year, linked to
the next year's topics (s4 transitions) and to the firms and countries that own
the patents. Only the technology layer has intra-layer edges; the other two are
connected through the coupling terms.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import s4_link  # noqa: E402

OUTLIER = -1


# --------------------------------------------------------------------------- #
# Edge construction
# --------------------------------------------------------------------------- #
def tech_edges_upto(cfg: dict, wide: pd.DataFrame, years: list[int],
                    analysis_year: int) -> list[tuple[str, str, float]]:
    """Intra-layer edges: topic -> next year's topic, plus an 'expire' sink."""
    def _tid(v) -> str:
        """Topic id as it appears in a node name. Non-numeric values (the
        'None' marker s4 uses for patents absent from a year) pass through."""
        try:
            return str(int(float(v)))
        except (TypeError, ValueError):
            return str(v)

    links = common.input_dir(cfg, "links")
    edges: list[tuple[str, str, float]] = []

    for y in years:
        if y >= analysis_year:
            break
        f = links / f"transitions_{y}_{y + 1}.csv"
        if not f.exists():
            raise FileNotFoundError(f"{f} missing; run s4 first")
        tr = pd.read_csv(f, encoding="utf-8-sig")
        for r in tr.itertuples():
            # Topic ids must be normalised to int before they go into a node
            # name. s4 writes them as floats whenever a run has missing values,
            # so '0' and '0.0' would otherwise become two nodes for one cluster
            # - and since the expire sink and the actor edges below use int(),
            # the cluster's intra-layer and inter-layer edges would attach to
            # different halves of it.
            edges.append((f"{y}_{_tid(r.from_topic)}",
                          f"{y + 1}_{_tid(r.to_topic)}", float(r.count)))

        # Patents that leave the population carry weight to a sink node.
        col, nxt = f"Topic_{y}", f"Topic_{y + 1}"
        gone = wide[wide[nxt].isna()]
        counts = gone[col].dropna()
        counts = counts[counts != OUTLIER].value_counts()
        for topic, n in counts.items():
            edges.append((f"{y}_{int(topic)}", f"{y + 1}_expire", float(n)))

    return edges


def actor_edges_upto(wide: pd.DataFrame, master: pd.DataFrame, years: list[int],
                     analysis_year: int) -> tuple[list, list, list]:
    """Inter-layer edges: topic -> country and topic -> firm, with pair counts."""
    info = master[["번호", "출원인대표명", "출원인국가"]].copy()
    info["firm"] = info["출원인대표명"].astype(str).str.split("|").str[0]
    info["country"] = info["출원인국가"].astype(str).str.split("|").str[0]
    joined = wide.merge(info[["번호", "firm", "country"]], on="번호", how="left")

    country_edges, firm_edges = [], []
    for y in years:
        if y > analysis_year:
            break
        col = f"Topic_{y}"
        sub = joined[joined[col].notna()]
        for actor, bucket in (("country", country_edges), ("firm", firm_edges)):
            g = sub.groupby([col, actor]).size()
            for (topic, name), n in g.items():
                bucket.append((f"{y}_{int(topic)}", name, float(n)))

    pairs = joined[["country", "firm"]].dropna().drop_duplicates()
    country_firm_edges = list(pairs.itertuples(index=False, name=None))
    return country_edges, firm_edges, country_firm_edges


# --------------------------------------------------------------------------- #
# Coupled PageRank
# --------------------------------------------------------------------------- #
def _tech_matrix(edges, nodes):
    index = {n: i for i, n in enumerate(nodes)}
    A = np.zeros((len(nodes), len(nodes)))
    for src, dst, w in edges:
        A[index[dst], index[src]] += w
    return A, index


def _interlayer_matrix(edges, from_nodes, to_nodes, weighted=True):
    fi = {n: i for i, n in enumerate(from_nodes)}
    ti = {n: i for i, n in enumerate(to_nodes)}
    M = np.zeros((len(from_nodes), len(to_nodes)))
    for edge in edges:
        src, dst = edge[0], edge[1]
        w = float(edge[2]) if weighted else 1.0
        if src in fi and dst in ti:
            M[fi[src], ti[dst]] += w
    return M


def _transition_matrix(A):
    T = np.zeros_like(A, dtype=float)
    n = A.shape[0]
    for j in range(n):
        s = A[:, j].sum()
        T[:, j] = A[:, j] / s if s else 1.0 / n
    return T


def cpr_three_layers(tech_edges, country_nodes, firm_nodes,
                     tech_country_edges, tech_firm_edges, country_firm_edges,
                     c=0.85, theta=0.5, max_iter=100, tol=1e-6):
    """Returns (tech, country, firm) centrality dicts. theta is shared by all
    six coupling terms, as in the original implementation."""
    tech_set = {n for e in tech_edges for n in (e[0], e[1])}
    tech_set |= {e[0] for e in tech_country_edges}
    tech_set |= {e[0] for e in tech_firm_edges}
    tech_nodes = list(tech_set)

    A_tech, tech_index = _tech_matrix(tech_edges, tech_nodes)
    B_tc = _interlayer_matrix(tech_country_edges, tech_nodes, country_nodes)
    B_tf = _interlayer_matrix(tech_firm_edges, tech_nodes, firm_nodes)
    B_cf = _interlayer_matrix(country_firm_edges, country_nodes, firm_nodes, weighted=False)

    n_tech, n_country, n_firm = len(tech_nodes), len(country_nodes), len(firm_nodes)
    phi_tech = np.ones(n_tech)
    phi_country = np.ones(n_country)
    phi_firm = np.ones(n_firm)

    D_tc = B_tc.sum() or 1.0
    D_tf = B_tf.sum() or 1.0
    D_cf = B_cf.sum() or 1.0
    T = _transition_matrix(A_tech)

    iterations = max_iter
    for it in range(max_iter):
        old = (phi_tech.copy(), phi_country.copy(), phi_firm.copy())

        # Technology layer updates internally; the other two carry over.
        tech_update = c * (T @ phi_tech) + (1 - c) * np.ones(n_tech)
        country_update, firm_update = old[1], old[2]

        factor_tech = ((1 + np.power(B_tc @ country_update / D_tc, theta))
                       * (1 + np.power(B_tf @ firm_update / D_tf, theta)))
        factor_country = ((1 + np.power(B_tc.T @ tech_update / D_tc, theta))
                          * (1 + np.power(B_cf @ firm_update / D_cf, theta)))
        factor_firm = ((1 + np.power(B_tf.T @ tech_update / D_tf, theta))
                       * (1 + np.power(B_cf.T @ country_update / D_cf, theta)))

        new_tech = tech_update * factor_tech
        new_country = country_update * factor_country
        new_firm = firm_update * factor_firm

        # Each layer sums to its node count.
        new_tech *= n_tech / new_tech.sum()
        new_country *= n_country / new_country.sum()
        new_firm *= n_firm / new_firm.sum()

        delta = (np.linalg.norm(new_tech - old[0], 1)
                 + np.linalg.norm(new_country - old[1], 1)
                 + np.linalg.norm(new_firm - old[2], 1))
        phi_tech, phi_country, phi_firm = new_tech, new_country, new_firm
        if delta < tol:
            iterations = it + 1
            break

    tech = {n: phi_tech[tech_index[n]] for n in tech_nodes if n in tech_index}
    country = {n: phi_country[i] for i, n in enumerate(country_nodes)}
    firm = {n: phi_firm[i] for i, n in enumerate(firm_nodes)}
    return tech, country, firm, iterations


# --------------------------------------------------------------------------- #
def run(cfg: dict) -> pd.DataFrame:
    wide, years = s4_link.load_assignments(cfg)
    master = pd.read_csv(common.input_dir(cfg, "snapshots") / "master.csv",
                         encoding="utf-8-sig", low_memory=False)
    out = common.stage_dir(cfg, "network")

    net = cfg["network"]
    c, theta = net["damping"], net["feedback"]
    common.log(cfg, f"[s5] mode={cfg['run']['mode']} damping={c} feedback={theta}")

    all_rows = []
    for analysis_year in years[1:]:
        t_edges = tech_edges_upto(cfg, wide, years, analysis_year)
        c_edges, f_edges, cf_edges = actor_edges_upto(wide, master, years, analysis_year)
        country_nodes = sorted({e[1] for e in c_edges})
        firm_nodes = sorted({e[1] for e in f_edges})

        tech, country, firm, iters = cpr_three_layers(
            t_edges, country_nodes, firm_nodes, c_edges, f_edges, cf_edges,
            c=c, theta=theta, max_iter=net["max_iter"], tol=net["tol"])

        rows = ([{"layer": "technology", "node": k, "cpr": v} for k, v in tech.items()]
                + [{"layer": "country", "node": k, "cpr": v} for k, v in country.items()]
                + [{"layer": "firm", "node": k, "cpr": v} for k, v in firm.items()])
        df = pd.DataFrame(rows)
        df["rank"] = df.groupby("layer")["cpr"].rank(ascending=False, method="min").astype(int)
        df.insert(0, "year", analysis_year)
        df.sort_values(["layer", "rank"]).to_csv(
            out / f"centrality_{analysis_year}.csv", index=False, encoding="utf-8-sig")
        all_rows.append(df)

        common.log(cfg, f"[s5] {analysis_year} tech={len(tech)} country={len(country)} "
                        f"firm={len(firm)} iters={iters}")

    combined = pd.concat(all_rows, ignore_index=True)
    combined.to_csv(out / "rank_trajectory.csv", index=False, encoding="utf-8-sig")

    common.record(cfg, "s5_network", {
        "damping": c, "feedback": theta,
        "years": years[1:],
        "nodes_per_year": {int(y): int((combined["year"] == y).sum()) for y in years[1:]},
    })
    common.log(cfg, f"[s5] written to {out}")
    common.log(cfg)
    return combined


def main() -> None:
    ap = argparse.ArgumentParser(description="s5 coupled PageRank")
    ap.add_argument("--config", default=None)
    ap.add_argument("--mode", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--from", dest="source", default=None,
                    help="run directory to read inputs from")
    ap.add_argument("--damping", type=float, default=None)
    ap.add_argument("--feedback", type=float, default=None)
    ap.add_argument("--max-iter", dest="max_iter", type=int, default=None,
                    help="override the iteration cap (diagnostic runs)")
    args = ap.parse_args()

    cfg = common.load_config(args.config, mode=args.mode, tag=args.tag,
                             source=args.source)
    if args.max_iter is not None:
        cfg["network"]["max_iter"] = args.max_iter
    if args.damping is not None:
        cfg["network"]["damping"] = args.damping
    if args.feedback is not None:
        cfg["network"]["feedback"] = args.feedback
    run(cfg)


if __name__ == "__main__":
    main()
