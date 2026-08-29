# -*- coding: utf-8 -*-
"""Figures built from a run directory. Reads CSVs only, never recomputes.

    python notebooks/figures.py --run paper --figures 9,10,11
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PSEUDO = ("_expire", "_None", "_-1", "_nan")  # sink / outlier nodes, not real topics


def run_dir(run: str) -> Path:
    d = ROOT / "runs" / run
    if not d.exists():
        raise FileNotFoundError(d)
    return d


def out_dir(run: str) -> Path:
    d = run_dir(run) / "figures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _rank_trajectory(run: str, layer: str, top_n: int, drop_pseudo: bool) -> pd.DataFrame:
    df = pd.read_csv(run_dir(run) / "network" / "rank_trajectory.csv", encoding="utf-8-sig")
    df = df[df["layer"] == layer].copy()
    df["node"] = df["node"].astype(str)
    if drop_pseudo:
        df = df[~df["node"].str.endswith(PSEUDO)]
        df = df[df["node"].str.lower() != "nan"]
    # Rank within the filtered set so removed pseudo-nodes do not leave gaps.
    df["rank"] = df.groupby("year")["cpr"].rank(ascending=False, method="min").astype(int)
    keep = df[df["year"] == df["year"].max()].nsmallest(top_n, "rank")["node"]
    return df[df["node"].isin(set(keep))]


def _plot_ranks(df: pd.DataFrame, title: str, path: Path, ylim_pad: int = 1) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for node, g in df.groupby("node"):
        g = g.sort_values("year")
        ax.plot(g["year"], g["rank"], marker="o", markersize=5, linewidth=1.8, label=node)
        last = g.iloc[-1]
        ax.annotate(f" {node}", (last["year"], last["rank"]),
                    va="center", fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Year")
    ax.set_ylabel("CPR rank")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.set_ylim(df["rank"].max() + ylim_pad, 0)
    ax.set_xlim(df["year"].min() - 0.3, df["year"].max() + 2.2)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure_9(run: str, top_n: int = 8) -> Path:
    """Firm positions in the technology ecosystem (CPR rank trajectories)."""
    df = _rank_trajectory(run, "firm", top_n, drop_pseudo=True)
    path = out_dir(run) / "fig09_firm_rank.png"
    _plot_ranks(df, "Evolution of firm positions (CPR rank)", path)
    return path


def figure_10(run: str, top_n: int = 8) -> Path:
    """Country positions in the technology ecosystem."""
    df = _rank_trajectory(run, "country", top_n, drop_pseudo=True)
    path = out_dir(run) / "fig10_country_rank.png"
    _plot_ranks(df, "Evolution of country positions (CPR rank)", path)
    return path


def figure_11(run: str, firms: list[str] | None = None) -> Path:
    """Portfolio trajectories of selected firms in Recency-Retention space."""
    p = run_dir(run) / "portfolio"
    metrics = pd.read_csv(p / "metrics.csv", encoding="utf-8-sig")
    moves = pd.read_csv(p / "transitions.csv", encoding="utf-8-sig")
    firms = firms or ["GENERAL ELECTRIC CO", "BOEING CO"]
    colors = {"GENERAL ELECTRIC CO": "#9467bd", "BOEING CO": "#d62728",
              "HEWLETT PACKARD CO": "#1f77b4"}
    abbr = {"GENERAL ELECTRIC CO": "GE", "BOEING CO": "BOEING",
            "HEWLETT PACKARD CO": "HP"}

    fig, ax = plt.subplots(figsize=(10, 7))
    for firm in firms:
        col = colors.get(firm, "gray")
        mv = moves[moves["firm"] == firm]
        for r in mv.itertuples():
            a = metrics[(metrics.firm == firm) & (metrics.year == r.from_year)
                        & (metrics.topic == r.from_topic)]
            b = metrics[(metrics.firm == firm) & (metrics.year == r.to_year)
                        & (metrics.topic == r.to_topic)]
            if a.empty or b.empty:
                continue
            a, b = a.iloc[0], b.iloc[0]
            ax.annotate("", xy=(b.recency_ratio, b.retention_ratio),
                        xytext=(a.recency_ratio, a.retention_ratio),
                        arrowprops=dict(arrowstyle="->", color=col, alpha=0.55, lw=1.4))

        m = metrics[metrics.firm == firm]
        ax.scatter(m["recency_ratio"], m["retention_ratio"],
                   s=m["n_patents"] * 12, color=col, alpha=0.75,
                   edgecolor="white", linewidth=1.0, label=abbr.get(firm, firm), zorder=3)
        for r in m.itertuples():
            ax.annotate(f"{abbr.get(firm, firm)}:{r.year}-{r.topic}",
                        (r.recency_ratio, r.retention_ratio),
                        fontsize=7, color=col, alpha=0.9,
                        xytext=(4, 4), textcoords="offset points")

    ax.set_xlabel("Recency ratio")
    ax.set_ylabel("Retention ratio")
    ax.set_title("Portfolio trajectories along shared technological origins")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()
    path = out_dir(run) / "fig11_firm_portfolio.png"
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def figure_12(run: str, firm: str = "HEWLETT PACKARD CO",
              years: tuple[int, int] = (2017, 2018)) -> Path:
    """One firm's topics repositioning between two years, coloured by quadrant."""
    p = run_dir(run) / "portfolio"
    metrics = pd.read_csv(p / "metrics.csv", encoding="utf-8-sig")
    moves = pd.read_csv(p / "transitions.csv", encoding="utf-8-sig")
    y0, y1 = years
    mv = moves[(moves.firm == firm) & (moves.from_year == y0) & (moves.to_year == y1)]

    palette = {"Aggressive Exploration": "#d62728",
               "Protective Exploitation": "#1f77b4",
               "Declining Focus": "#7f7f7f",
               "Balanced Expansion": "#2ca02c",
               "Unchanged": "#cccccc"}

    fig, ax = plt.subplots(figsize=(9, 7))
    m = metrics[(metrics.firm == firm) & (metrics.year.isin(years))]
    ax.scatter(m["recency_ratio"], m["retention_ratio"], s=m["n_patents"] * 6,
               color="#d9d9d9", alpha=0.5, edgecolor="none", zorder=1)

    for r in mv.itertuples():
        a = metrics[(metrics.firm == firm) & (metrics.year == y0) & (metrics.topic == r.from_topic)]
        b = metrics[(metrics.firm == firm) & (metrics.year == y1) & (metrics.topic == r.to_topic)]
        if a.empty or b.empty:
            continue
        a, b = a.iloc[0], b.iloc[0]
        col = palette.get(r.pattern, "gray")
        ax.annotate("", xy=(b.recency_ratio, b.retention_ratio),
                    xytext=(a.recency_ratio, a.retention_ratio),
                    arrowprops=dict(arrowstyle="->", color=col, alpha=0.8, lw=1.6))
        ax.scatter([b.recency_ratio], [b.retention_ratio], s=b.n_patents * 6,
                   color=col, alpha=0.9, edgecolor="white", zorder=3)
        ax.annotate(f"T{r.to_topic}", (b.recency_ratio, b.retention_ratio),
                    fontsize=8, color=col, xytext=(4, 4), textcoords="offset points")

    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c,
                          markersize=9, label=k)
               for k, c in palette.items() if (mv["pattern"] == k).any()]
    ax.legend(handles=handles, fontsize=8, loc="upper right")
    ax.set_xlabel("Recency ratio")
    ax.set_ylabel("Retention ratio")
    ax.set_title(f"{firm}: topic repositioning {y0} to {y1}")
    ax.grid(True, linestyle="--", alpha=0.3)
    path = out_dir(run) / f"fig12_{firm.split()[0].lower()}_{y0}_{y1}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


BUILDERS = {"9": figure_9, "10": figure_10, "11": figure_11, "12": figure_12}


def main() -> None:
    ap = argparse.ArgumentParser(description="build figures from a run directory")
    ap.add_argument("--run", default="paper")
    ap.add_argument("--figures", default="9,10,11,12")
    args = ap.parse_args()

    for key in args.figures.split(","):
        key = key.strip()
        if key not in BUILDERS:
            raise SystemExit(f"unknown figure: {key}")
        print(f"figure {key}: {BUILDERS[key](args.run)}")


if __name__ == "__main__":
    main()
