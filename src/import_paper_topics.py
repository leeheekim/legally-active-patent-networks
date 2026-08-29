# -*- coding: utf-8 -*-
"""Import the published topic assignments into a run directory.

The archived files ({year}_result_document.xlsx) identify patents by abstract
text, so abstracts are matched back to patent ids using the alive master table.
Produces runs/paper/topics/ so s4 can be checked against the paper without
re-running the clustering.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def run(cfg: dict, source: Path, master_run: str = "alive") -> pd.DataFrame:
    master_dir = common.ROOT / "runs" / master_run / "snapshots"
    if not (master_dir / "master.csv").exists():
        raise FileNotFoundError(f"run s1 first: {master_dir}/master.csv missing")

    master = pd.read_csv(master_dir / "master.csv", encoding="utf-8-sig", low_memory=False)
    abstract_to_id: dict[str, str] = {}
    for a, n in zip(master["요약(원문)"].astype(str).str.strip(), master["번호"]):
        abstract_to_id.setdefault(a, n)

    out = common.stage_dir(cfg, "topics")
    rows = []
    for f in sorted(source.glob("*_result_document.xlsx")):
        year = int(f.name.split("_")[0])
        doc = pd.read_excel(f, index_col=0)
        doc["번호"] = doc["Document"].astype(str).str.strip().map(abstract_to_id)
        unmatched = int(doc["번호"].isna().sum())
        doc = doc.dropna(subset=["번호"]).drop_duplicates("번호")

        doc[["번호", "Topic"]].to_csv(out / f"{year}_assignment.csv",
                                      index=False, encoding="utf-8-sig")
        info = source / f"{year}_result_topic.xlsx"
        if info.exists():
            pd.read_excel(info, index_col=0).to_csv(out / f"{year}_info.csv",
                                                    index=False, encoding="utf-8-sig")

        n_real = int(doc.loc[doc["Topic"] != -1, "Topic"].nunique())
        rows.append({"year": year, "docs": len(doc), "topics": n_real,
                     "unmatched": unmatched})
        common.log(cfg, f"[import] {year} docs={len(doc):,} topics={n_real} "
                        f"unmatched={unmatched}")

    # Copy the snapshot tables so the imported run is self-contained.
    dst = common.stage_dir(cfg, "snapshots")
    for name in ("master.csv", "membership.csv", "summary.csv"):
        if (master_dir / name).exists():
            shutil.copy(master_dir / name, dst / name)

    summary = pd.DataFrame(rows)
    common.record(cfg, "import_paper_topics", {
        "source": str(source),
        "topics_per_year": {int(r.year): int(r.topics) for r in summary.itertuples()},
        "docs_per_year": {int(r.year): int(r.docs) for r in summary.itertuples()},
        "unmatched_total": int(summary["unmatched"].sum()),
    })
    common.log(cfg, f"[import] written to {out}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="import published topic assignments")
    ap.add_argument("--config", default=None)
    ap.add_argument("--source", required=True, help="folder holding the xlsx files")
    ap.add_argument("--master-run", default="alive",
                    help="run whose master.csv supplies the abstract -> id map")
    args = ap.parse_args()

    cfg = common.load_config(args.config, mode="paper")
    run(cfg, Path(args.source), args.master_run)


if __name__ == "__main__":
    main()
