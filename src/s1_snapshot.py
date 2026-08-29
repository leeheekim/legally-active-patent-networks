# -*- coding: utf-8 -*-
"""s1 - Build yearly cumulative snapshots.

alive : keep patents whose rights are in force in year y
filing: keep everything filed up to year y
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

# Only the columns used downstream (the source file has 79).
COLUMNS = [
    "번호",            # join key everywhere
    "출원일",
    "year",           # filing year
    "공통특허분류",     # CPC, clustering input for s2
    "요약(원문)",       # abstract, keyword extraction in s2
    "대표 청구항",      # claim, used by the s2 grid search
    "출원인대표명",     # firm layer in s5
    "출원인국가",       # country layer in s5
    "최종 상태",
    "Alive_year",     # 0 = still in force; otherwise the year the rights ended
    "final_code",
]


def build(cfg: dict) -> pd.DataFrame:
    src = common.resolve(cfg["data"]["source"])
    y0 = int(cfg["data"]["year_start"])
    y1 = int(cfg["data"]["year_end"])
    mode = cfg["run"]["mode"]
    if mode not in ("alive", "filing"):
        raise ValueError(f"mode must be alive or filing, got {mode}")

    out = common.stage_dir(cfg, "snapshots")
    common.log(cfg, f"[s1] mode={mode} years={y0}-{y1}")

    df = pd.read_csv(src, encoding="utf-8-sig", usecols=COLUMNS, low_memory=False)
    n_raw = len(df)
    df["year"] = df["year"].astype(int)
    df["Alive_year"] = df["Alive_year"].fillna(0).astype(int)

    master = df[(df["year"] >= y0) & (df["year"] <= y1)].reset_index(drop=True)
    common.log(cfg, f"[s1] source {n_raw:,} rows -> population {len(master):,} rows")

    # Non-zero values here mean downstream stages will break silently.
    checks = {
        "duplicate_id": int(len(master) - master["번호"].nunique()),
        "missing_cpc": int(master["공통특허분류"].isna().sum()),
        "missing_abstract": int(master["요약(원문)"].isna().sum()),
    }
    for k, v in checks.items():
        common.log(cfg, f"[s1]   {k} = {v}")

    rows, summary = [], []
    for y in range(y0, y1 + 1):
        sub = master[master["year"] <= y]
        if mode == "alive":
            sub = sub[(sub["Alive_year"] == 0) | (sub["Alive_year"] > y)]
        rows.append(pd.DataFrame({"번호": sub["번호"].to_numpy(), "snapshot_year": y}))
        summary.append({"year": y, "n": len(sub)})

    membership = pd.concat(rows, ignore_index=True)
    summary = pd.DataFrame(summary)

    # master holds each patent once; membership says which snapshots it belongs to.
    master.to_csv(out / "master.csv", index=False, encoding="utf-8-sig")
    membership.to_csv(out / "membership.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")

    for r in summary.itertuples():
        common.log(cfg, f"[s1]   {r.year}  {r.n:>7,}")

    common.record(cfg, "s1_snapshot", {
        "mode": mode,
        "input": common.file_info(src),
        "rows_in": n_raw,
        "rows_master": len(master),
        "checks": checks,
        "snapshot_sizes": {int(r.year): int(r.n) for r in summary.itertuples()},
    })
    common.log(cfg, f"[s1] written to {out}")
    common.log(cfg)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="s1 yearly snapshots")
    ap.add_argument("--config", default=None)
    ap.add_argument("--mode", default=None, choices=["alive", "filing"])
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    build(common.load_config(args.config, mode=args.mode, tag=args.tag))


if __name__ == "__main__":
    main()
