# -*- coding: utf-8 -*-
"""s0 - Determine, for every patent, the year its rights ended.

The output column Alive_year is 0 when the rights were still in force at the
time the legal events were collected, and otherwise the year in which they
ended. Every later stage reads it: s1 keeps a patent in the snapshot for year y
when Alive_year is 0 or greater than y.

How the year is decided
    Patents whose final status is Alive or Pending have not lost their rights,
    so they are assigned 0 without consulting the legal events. For every other
    status the legal events are retrieved from Google Patents and searched for
    the codes that mark the end of a right,

        FP    lapsed for failure to pay a maintenance fee
        LAPS  lapse for failure to pay maintenance fees
        STCB  status information, application discontinuation
        STCH  status information, patent discontinuation
        STPP  status information, application and granting procedure

    Each such event carries a date, and its description sometimes carries an
    explicit effective date as an eight-digit string. The effective date is
    preferred when present. Where several events exist the latest year is used.

    A patent whose events yield no usable year keeps Alive_year 0, so the
    resulting population is conservative with respect to the loss of rights.
    This is the case described in the manuscript for abandoned applications
    whose discontinuation year could not be resolved.

Two things this stage cannot do on its own
    Retrieval depends on googlepatentscraper reaching Google Patents, so the
    result is not bit-identical across runs; patents that fail to retrieve are
    written to <out>_unresolved.csv. In the published analysis those were
    filled in by hand and read back with --manual-fill. Supply the same file to
    reproduce that step; without it those patents keep Alive_year 0.

    python src/s0_legal.py --input data/patents.xlsx --out data/alive_year.csv
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

ID_COL = "번호"
STATUS_COL = "최종 상태"
ACTIVE_STATUSES = ("Alive", "Pending")
EXPIRY_CODES = ("FP", "LAPS", "STCB", "STCH", "STPP")
EIGHT_DIGITS = re.compile(r"\b\d{8}\b")


# --------------------------------------------------------------------------
# retrieval
# --------------------------------------------------------------------------

def fetch_legal_events(patent_id: str) -> list | str:
    """Legal events for one patent, or the string 'None' when unavailable."""
    from googlepatentscraper.document import Document  # optional dependency

    try:
        return list(Document(patent_id).data["legal_events"])
    except Exception:
        return "None"


def fetch_expiration_year(patent_id: str) -> int:
    """Fallback used when the codes above yield nothing. Looks for an event
    whose title mentions expiration and takes its year."""
    from googlepatentscraper.document import Document

    try:
        for event in Document(patent_id).data["events"]:
            if "expiration" in str(event.get("title", "")):
                return int(str(event["time"])[:4])
    except Exception:
        pass
    return 0


# --------------------------------------------------------------------------
# parsing
# --------------------------------------------------------------------------

def expiry_events(events) -> tuple[list, list]:
    """(years from the event dates, years from explicit effective dates)."""
    if isinstance(events, str):
        try:
            events = ast.literal_eval(events)
        except (ValueError, SyntaxError):
            return [], []
    if not isinstance(events, (list, tuple)):
        return [], []

    code_years, effective_years = [], []
    for event in events:
        if not isinstance(event, dict) or event.get("code") not in EXPIRY_CODES:
            continue
        date = str(event.get("date", ""))[:4]
        if date.isdigit():
            code_years.append(int(date))
        content = event.get("content")
        if isinstance(content, (list, tuple)) and content:
            text = str(content[0].get("text", "")) if isinstance(content[0], dict) else ""
            found = EIGHT_DIGITS.search(text)
            if found:
                effective_years.append(int(found.group()[:4]))
    return sorted(set(code_years)), effective_years


def alive_year(events) -> int:
    """The year the rights ended, or 0 when the events do not establish one.

    An explicit effective date wins over the date carried by the event itself.
    Where the events span three or more distinct years only an effective date
    is trusted, which is why some abandoned applications keep 0.
    """
    code_years, effective_years = expiry_events(events)
    if len(code_years) == 1:
        return effective_years[0] if effective_years else code_years[0]
    if len(code_years) == 2:
        return max(effective_years) if effective_years else max(code_years)
    if len(code_years) == 0:
        return 0
    return max(effective_years) if effective_years else 0


def final_code(events) -> str:
    """The code of the last expiry event, kept for inspection."""
    if isinstance(events, str):
        try:
            events = ast.literal_eval(events)
        except (ValueError, SyntaxError):
            return "None"
    if not isinstance(events, (list, tuple)):
        return "None"
    codes = [e.get("code") for e in events
             if isinstance(e, dict) and e.get("code") in EXPIRY_CODES]
    return codes[-1] if codes else "None"


# --------------------------------------------------------------------------
def run(source: Path, out: Path, manual_fill: Path | None = None,
        events_cache: Path | None = None) -> pd.DataFrame:
    read = pd.read_excel if source.suffix.lower() in (".xlsx", ".xls") else pd.read_csv
    db = read(source)
    if STATUS_COL not in db.columns:
        raise SystemExit(f"{source} has no '{STATUS_COL}' column")

    active = db[db[STATUS_COL].isin(ACTIVE_STATUSES)].copy()
    rest = db[~db[STATUS_COL].isin(ACTIVE_STATUSES)].copy()
    print(f"[s0] {len(db):,} patents: {len(active):,} alive or pending, "
          f"{len(rest):,} to resolve from legal events")

    if events_cache and events_cache.exists():
        cache = pd.read_csv(events_cache, encoding="utf-8-sig")
        rest = rest.merge(cache[[ID_COL, "legal_events"]], on=ID_COL, how="left")
        rest["legal_events"] = rest["legal_events"].fillna("None")
        print(f"[s0] legal events read from {events_cache}")
    else:
        from tqdm import tqdm
        tqdm.pandas(desc="[s0] legal events")
        rest["legal_events"] = rest[ID_COL].progress_apply(fetch_legal_events)
        if events_cache:
            rest[[ID_COL, "legal_events"]].to_csv(events_cache, index=False,
                                                  encoding="utf-8-sig")

    rest["Alive_year"] = rest["legal_events"].apply(alive_year)
    rest["final_code"] = rest["legal_events"].apply(final_code)

    # Second pass for the ones still at 0, mirroring the published procedure.
    still_zero = rest["Alive_year"] == 0
    if still_zero.any() and not events_cache:
        from tqdm import tqdm
        rest.loc[still_zero, "Alive_year"] = [
            fetch_expiration_year(p)
            for p in tqdm(rest.loc[still_zero, ID_COL], desc="[s0] expiration events")
        ]

    unresolved = rest[rest["legal_events"].astype(str) == "None"]
    if len(unresolved):
        path = out.with_name(out.stem + "_unresolved.csv")
        unresolved[[ID_COL, STATUS_COL]].to_csv(path, index=False, encoding="utf-8-sig")
        print(f"[s0] {len(unresolved):,} patents returned no events -> {path}")

    if manual_fill and manual_fill.exists():
        fill = (pd.read_excel(manual_fill) if manual_fill.suffix.lower() in (".xlsx", ".xls")
                else pd.read_csv(manual_fill, encoding="utf-8-sig"))
        fill = fill[[ID_COL, "Alive_year"]].dropna()
        mapping = dict(zip(fill[ID_COL], fill["Alive_year"].astype(int)))
        hit = rest[ID_COL].isin(mapping)
        rest.loc[hit, "Alive_year"] = rest.loc[hit, ID_COL].map(mapping)
        print(f"[s0] {int(hit.sum()):,} years supplied by {manual_fill}")

    active["Alive_year"] = 0
    active["final_code"] = "None"

    keep = [c for c in db.columns] + ["Alive_year", "final_code"]
    result = (pd.concat([rest.drop(columns=["legal_events"]), active])
              .sort_index())[keep]
    result["Alive_year"] = result["Alive_year"].fillna(0).astype(int)

    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False, encoding="utf-8-sig")
    ended = int(((result["Alive_year"] > 0)).sum())
    print(f"[s0] {ended:,} patents have a recorded end year; "
          f"{len(result) - ended:,} carry 0")
    print(f"[s0] written to {out}")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="s0 legal status to Alive_year")
    ap.add_argument("--input", required=True, type=Path,
                    help="patent table with a '최종 상태' column")
    ap.add_argument("--out", required=True, type=Path,
                    help="destination csv, the input s1 reads")
    ap.add_argument("--manual-fill", type=Path, default=None,
                    help="csv/xlsx of 번호,Alive_year filled in by hand")
    ap.add_argument("--events-cache", type=Path, default=None,
                    help="reuse retrieved legal events instead of scraping again")
    args = ap.parse_args()
    run(args.input, args.out, args.manual_fill, args.events_cache)


if __name__ == "__main__":
    main()
