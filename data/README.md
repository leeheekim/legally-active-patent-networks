# Input data

The patent corpus is licensed from Wisdomain and cannot be redistributed, so no
patent records are included here. This note describes what the pipeline expects
so the input can be rebuilt from an equivalent source.

## Rebuilding the corpus

The manuscript reports the search query as a table of keywords and CPC codes,
combined as `(keyword) OR (CPC)` and restricted to applications filed between
2013 and 2022. Any patent database that returns the fields below can stand in.

## What `s1` reads

`config.yaml` points `data.source` at a single table. Stage `s1` uses these
columns and ignores the rest.

| Column | Meaning | Used by |
|---|---|---|
| `번호` | publication number, the join key throughout | every stage |
| `출원일` | filing date | s1 |
| `year` | filing year, derived from `출원일` | s1, s6 |
| `공통특허분류` | CPC codes, separated by `\|` | s2, clustering input |
| `요약(원문)` | abstract | s2, keyword extraction |
| `대표 청구항` | representative claim | s2, grid search only |
| `출원인대표명` | assignee names, separated by `\|` | s5, firm layer |
| `출원인국가` | assignee countries, separated by `\|` | s5, country layer |
| `최종 상태` | legal status: Alive, Pending, Abandoned, Expired, Rejected, Reissued, Terminated, Withdrawn | s0 |
| `Alive_year` | year the rights ended, 0 if still in force | s0 output, s1 filter |
| `final_code` | code of the last expiry event, kept for inspection | s0 output |

Only the first entry is taken where a field holds several values separated by
`|`, which is how a patent is assigned to one firm and one country.

## `Alive_year`

`s0_legal.py` produces the last two columns from the legal status and the legal
events. Patents whose status is Alive or Pending are assigned 0 without
consulting the events. For the rest, the events are searched for the codes that
mark the end of a right and the year is taken from the latest of them, with an
explicit effective date preferred where the description carries one.

Where the events establish no year the patent keeps 0 and therefore counts as
still in force, which makes the resulting population conservative with respect
to the loss of rights. Retrieval also fails for some patents; those are written
to a separate file and were filled in by hand for the published analysis.

## Cluster labels

`labels_paper/` holds the cluster labels used in the paper so that `s3` does not
have to call the language model again. Delete it to regenerate them.
