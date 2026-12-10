# Tests

Run them all with `python -m pytest tests` from the repository root (about 2 minutes on a CPU). They use the small `rel-f1` dataset (downloaded on first use) and an untrained scorer, because the properties they check do not depend on training.

| File | What it guarantees |
|---|---|
| [`test_metrics.py`](test_metrics.py) | The call-list metrics do what they claim (Precision@K is 1 for a perfect ranking and 0 for the worst one). |
| [`test_no_leakage.py`](test_no_leakage.py) | No sampled row is dated after the prediction time of the target it was sampled for, so the model cannot see the future. |
| [`test_lookup.py`](test_lookup.py) | The lookup environment's three rules: fetching everything reproduces the full model's scores; a lookup already in the cache is free; an entity can be fetched only after a pulled row lists it. |
| [`test_policies.py`](test_policies.py) | Every policy spends exactly its budget and proposes only legal lookups. |
| [`test_scores_many.py`](test_scores_many.py) | Batched what-if scoring gives the same numbers as one forward pass per candidate lookup. |
| [`test_costs_afa.py`](test_costs_afa.py) | Lookup prices, the per-person policy and planning-time records. |
| [`test_addendum_c.py`](test_addendum_c.py) | The cutoff-first heuristic and the value model's feature ablation. |
| [`test_addendum_d.py`](test_addendum_d.py) | The size heuristics, and the hidden-counts setting where nothing about unfetched rows is known. |
| [`test_addendum_e.py`](test_addendum_e.py) | Rewiring within a prospect changes only which entity is paired with which row, never whose entity it is. |
| [`test_addendum_g.py`](test_addendum_g.py) | A scorer that knows what has not been looked up, and pulls that return one page of rows at a time. |
| [`test_calibration.py`](test_calibration.py) | Platt calibration recovers a known map, keeps the ranking, and plugs into the information-gain target. |
| [`test_flat.py`](test_flat.py) | The graph-free features see exactly the rows the GNN can see: nothing hidden, nothing extra. |
| [`test_structure_ablations.py`](test_structure_ablations.py) | The graph-structure ablations remove exactly the structure they claim to, and nothing by default. |
| [`test_synth.py`](test_synth.py) | The synthetic databases set sharing as intended, keep RelBench's time rules, and load like RelBench datasets. |
| [`test_unshare.py`](test_unshare.py) | The no-sharing control removes sharing between prospects and changes nothing else. |
| [`conftest.py`](conftest.py) | Shared setup: one 16-prospect `rel-f1` call list and an untrained scorer, built once per test file. |

`scripts/checks/` runs the same kinds of checks at full size on any dataset.
