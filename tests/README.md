# Tests

Run all eleven with `python -m pytest tests` from the repository root. They use the small `rel-f1` dataset (downloaded on first use) and an untrained scorer, because the properties they check do not depend on training.

| File | What it guarantees |
|---|---|
| [`test_metrics.py`](test_metrics.py) | Precision@K is 1 for a perfect ranking and 0 for the worst one. |
| [`test_no_leakage.py`](test_no_leakage.py) | No sampled row is dated after the prediction time of the target it was sampled for, so the model cannot see the future. |
| [`test_lookup.py`](test_lookup.py) | The lookup environment's three rules: fetching everything reproduces the full model's scores; a lookup already in the cache is free; an entity can be fetched only after a pulled row lists it. |
| [`test_policies.py`](test_policies.py) | Every policy spends exactly its budget and proposes only legal lookups (one test per policy). |
| [`conftest.py`](conftest.py) | Shared setup: one 16-person `rel-f1` call list and an untrained scorer, built once per test file. |

`scripts/checks/` runs the same kinds of checks at full size on any dataset.
