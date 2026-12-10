# Results

Per-list results behind the write-up. Every comparison is paired: all policies run on the same sampled call lists with the same frozen scorer. A call list is 128 prospects from one prediction day; a budget `b` is lookups per prospect (128 × b paid lookups per list); metrics are computed per list. The comparisons in the write-up can be recomputed from these files with `scripts/retrieval/compare_policies.py` or a few lines of Python.

## Which files are behind which section

| Write-up section | Files |
|---|---|
| 5. Initial test results | `test_day/`, `test_replication/`, `scorer_seeds/` |
| 6. Row counts and the learned policy | `matched_counts/` (`visible_counts_rounds_of_32`, `no_lookup_count_models`) |
| 7. Matched information | `matched_counts/` (hidden and visible counts, rounds of 32 and 8), `policy_variants/` |
| 8. Training the scorer on partial graphs | `scorer_training/` |
| 9.1 Edge wiring and scoring | `graph_audit/` |
| 9.2 Message passing in the value model | `policy_variants/` (`hidden_counts_all_value_models_*`: `sage` and `gat` versus `mlp`) |
| 9.3 Synthetic wiring tests | `synthetic/summary.json`, `synthetic/scorers/`, `synthetic/policies/` |

## Folders

| Folder | Contents |
|---|---|
| `test_day/<dataset>.json` | The initial test: 100 call lists per dataset (lists 0-99). Per list: full-retrieval cost, share of listed entities shared by two or more prospects, AUROC / AP / Precision@13 with zero lookups and with full information, and for every policy one record per budget (`budget`, `cost`, `auroc`, `ap`, `p_at_k`). `prospects` holds each prospect's label and its zero- and full-information scores. Only the learned policies could see row counts here. |
| `test_replication/<dataset>.json` | The same 100 test lists rerun with three value-model seeds and the adapted active-feature-acquisition baselines. Records also hold `plan_s`, the seconds spent choosing lookups. |
| `scorer_seeds/<dataset>.json` | The whole pipeline repeated with scorer seeds 1 and 2 (scorer, value-model training data, value model, test run). |
| `validation_scores/<dataset>.json` | Labels and full-information scores on 20 validation lists (for calibration on validation days). |
| `matched_counts/<dataset>.json` | New test lists 100-199. `hidden_counts_rounds_of_{32,8}`: no policy sees row counts, every pull is legal and an empty pull costs 1. `visible_counts_rounds_of_{32,8}`: every policy sees row counts, and the size heuristics join the baselines. `no_lookup_count_models`: per list, AUROC of the scorer with no lookups (`zero`), logistic regression on row counts (`counts`), counts plus the scorer's logit (`counts_gnn`) and LightGBM on both (`lgbm`). On rel-trial the scorer uses RelBench's configuration. |
| `policy_variants/<dataset>.json` | Test lists 100-199. Every value model with counts hidden (rounds of 8 and 32), the pipeline repeated with scorer seeds 1 and 2, and the per-person policy with counts visible (rounds of 32 and 8). |
| `scorer_training/<dataset>.json` | Test lists 200-299, counts hidden or visible, scorer seeds 0-2. Heuristics choose the lookups and every scorer is scored on the same fetched rows: `<policy>` is the complete-graph scorer, and `<policy>@random_hiding`, `@lookup_views`, `@views_plus_state` (and `@views_plus_state_visible`) are the others. `value_models_with_views_plus_state_scorer`: value models retrained with the views-plus-state scorer, on validation lists 1400-1449, counts hidden or visible, whole tables or pages of ten rows per pull; `<policy>@complete_graph` is the old scorer on the same lookups. |
| `graph_audit/<dataset>.json` | Validation. `graph_free_vs_gnn`: the graph-free LightGBM (`flat`) and the GNN (`gnn`) on the same rows, three seeds, keyed by the share of rows revealed. `rewiring`: the trained GNN with entities shuffled within each prospect (`rwwithin`) or across prospects (`rwnontarget`; `rwall` shuffles every edge type). |
| `synthetic/summary.json` | The synthetic grid varying entity sharing (0%, 18%, 49%) and whether labels depend on row–entity pairing (`w1`) or only on per-prospect means (`w0`). |
| `synthetic/scorers/<db>.json` | GNN versus graph-free scorer per synthetic database and seed, for a GNN trained on complete graphs and one trained with random hiding like the graph-free model. |
| `synthetic/policies/<db>.json` | Learned policies (GraphSAGE, GAT, MLP; three seeds each) and heuristics on validation lists 200-249, counts hidden, rounds of 8; `<policy>@noshare` is the same policy with the shared cache turned off. |
| `tables/*.csv` | Results tables computed from the initial test run. |

The newer folders keep only AUROC to stay small: each policy's record is a list of `[budget, lookups paid, AUROC]`, and each list also has `zero_auroc` and `full_auroc`.

## Policy names

`random`, `case_local`, `uncertainty` (uncertainty-first), `coverage`, `breadth_then_share`, the `_ordered` variants (tables pulled in an order measured on training days), the size heuristics `most_rows_first`, `busiest_first` and `busiest_first_ordered`, and `learned_<model>_<target>_<version>`, where `<model>` is the value model (`sage`, `gat`, `transformer` with message passing; `mlp`, `lgbm`, `knn` without) and `<target>` is `eig` (expected information gain, no labels) or `batch` (realized loss reduction, label-supervised: the DIME-style baseline). `knn` is the ACO-style baseline, and `inst_*` is the per-person policy (an equal budget per prospect). In the version suffix, `v3` marks the initial value models (row counts visible), `v5nosize` the same without row-count inputs, `v5h` value models trained with counts hidden, and `rb` rel-trial with RelBench's scorer configuration; other suffixes mark further seeds and model variants. References that use information a real agent lacks: `oracle_greedy` (labels) and `eig_greedy` (each lookup's result); `_all` scores every candidate instead of 64 sampled ones.

Datasets and tasks come from RelBench: rel-event/user-ignore, rel-stack/user-engagement, rel-trial/study-outcome, rel-avito/user-clicks, rel-hm/user-churn and rel-amazon/user-churn.
