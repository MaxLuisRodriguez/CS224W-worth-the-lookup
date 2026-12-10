# Scripts

Command-line entry points, grouped by stage. Run every script from the repository root (`python scripts/<folder>/<script>.py`); each one defaults to the small `rel-f1` dataset and takes `--dataset` and `--task` for any other RelBench task. Every script's header says what question it answers, what it reads and writes, and how to read its output.

Outputs go to `outputs/<dataset>/<task>/`: a trained scorer is saved as `<run>.pt` (weights) next to `<run>.json` (its settings and metrics), and later scripts load it by its run name, for example `rdl_full_drop_ep20_seed0`.

## `explore/`: look at the data

| Script | What it answers |
|---|---|
| [`peek_data.py`](explore/peek_data.py) | Which tables, keys, dates and labels does a dataset contain? |
| [`dataset_card.py`](explore/dataset_card.py) | A Markdown summary of a dataset and task, read from RelBench's manifests without downloading the data. |
| [`sharing_stats.py`](explore/sharing_stats.py) | Do prospects on one call list reference the same entities? (The premise for planning lookups jointly.) |
| [`inspect_graph.py`](explore/inspect_graph.py) | What does the graph look like, and does the pipeline run from data to scores? Builds and caches the graph. |
| [`summarize_datasets.py`](explore/summarize_datasets.py) | One row per dataset: the zero-to-full gap, how much prospects share, and which policies recover the gap. |

## `scorer/`: train and evaluate the GNN scorer

| Script | What it answers |
|---|---|
| [`train_rdl.py`](scorer/train_rdl.py) | Trains the scorer on complete graphs (`--train_reveal full`), random hiding (`random`) or lookup-shaped views (`pulls`, with `--aware hidden` for views plus state), then reports ranking quality as a growing share of rows is hidden. |
| [`summarize_runs.py`](scorer/summarize_runs.py) | Mean and spread over seeds for every training setup. |
| [`baseline_lightgbm.py`](scorer/baseline_lightgbm.py) | How well does a gradient-boosted tree model rank prospects from their own row alone (zero lookups, no graph)? |
| [`train_flat.py`](scorer/train_flat.py) | Graph-free LightGBM scorer on per-table, per-hop summaries of the same rows the GNN sees, compared with the GNN list by list. |
| [`eval_run.py`](scorer/eval_run.py) | Does a trained GNN rely on the wiring? Rewires a prospect's entities within the prospect or across prospects at test time. |
| [`fit_calibration.py`](scorer/fit_calibration.py) | Platt calibration of a trained scorer on validation lists, with the calibration error before and after. |

## `value/`: learn the value of a lookup

| Script | What it answers |
|---|---|
| [`gen_value_data.py`](value/gen_value_data.py) | Training data: partly researched lists from training days, with up to 96 candidate lookups scored at each of six pauses. |
| [`train_value.py`](value/train_value.py) | Trains the value models (MLP, GraphSAGE, GAT, transformer, LightGBM, nearest-neighbour) and checks how well each ranks held-out candidates. |
| [`diagnose_value_data.py`](value/diagnose_value_data.py) | Is there a learnable signal in the value data? Compares simple label-free rules with the true values. |
| [`summarize_value_models.py`](value/summarize_value_models.py) | One table of every trained value model's validation results. |

## `retrieval/`: policies under a budget

| Script | What it answers |
|---|---|
| [`run_frontier.py`](retrieval/run_frontier.py) | For each policy, how good is the ranking after each budget? Every policy runs on the same sampled call lists; `--value_models` adds learned policies, `--pulls all` hides row counts. |
| [`fig_frontier.py`](retrieval/fig_frontier.py) | The frontier figure (ranking quality against budget, with 95% bootstrap intervals) and its table. |
| [`compare_policies.py`](retrieval/compare_policies.py) | Paired policy comparisons from a frontier file, budget by budget, with bootstrap intervals over lists. |
| [`count_baseline.py`](retrieval/count_baseline.py) | What can be ranked with no lookups at all if row counts are known for free? |
| [`merge_frontiers.py`](retrieval/merge_frontiers.py) | Joins frontier files written in parts into one file, keeping the paired design. |
| [`table_value.py`](retrieval/table_value.py) | Which tables are worth looking up: the gain from fetching one table for everyone, per lookup spent. Also gives the table order for the ordered heuristics. |
| [`sharing_splits.py`](retrieval/sharing_splits.py) | Does the advantage of planning for the whole list grow on lists whose prospects share more entities? |

## `synthetic/`: databases with controlled sharing and wiring

| Script | What it answers |
|---|---|
| [`synth_grid.py`](synthetic/synth_grid.py) | Runs the whole pipeline (scorer, graph-free scorer, value models, frontier) on the six synthetic databases. |
| [`synth_summary.py`](synthetic/synth_summary.py) | When does graph structure help the scorer and the policy? Paired differences over lists for every database. |

## `analysis/`: tables, figures and the public results

| Script | What it does |
|---|---|
| [`make_report.py`](analysis/make_report.py) | Builds every results table and figure from the files in `outputs/`, with bootstrap intervals and Holm correction. |
| [`export_results.py`](analysis/export_results.py) | Writes the compact per-list files in [`results/`](../results/README.md). |

## `checks/`: confirm each part behaves as intended

| Script | What it checks |
|---|---|
| [`check_env.py`](checks/check_env.py) | The Python build, the CPU/GPU stack and the libraries. Run it first on a new machine. |
| [`check_reveal.py`](checks/check_reveal.py) | Hiding rows: copies of a shared row are hidden or revealed together, and revealing everything reproduces the full model. |
| [`check_call_list.py`](checks/check_call_list.py) | One call list as a graph: rows per hop, how much prospects share, and the time of one forward pass. |
| [`check_leakage.py`](checks/check_leakage.py) | No sampled neighbor is dated after its target's prediction time, on any dataset. |
| [`check_checkpoint.py`](checks/check_checkpoint.py) | Saved weights reload and score the validation set like the run that saved them. |
| [`check_lookup.py`](checks/check_lookup.py) | The lookup environment's guarantees: zero lookups, full retrieval, free cache hits, and no enrich before the pull that lists it. |

A typical order: `checks/check_env.py`, `explore/peek_data.py`, `scorer/train_rdl.py`, `checks/check_lookup.py`, `retrieval/run_frontier.py`, `retrieval/fig_frontier.py`. For the learned policies, continue with `value/gen_value_data.py`, `value/train_value.py`, then `retrieval/run_frontier.py --value_models ...`.
