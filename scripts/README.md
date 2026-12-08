# Scripts

Command-line entry points, grouped by stage. Run every script from the repository root (`python scripts/<folder>/<script>.py`); each one defaults to the small `rel-f1` dataset and takes `--dataset` and `--task` for any other RelBench task. Every script's header says what question it answers, what it reads and writes, and how to read its output.

Outputs go to `outputs/<dataset>/<task>/`: a trained scorer is saved as `<run>.pt` (weights) next to `<run>.json` (its settings and metrics), and later scripts load it by its run name, for example `rdl_full_drop_ep20_seed0`.

## `explore/`: look at the data

| Script | What it answers |
|---|---|
| [`peek_data.py`](explore/peek_data.py) | Which tables, keys, dates and labels does a dataset contain? |
| [`dataset_card.py`](explore/dataset_card.py) | A Markdown summary of a dataset and task, read from RelBench's manifests without downloading the data. |
| [`sharing_stats.py`](explore/sharing_stats.py) | Do people on one call list touch the same entities? (The premise for planning lookups jointly.) |
| [`inspect_graph.py`](explore/inspect_graph.py) | What does the graph look like, and does the pipeline run from data to scores? Builds and caches the graph. |

## `scorer/`: train and evaluate the GNN scorer

| Script | What it answers |
|---|---|
| [`train_rdl.py`](scorer/train_rdl.py) | Trains the scorer on complete graphs (`--train_reveal full`) or random partial views (`random`), then reports ranking quality as a growing share of rows is hidden. |
| [`summarize_runs.py`](scorer/summarize_runs.py) | Mean and spread over seeds for every training setup. |
| [`baseline_lightgbm.py`](scorer/baseline_lightgbm.py) | How well does a gradient-boosted tree model rank people from their own row alone (zero lookups, no graph)? |

## `retrieval/`: policies under a budget

| Script | What it answers |
|---|---|
| [`run_frontier.py`](retrieval/run_frontier.py) | For each policy, how good is the ranking after each budget? Every policy runs on the same sampled call lists. |
| [`fig_frontier.py`](retrieval/fig_frontier.py) | The frontier figure (ranking quality against budget, with 95% bootstrap intervals) and its table. |
| [`table_value.py`](retrieval/table_value.py) | Which tables are worth looking up: the gain from fetching one table for everyone, per lookup spent. |
| [`sharing_splits.py`](retrieval/sharing_splits.py) | Does the advantage of planning for the whole list grow on lists whose people share more entities? |

## `checks/`: confirm each part behaves as intended

| Script | What it checks |
|---|---|
| [`check_env.py`](checks/check_env.py) | The Python build, the CPU/GPU stack and the libraries. Run it first on a new machine. |
| [`check_reveal.py`](checks/check_reveal.py) | Hiding rows: copies of a shared row are hidden or revealed together, and revealing everything reproduces the full model. |
| [`check_call_list.py`](checks/check_call_list.py) | One call list as a graph: rows per hop, how much people share, and the time of one forward pass. |
| [`check_leakage.py`](checks/check_leakage.py) | No sampled neighbor is dated after its target's prediction time, on any dataset. |
| [`check_checkpoint.py`](checks/check_checkpoint.py) | Saved weights reload and score the validation set like the run that saved them. |
| [`check_lookup.py`](checks/check_lookup.py) | The lookup environment's guarantees: zero lookups, full retrieval, free cache hits, and no enrich before the pull that lists it. |

A typical order: `checks/check_env.py`, `explore/peek_data.py`, `scorer/train_rdl.py`, `checks/check_lookup.py`, `retrieval/run_frontier.py`, `retrieval/fig_frontier.py`.
