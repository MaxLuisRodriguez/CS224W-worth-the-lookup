# Worth the Lookup

**Budgeted relational retrieval for ranking: which database lookups should an agent make before a graph neural network ranks a list?**

An agent must rank a list of people (for example, a sales call list) after retrieving only a fraction of the records about them in a relational database. Records can be shared: if several people attended the same event, one lookup of that event informs all of them. This repository contains the pipeline used to study the problem on public [RelBench](https://relbench.stanford.edu/) databases:

- a graph neural network (GNN) **scorer** that ranks people from whatever records have been retrieved so far;
- a **lookup environment** with a shared cache, where every lookup has a cost and a budget limits the total;
- **retrieval policies** that decide which lookup to make next, and the experiments that compare them under equal budgets.

Write-up: *Worth the Lookup? What a Learned Retrieval Policy Learned to Count* (blog post, Stanford CS224W, Fall 2026). A companion Colab notebook runs the full method on one RelBench task.

## Key findings

These are benchmark results on six RelBench tasks, not evidence from a production system.

1. **A learned retrieval policy can exploit an information mismatch.** In the first test, a learned policy beat the best of seven heuristics on three of six tasks at a budget of one-quarter lookup per person. It alone could see how many rows each lookup would return. Once every method received the same information, simple size-based heuristics matched it where it had won.
2. **List-level learned acquisition did not reliably beat matched baselines,** whether row counts were hidden from every method or shown to every method. Learning what to retrieve for each person, with an equal budget per person, produced modest gains on two tasks.
3. **Training the scorer on partial views had the most consistent effect.** Training on graphs shaped like the information available at retrieval time improved AUROC over complete-graph training on all six tasks at tight budgets.
4. **The graph helps when the label depends on how rows connect to entities,** as synthetic tests show. On the public RelBench tasks, within-person edge wiring adds little beyond the information already in each person's records.

## How it works

```mermaid
flowchart LR
    DB["RelBench database<br/>linked tables"] --> G["Heterogeneous temporal graph<br/>rows = nodes, foreign keys = edges"]
    G --> CL["Call list<br/>128 people, one prediction day,<br/>neighborhoods sampled once"]
    CL --> ENV["Lookup environment<br/>pull / enrich, shared cache, budget"]
    POL["Retrieval policy<br/>chooses the next lookups"] --> ENV
    ENV --> SC["GNN scorer<br/>scores people from fetched rows"]
    SC --> POL
    SC --> M["Ranking metrics<br/>AUROC, AP, Precision@K"]
```

1. **Database to graph.** Every table row becomes a node and every foreign key becomes an edge, so a relational database becomes one *heterogeneous* graph (several node and edge types). Rows keep their timestamps.
2. **A call list.** 128 people to be ranked at one prediction time. Each person's two-hop neighborhood (their own rows, then the entities those rows point to) is sampled once, using only rows dated at or before the prediction time.
3. **Lookups.** At the start the agent sees only the people themselves. A *pull* fetches one person's rows from one table and reveals which entities those rows mention. An *enrich* fetches one mentioned entity. A fetched row is visible to every person connected to it, and fetching it again is free.
4. **Scoring.** After each round of lookups, the GNN scores every person using only the rows fetched so far. The list is ranked by score and compared with the true outcomes.
5. **Comparing policies.** Every policy runs on the same sampled call lists with the same frozen scorer, so differences come from the lookups chosen, not from different data.

### Glossary

| Term | Meaning |
|---|---|
| Relational database | Several tables linked by keys, for example `users`, `events` and `event_attendees`. |
| Heterogeneous graph | A graph with several node types (one per table) and edge types (one per foreign key and direction). |
| Message passing | Each node updates its vector by combining its neighbors' vectors. Two rounds let information travel two hops. |
| GraphSAGE | A message-passing layer that combines a node's own vector with an aggregate (here, the sum) of its neighbors' vectors. |
| Temporal sampling | Sampling a neighborhood with only rows dated at or before the prediction time, so the model never sees the future (no *leakage*). |
| Prospect | A person (or entity) on the list to be ranked. |
| Pull / enrich | The two lookup types: a person's own rows in one table (hop 1), or one entity those rows mention (hop 2). |
| Shared cache | Every fetched row is visible to every connected prospect; a repeated lookup costs 0. |
| Budget *b* | Paid lookups per prospect on average: a list of 128 gets 128 × *b* lookups. |
| Frontier | Ranking quality as a function of budget, one curve per policy. |
| AUROC | The probability that a random positive is ranked above a random negative (0.5 = chance). |
| AP / Precision@K | Average precision over the ranking / the share of positives among the top K (K = 10% of the list). |
| Bootstrap interval | A confidence interval obtained by resampling call lists with replacement. |

## Repository layout

```
.
├── src/wtl/            the Python package (import wtl); see src/wtl/README.md
│   ├── data.py         RelBench tables -> heterogeneous temporal graph; temporal neighbor loader
│   ├── text.py         GloVe embeddings for text columns
│   ├── model.py        the GNN scorer, which can be limited to the rows fetched so far
│   ├── reveal.py       random partial views of a sampled graph
│   ├── lookup.py       call lists and the lookup environment (pull, enrich, shared cache, cost)
│   ├── policies.py     retrieval policies
│   ├── metrics.py      AUROC, AP and Precision@K per call list; bootstrap intervals
│   └── runs.py         rebuild a trained scorer from the settings saved with its weights
├── scripts/            command-line entry points; see scripts/README.md
│   ├── explore/        look at a dataset and its graph
│   ├── scorer/         train and evaluate the scorer; LightGBM baseline
│   ├── retrieval/      run policies under budgets; figures and tables
│   └── checks/         end-to-end checks of the environment, the sampler and saved weights
├── tests/              unit tests on a small rel-f1 call list; see tests/README.md
├── results/            curated per-list results from the six-dataset test runs; see results/README.md
├── reports/            project proposal and interim report
└── infra/aws/          optional cloud settings used for the GPU runs
```

New to the code? Read `src/wtl/` in this order: `data.py`, `model.py`, `reveal.py`, `lookup.py`, `policies.py`, `metrics.py`. Every file opens with a plain-language summary, and every script's header explains what it answers, how to run it and how to read its output.

## Installation

Python 3.10 or later. Install PyTorch first, then the matching `pyg-lib` wheel, then this package. The commands below use the CPU build; for a GPU, replace `cpu` with your CUDA version (for example `cu126`) in both URLs.

```bash
python -m venv .venv
source .venv/bin/activate                  # Windows: .venv\Scripts\activate
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
pip install pyg-lib -f https://data.pyg.org/whl/torch-2.9.0+cpu.html
pip install -e ".[all]"
python scripts/checks/check_env.py         # "pyg-lib loaded: True" is the line that matters
```

`pyg-lib` provides the time-aware neighbor sampler that the whole pipeline depends on. The `[all]` extra adds the baseline, plotting, data-exploration and test dependencies; `pip install -e .` installs only the core.

Tested with Python 3.12.13 and:

| Package | Version | Package | Version |
|---|---|---|---|
| torch | 2.9.1 | relbench | 3.0.2 |
| torch-geometric | 2.8.1 | sentence-transformers | 5.7.0 |
| pyg-lib | 0.7.0 | lightgbm | 4.7.0 |
| pytorch-frame | 0.3.0 | scikit-learn | 1.9.1 |
| numpy | 2.5.4 | pandas | 3.0.6 |
| matplotlib | 3.11.2 | pytest | 9.1.1 |

Datasets download automatically from RelBench on first use (no account needed). Built graphs are cached under `~/.cache/wtl`; experiment outputs go to `outputs/`.

## Quickstart (CPU, rel-f1)

`rel-f1` (Formula 1; predict whether a driver qualifies in the top three of a race in the next month) is small enough for a laptop. Run from the repository root:

```bash
python scripts/explore/peek_data.py                  # tables, keys, dates and labels
python scripts/explore/inspect_graph.py              # build the graph, run the scorer once
python scripts/scorer/train_rdl.py                   # train the scorer (20 epochs), save its weights
python scripts/checks/check_lookup.py                # the lookup environment's guarantees
python scripts/retrieval/run_frontier.py --lists 3 --policies random case_local uncertainty coverage --name quickstart
python scripts/retrieval/fig_frontier.py --name quickstart              # frontier figure and table
python -m pytest tests                               # 11 unit tests
```

On a laptop CPU the sequence takes about 11 minutes: about 6 to train the scorer and 3 for the frontier. Leave out `--policies` to add `oracle_greedy`, the label-informed reference; it re-scores up to 64 candidate lookups per round, which takes several minutes per list on a CPU.

## Reproducing the rel-event experiments

These commands reproduce the scorer and heuristic-policy experiments of the interim report ([`reports/milestone/`](reports/milestone/milestone.pdf)) on `rel-event` (predict whether a user will ignore more than two event invitations in the next week). A GPU is recommended (the runs used one NVIDIA L4), and building the `rel-event` graph needs about 40 GB of memory including swap. `--drop_cols users.joinedAt --no_target_time` keep the model from seeing a user's join date, which for some users falls after the prediction time.

```bash
D="--dataset rel-event --task user-ignore"

# Train the scorer on complete graphs and on random partial views, three seeds each
for seed in 0 1 2; do for regime in full random; do
  python scripts/scorer/train_rdl.py $D --train_reveal $regime --seed $seed --drop_cols users.joinedAt --no_target_time
done; done
python scripts/scorer/summarize_runs.py $D
python scripts/scorer/baseline_lightgbm.py $D --drop_cols joinedAt

# Budget frontiers: every policy on the same 100 call lists, budgets up to 16 lookups per person
python scripts/retrieval/run_frontier.py $D --run rdl_full_drop_ep20_seed0 --lists 100 --budgets 0.25 0.5 1 2 4 8 16 --name lists100
python scripts/retrieval/fig_frontier.py $D --name lists100 --metric auroc
python scripts/retrieval/fig_frontier.py $D --name lists100 --metric p_at_k

# The same with the scorer trained on random partial views; the value of each table; sharing splits
python scripts/retrieval/run_frontier.py $D --run rdl_random_drop_ep20_seed0 --lists 30 --policies random case_local uncertainty coverage --name random_trained
python scripts/retrieval/table_value.py $D --run rdl_full_drop_ep20_seed0 --lists 30
python scripts/retrieval/sharing_splits.py $D --name lists100

# Checks on the full-size dataset
python scripts/checks/check_leakage.py $D
python scripts/checks/check_lookup.py $D
```

The code as it stood for the interim report is tagged [`milestone`](https://github.com/MaxLuisRodriguez/CS224W-fraud-detection-machine-learning-with-graphs/tree/milestone).

## What is and is not in this repository

**Included:** the data pipeline, the scorer with partial views, the lookup environment, five policies (random; case-local, which researches each person on its own; uncertainty-first; coverage, which prefers lookups that inform many people; and a label-informed reference that is not deployable), the budget experiments, checks and tests, and the curated per-list results in [`results/`](results/README.md).

**Not included:** the extended research code behind the six-dataset study: the learned value models (MLP, GraphSAGE, GAT, transformer, LightGBM and nearest-neighbour), the remaining heuristics (breadth-then-share, ordered variants and size rules), baselines adapted from active feature acquisition, the synthetic-database generator and the Holm-corrected tests. The companion Colab implements compact versions of the GraphSAGE and MLP value models, the heuristics (including the size rules) and the graph audit, and runs them on `rel-f1`.

The files in [`results/`](results/README.md) come from the first six-dataset test run and its replications. Later analyses in the write-up (giving every method the same row-count information, and training the scorer on lookup-shaped views) changed the conclusions drawn from that run; see the write-up for the corrected comparisons.

## Citation

```bibtex
@misc{rodriguez2026worththelookup,
  title        = {Worth the Lookup? What a Learned Retrieval Policy Learned to Count},
  author       = {Rodriguez, Max},
  year         = {2026},
  howpublished = {Stanford CS224W course project},
  url          = {https://github.com/MaxLuisRodriguez/CS224W-fraud-detection-machine-learning-with-graphs}
}
```

## Acknowledgments

Built on [RelBench](https://relbench.stanford.edu/) and [PyTorch Geometric](https://pyg.org/); the scorer follows RelBench's baseline GNN design. Developed as a project for Stanford CS224W, Machine Learning with Graphs.
