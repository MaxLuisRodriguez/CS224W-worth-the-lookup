# Worth the Lookup

**What records to fetch when the budget is tight: budgeted information retrieval for relational ranking.**

Can an agent learn to rank a list of prospects (generalizable across multiple domains) after retrieving only a fraction of the records stored in a relational database? To test this, I built a shared-cache lookup environment and a graph neural network (GNN) scorer, and tested a learned policy, which estimates the value of candidate information retrievals (lookups), against seven baseline heuristics. Initially, the learned policy made significant headway against the heuristics, beating the best of them on three of six public RelBench tasks at a budget of one lookup per four prospects. Upon further investigation, the gains mainly came down to an unfair "counting" advantage: knowing how many rows a lookup would return, information not available to the original heuristics.

After introducing heuristics with equal access to row-count information, simple deterministic policies were able to match the learned policy on tasks it had won previously. Furthermore, with counts hidden, the list-level learned policy did not reliably beat the strongest heuristic. Overall, learning what information to retrieve for each prospect eked out modest gains on two tasks. Additionally, training the scorer on partial graph views rather than complete ones (resembling the limited information available at retrieval time) improved AUROC on all six RelBench tasks at tight budgets.

- **Write-up:** [*Worth the Lookup? What Records to Fetch When the Budget Is Tight*](https://medium.com/@maxrod/worth-the-lookup-what-records-to-fetch-when-the-budget-is-tight-e8d8d9ba5bfb) (Medium, Stanford CS224W course project, Autumn 2026).
- **Companion Colab:** [Worth the Lookup Colab](https://colab.research.google.com/drive/1k8vrDx6lY5R12pmsUFqr0KIdom1--te4?usp=sharing) walks through the lookup and scoring pipeline end-to-end on one RelBench task, on a CPU.
- **This repository:** all of the code behind the write-up (data pipeline, scorer, lookup environment, heuristics, learned value models, adapted active-feature-acquisition baselines, synthetic databases and the analysis scripts) and the per-list results behind its numbers.

**Disclaimer.** All results here are benchmark results and do not serve as evidence from a production system. All row-count analyses and the further scorer-training study were designed post hoc relative to the initial test results; all use newly sampled lists.

## The task

A list (think "call list") is a batch of 128 rankable prospects scored by a learned model at one prediction time. Each prospect has a binary label that becomes known later; before ranking, an agent can gather information through two actions:

- **Pull:** a pull retrieves all of a single prospect's rows from one table. Additionally, the pull lists all entities those rows reference (the one-hop neighbors of those rows in a relational graph setting), without revealing their contents.
- **Enrich:** an enrich retrieves the information or details stored in a single listed entity, such as an event's time and location, also sharing that enriched entity wherever it shows up in pulls (past or future) across the list.

Each new lookup action costs a single lookup unit. Information that is already in the shared cache (e.g., an entity enriched earlier) is never charged twice: incremental lookups cost zero. A budget of *b* = ¼ lookup per prospect therefore works out to 32 lookup units for a single 128-prospect list. Final rankings are evaluated with AUROC on each list.

I used six public relational prediction tasks from [RelBench](https://relbench.stanford.edu/) to emulate the call-list ranking setting:

| Dataset | Task | Prediction |
|---|---|---|
| rel-event | user-ignore | will a user ignore more than two event invitations in the next seven days? |
| rel-stack | user-engagement | will a user vote, post, or comment in the next three months? |
| rel-trial | study-outcome | will a clinical trial in the next year achieve its primary outcome? |
| rel-avito | user-clicks | will a user interact with (click) two or more advertisements in the next four days? |
| rel-hm | user-churn | will a customer churn, or make no purchase, in the next week? |
| rel-amazon | user-churn | will a customer fail to submit a review in the next three months? |

The small `rel-f1` task (will a driver qualify in the top three of a race in the next month?) is used for development, the quickstart below and the Colab.

## Key findings

Two primary conclusions can be drawn from these experiments.

1. **A lookup policy can learn to count!** The learned lookup policy could beat the best of seven initial heuristics on three tasks because it alone could take advantage of row counts. Once every policy had the same information, with counts visible to all or hidden from all, the list-level policy was unable to consistently beat the best heuristic. That being said, the per-person lookup policy was able to make small gains on the rel-event and rel-trial tasks, learning what to retrieve for each prospect rather than whom to research (though with counts visible, it lost to size heuristics on the other datasets).
2. **Training the prospect scorer on views similar to those seen at run time had the most consistent effect.** Training on lookup-shaped partial graph views improved AUROC on all six tasks at tight budgets.

Overall, a GNN scorer can help when the ranking target depends on row–entity pairings, and a learned policy can find what is worth the lookup when row counts do not already give it away, as shown through the synthetic dataset tests. On the public RelBench tasks, however, within-prospect edge wiring contributes little beyond the information already present in each prospect's records.

## How it works

```mermaid
flowchart LR
    DB["RelBench database<br/>linked tables"] --> G["Heterogeneous temporal graph<br/>rows = nodes, foreign keys = edges"]
    G --> CL["Call list<br/>128 prospects, one prediction day,<br/>neighborhoods sampled once"]
    CL --> ENV["Lookup environment<br/>pull / enrich, shared cache, budget"]
    POL["Retrieval policy<br/>heuristic or learned value model"] --> ENV
    ENV --> SC["GNN scorer<br/>scores prospects from fetched rows"]
    SC --> POL
    SC --> M["Ranking metrics<br/>AUROC per list"]
```

1. **Database to graph.** Every table row becomes a node and every primary-key/foreign-key link becomes an edge, so a relational database becomes one *heterogeneous* graph (several node and edge types). Rows keep their timestamps.
2. **A call list.** 128 prospects to be ranked at one prediction time. Each prospect's two-hop neighborhood (its own rows, then the entities those rows reference) is sampled once, using only rows dated at or before the prediction time.
3. **Lookups.** At the start the agent sees only the prospects themselves. Pulls and enriches reveal rows; a fetched row is visible to every prospect whose sampled neighborhood references it, and fetching it again is free.
4. **Scoring.** After each round of lookups, the GNN scores every prospect using only the rows fetched so far (an unfetched row sends no messages).
5. **Choosing lookups.** A heuristic, or a learned value model that predicts each candidate lookup's expected information gain, picks the next round of lookups.
6. **Comparing policies.** Every policy runs on the same sampled call lists with the same frozen scorer, so differences come from the lookups chosen, not from different data.

### Glossary

| Term | Meaning |
|---|---|
| Prospect | One item on the list to be ranked: a user, a customer, or (on rel-trial) a clinical trial. |
| Row / entity | A row is one database record; an entity is a row that prospects' rows reference (an event, a post, an article), which several prospects can share. |
| Heterogeneous graph | A graph with several node types (one per table) and edge types (one per foreign key and direction). |
| Message passing | Each node updates its vector by combining its neighbors' vectors. Two rounds let information travel two hops. |
| Temporal sampling | Sampling a neighborhood with only rows dated at or before the prediction time, so the model never sees the future (no *leakage*). |
| Shared cache | Every fetched row is visible to every prospect that references it; a repeated lookup costs 0. |
| Budget *b* | Paid lookups per prospect on average: a list of 128 gets 128 × *b* lookups. |
| Visible / hidden counts | Whether a policy knows how many rows a pull would return before paying for it. With hidden counts every pull is legal and an empty pull still costs 1. |
| EIG | Expected information gain: how much a lookup is expected to change the scorer's predictions, Σᵢ KL(Bern(pᵢ after) ‖ Bern(pᵢ)). |
| Frontier | Ranking quality as a function of budget, one curve per policy. |
| AUROC | The probability that a random positive is ranked above a random negative (0.5 = chance). |
| Holm correction | A correction for running many comparisons at once; a win or loss is a difference that stays significant after it. |

## Repository layout

```
.
├── src/wtl/              the Python package (import wtl); see src/wtl/README.md
│   ├── data.py           RelBench tables -> heterogeneous temporal graph; temporal neighbor loader
│   ├── text.py           GloVe embeddings for text columns
│   ├── model.py          the GNN scorer, limited to the rows fetched so far; lookup-state inputs
│   ├── scorers.py        GAT and graph-transformer message-passing layers for the scorer
│   ├── reveal.py         random and lookup-shaped partial views for training the scorer
│   ├── lookup.py         call lists and the lookup environment (pull, enrich, shared cache, cost)
│   ├── policies.py       heuristic retrieval policies, including the size heuristics
│   ├── value.py          the learned lookup value: features, EIG targets, value models, policies
│   ├── flat.py           graph-free per-table, per-hop summaries for the LightGBM scorer
│   ├── synth.py          synthetic databases with controlled sharing and wiring
│   ├── calibration.py    Platt calibration of the scorer
│   ├── metrics.py        AUROC, AP and Precision@K per call list; bootstrap intervals; Holm
│   └── runs.py           rebuild a trained scorer from the settings saved with its weights
├── scripts/              command-line entry points; see scripts/README.md
│   ├── explore/          look at a dataset and its graph
│   ├── scorer/           train and evaluate the scorer; graph-free and LightGBM baselines; rewiring
│   ├── value/            generate value-model training data and train the value models
│   ├── retrieval/        run policies under budgets; count-only baselines; paired comparisons
│   ├── synthetic/        the synthetic sharing x wiring grid
│   ├── analysis/         every results table and figure; the export behind results/
│   └── checks/           end-to-end checks of the environment, the sampler and saved weights
├── tests/                unit tests on a small rel-f1 call list; see tests/README.md
├── results/              per-list results behind the write-up; see results/README.md
├── reports/              project proposal and interim report
└── infra/aws/            optional cloud settings used for the GPU runs
```

New to the code? Read `src/wtl/` in this order: `data.py`, `model.py`, `reveal.py`, `lookup.py`, `policies.py`, `value.py`, `metrics.py`. Every file opens with a plain-language summary, and every script's header explains what it answers, how to run it and how to read its output.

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

`pyg-lib` provides the time-aware neighbor sampler that the whole pipeline depends on. The `[all]` extra adds LightGBM, matplotlib and the data-exploration and test dependencies; `pip install -e .` installs only the core.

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

Run from the repository root:

```bash
python scripts/explore/peek_data.py                  # tables, keys, dates and labels
python scripts/explore/inspect_graph.py              # build the graph, run the scorer once
python scripts/scorer/train_rdl.py                   # train the scorer (20 epochs), save its weights
python scripts/checks/check_lookup.py                # the lookup environment's guarantees
python scripts/retrieval/run_frontier.py --lists 3 --policies random case_local uncertainty coverage --name quickstart
python scripts/retrieval/fig_frontier.py --name quickstart              # frontier figure and table
python -m pytest tests                               # unit tests (about 2 minutes)
```

On a laptop CPU the sequence takes about 13 minutes: about 6 to train the scorer, 3 for the frontier and 2 for the tests. Leave out `--policies` to add `oracle_greedy`, the label-informed reference; it re-scores up to 64 candidate lookups per round, which takes several minutes per list on a CPU.

## Reproducing the six-dataset study

A GPU is recommended (the runs used NVIDIA L4 GPUs); building the `rel-event` graph needs about 40 GB of memory including swap. Each step below is one script; its header gives the exact command lines used.

| Step | Script | Write-up section |
|---|---|---|
| Train the scorer (complete graphs, random hiding, lookup-shaped views, views plus state; three seeds) | `scripts/scorer/train_rdl.py` | 3.1, 8 |
| Generate value-model training data on training days (EIG targets at six pauses per list) | `scripts/value/gen_value_data.py` | 3.4 |
| Train the value models (MLP, GraphSAGE, GAT, transformer, LightGBM, and the ACO-style nearest-neighbour model; EIG or DIME-style targets) | `scripts/value/train_value.py` | 3.4, 3.5 |
| Run every policy on the same call lists at each budget, with counts visible or hidden (`--pulls all`) | `scripts/retrieval/run_frontier.py` | 5–8 |
| No-lookup models that use row counts | `scripts/retrieval/count_baseline.py` | 6, 7 |
| Paired comparisons with bootstrap intervals | `scripts/retrieval/compare_policies.py` | 4–8 |
| Graph-free LightGBM scorer on the same rows | `scripts/scorer/train_flat.py` | 9.1 |
| Rewiring tests on a trained scorer | `scripts/scorer/eval_run.py` | 9.1 |
| Synthetic databases, end to end | `scripts/synthetic/synth_grid.py`, `synth_summary.py` | 9.3 |
| Every table and figure (Holm-corrected), then the export to `results/` | `scripts/analysis/make_report.py`, `export_results.py` | all |

On `rel-event`, the scorer is trained with `--drop_cols users.joinedAt --no_target_time`, because some sign-up dates fall after prediction time. On `rel-trial`, the final comparisons use RelBench's scorer configuration (`--aggr mean --lr 0.0001 --num_neighbors 64 32`).

The code as it stood for the interim report is tagged [`milestone`](https://github.com/MaxLuisRodriguez/CS224W-worth-the-lookup/tree/milestone).

## Results

[`results/`](results/README.md) holds the per-list results behind the write-up's numbers: every policy's AUROC at every budget on every call list, so any paired comparison can be recomputed. Its README maps each write-up section to the files behind it.

## Limitations

- RelBench provides public relational tasks, not real production list-ranking data (e.g., sales or call-list data). The importance of activity counts may not transfer to a different CRM or prediction objective.
- Stronger relational scorers, such as RelGNN and the Relational Graph Transformer, have the potential to change the policy comparisons reported here.
- The lookup policies operate greedily. Longer-horizon acquisition strategies remain untested.
- Lists from the same date can contain overlapping prospects, so bootstrap intervals over lists may be too narrow.
- The DIME-style and ACO-style baselines are adaptations designed for this environment, not exact reproductions of the published methods.

## Citation

```bibtex
@misc{rodriguez2026worththelookup,
  title        = {Worth the Lookup? What Records to Fetch When the Budget Is Tight},
  author       = {Rodriguez, Max},
  year         = {2026},
  howpublished = {Stanford CS224W course project},
  url          = {https://github.com/MaxLuisRodriguez/CS224W-worth-the-lookup}
}
```

## Acknowledgments

Built on [RelBench](https://relbench.stanford.edu/), [PyTorch Geometric](https://pyg.org/) and [PyTorch Frame](https://pytorch-frame.readthedocs.io/); the scorer follows RelBench's baseline GNN design. Developed as a project for Stanford CS224W, Machine Learning with Graphs.
