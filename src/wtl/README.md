# `wtl`: the package

The package turns a RelBench database into a graph, scores prospects on a call list with a GNN, and simulates an agent that pays for lookups. Read the modules in this order; each one only uses the modules above it.

| Order | Module | What it provides | Key names |
|---|---|---|---|
| 1 | [`data.py`](data.py) | Loads a RelBench dataset and task, guesses each column's type, and builds one heterogeneous temporal graph (rows become nodes, foreign keys become edges in both directions). Also builds the time-aware mini-batch loader used for training. | `load`, `column_stypes`, `drop_columns`, `build_graph`, `make_loader` |
| 2 | [`text.py`](text.py) | Turns text columns into numbers by averaging GloVe word vectors. `data.py` calls it while it builds the graph. | `GloveTextEmbedding` |
| 3 | [`model.py`](model.py) | The scorer. Each table has its own row encoder; a time encoder adds each row's age; two rounds of heterogeneous GraphSAGE mix in neighbors; a linear head gives one logit per prospect. Given a `revealed` mask it uses only the rows fetched so far (`hide="drop"` removes the rest; `hide="mask"` keeps them as learned placeholders). | `RDLModel` |
| 4 | [`reveal.py`](reveal.py) | Partial views for training the scorer: random hiding (each distinct row revealed with probability *p*, every copy of a shared row getting the same answer) and lookup-shaped views (simulated pulls that reveal a prospect's newest rows, then some of the entities those rows list). | `random_reveal`, `pulls_reveal` |
| 5 | [`lookup.py`](lookup.py) | Samples one call list into one subgraph, then simulates lookups on it. `CallList` keeps the shared cache, the cost and each prospect's spend; `apply` performs a pull or an enrich and returns its cost (1 if anything new was fetched, else 0); `scores` re-scores the list from what is fetched. `pulls="all"` hides row counts (every pull is legal; an empty pull still costs 1). | `sample_call_list`, `find_hops`, `CallList`, `fetch_all` |
| 6 | [`policies.py`](policies.py) | Heuristics that propose the next *k* lookups: `random`, `case_local` (the least-researched prospect takes its next lookup), `uncertainty` (prospects scored closest to 0.5 first), `coverage` (lookups that inform the most prospects), `breadth_then_share`, the ordered variants, the size heuristics `most_rows_first` and `busiest_first`, and `oracle_greedy` (a reference that uses the labels and is not deployable). | `POLICIES`, `all_actions` |
| 7 | [`value.py`](value.py) | The learned lookup value: label-free features of the list and of every legal lookup, the information-gain target Σᵢ KL(Bern(pᵢ after) ‖ Bern(pᵢ)), the value models (`ValueNet`: MLP, GraphSAGE, GAT or transformer message passing over the bipartite prospect–lookup graph), and the list-level and per-person policies built on them. | `state_features`, `targets`, `ValueNet`, `learned_policy`, `per_instance_policy`, `load_value_policy` |
| 8 | [`metrics.py`](metrics.py) | Ranking quality on one call list (AUROC, average precision, Precision@K), bootstrap intervals over lists and Holm correction. | `list_metrics`, `call_list_metrics`, `bootstrap_ci`, `bootstrap_p`, `holm` |
| 9 | [`runs.py`](runs.py) | Rebuilds a trained scorer and its graph from the settings saved next to its weights, so later experiments never repeat those settings by hand. | `load_run` |

Modules used by the follow-up analyses:

| Module | What it provides | Key names |
|---|---|---|
| [`scorers.py`](scorers.py) | GAT and graph-transformer layers as drop-in replacements for the scorer's GraphSAGE layers. | `HeteroAttentionGNN` |
| [`flat.py`](flat.py) | The graph-free scorer: the rows a GNN would see, summarized per table and hop (counts, means, category counts, mean age) without saying which row links to which entity, for LightGBM. | `FlatEncoder`, `FlatScorer` |
| [`synth.py`](synth.py) | Synthetic rel-event-like databases where entity sharing and whether the label depends on row–entity pairing are set by hand; they load through the same code path as RelBench datasets. | `generate`, `ensure_dataset` |
| [`calibration.py`](calibration.py) | Platt calibration of the scorer's probabilities and the expected calibration error. | `Platt`, `ece` |

## How the pieces fit in one experiment

Run from the repository root after `python scripts/scorer/train_rdl.py` has saved a scorer:

```python
import numpy as np
import torch

from wtl.lookup import CallList, sample_call_list
from wtl.policies import POLICIES
from wtl.runs import load_run

task, data, model = load_run("rel-f1", "driver-top3", "rdl_full_drop_ep20_seed0", device="cpu")
batch, rows, one_day = sample_call_list(data, task, "val", size=128, seed=0)  # one list, one subgraph
cl = CallList(batch, task.entity_table)                                     # nothing fetched yet
rng = np.random.default_rng(0)
with torch.no_grad():
    print("zero lookups:", cl.metrics(model))
    for action, prospect in POLICIES["coverage"](cl, 32, model, rng):       # one round of 32 lookups
        cl.apply(action, prospect)                                          # costs 1, or 0 on a cache hit
    print(f"after {cl.cost} paid lookups:", cl.metrics(model))
```

`scripts/retrieval/run_frontier.py` repeats this loop for every policy and budget; read it next.
