"""Batched what-if scoring (CallList.scores_many) must give the same numbers as one forward pass per lookup.

scores_many stacks several copies of the call list's graph side by side and runs them in one call. That is
only correct if the copies cannot influence each other, which this test checks for every scorer kind.
"""
import pytest
import torch

from wtl.data import build_graph, column_stypes, load
from wtl.lookup import CallList, sample_call_list
from wtl.model import RDLModel
from wtl.policies import all_actions


@pytest.fixture(scope="module")
def graph():
    """The rel-f1 graph and one 16-prospect validation call list."""
    dataset, task, db = load("rel-f1", "driver-top3")
    data, col_stats = build_graph(db, "rel-f1", task, column_stypes(db, "rel-f1"))
    batch, _, _ = sample_call_list(data, task, "val", size=16, seed=0)
    return data, col_stats, batch, task.entity_table


@pytest.mark.parametrize("scorer", ["sage", "gat", "transformer"])
@pytest.mark.parametrize("done_first", [0, 6, 40])
def test_scores_many_matches_one_at_a_time(graph, scorer, done_first):
    data, col_stats, batch, entity = graph
    torch.manual_seed(0)
    model = RDLModel(data, col_stats, scorer=scorer, target_time=False).eval()
    cl = CallList(batch, entity)
    # Make some lookups first, so the what-ifs include enriches (which need pulled rows) as well as pulls.
    # With 0, whole tables have nothing revealed yet (an edge case for the row trimming in score_many).
    for _ in range(done_first):
        acts = all_actions(cl)
        if not acts:
            break
        cl.apply(*acts[0])
    actions = [a for a, _ in all_actions(cl)][:20]
    assert len(actions) >= 5
    one_by_one = torch.stack([cl.scores(model, extra=a) for a in actions])
    # chunk=7 makes the last chunk smaller than the others, to test that case too.
    batched = cl.scores_many(model, actions, chunk=7)
    assert torch.allclose(batched, one_by_one, atol=1e-5)
    assert cl.scores_many(model, []).shape == (0, cl.n)


@pytest.mark.parametrize("scorer", ["sage", "gat"])
def test_scores_and_embed_match_the_plain_forward_pass(graph, scorer):
    """CallList.scores and state_features use the trimmed path; check it against model(...) itself."""
    data, col_stats, batch, entity = graph
    torch.manual_seed(0)
    model = RDLModel(data, col_stats, scorer=scorer, target_time=False).eval()
    cl = CallList(batch, entity)
    for step in range(30):
        if step % 10 == 0:
            m = cl.masks()
            with torch.no_grad():
                plain = torch.sigmoid(model(batch, entity, revealed=m, hide="drop"))
                h = model.embed(batch, entity, revealed=m, hide="drop")
            assert torch.allclose(cl.scores(model), plain, atol=1e-5)
            assert torch.allclose(model.score_many(batch, entity, [m], embed=True)[0], h, atol=1e-5)
        acts = all_actions(cl)
        if not acts:
            break
        cl.apply(*acts[len(acts) // 2])
