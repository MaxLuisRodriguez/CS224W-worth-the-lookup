"""The synthetic grid (wtl.synth) must set sharing as intended, keep RelBench's time contract, and load through
the same code path as RelBench datasets."""
import numpy as np
import pandas as pd
import pytest

import wtl.synth as synth


def _list_sharing(tables, labels, size=64, seed=0):
    """Share of the events listed by a validation call list that two or more of its prospects attended."""
    att = tables["attendance"]
    rng = np.random.default_rng(seed)
    users = rng.choice(labels["val"]["user_id"].to_numpy(), size, replace=False)
    a = att[att["user_id"].isin(users) & (att["time"] <= synth.VAL)]
    per_event = a.groupby("event_id")["user_id"].nunique()
    return float((per_event >= 2).mean())


def test_names():
    assert synth.parse("synth-smid-w1") == ("mid", "1")
    for bad in ("rel-event", "synth-mid-w1", "synth-sbig-w0", "synth-snone-w2"):
        with pytest.raises(ValueError):
            synth.parse(bad)


def test_sharing_increases_and_times_are_ns():
    shares = []
    for s in ("none", "mid", "high"):
        tables, labels = synth.generate(s, "1", n_users=600)
        shares.append(_list_sharing(tables, labels))
        # RelBench converts times assuming nanoseconds: every time column must be datetime64[ns].
        assert tables["events"]["time"].dtype == "datetime64[ns]"
        assert tables["attendance"]["time"].dtype == "datetime64[ns]"
        for df in labels.values():
            assert df["timestamp"].dtype == "datetime64[ns]"
        # Every event a user attended was created before the attendance (so the sampler can reach it).
        ev_time = tables["events"]["time"].to_numpy()[tables["attendance"]["event_id"].to_numpy()]
        assert (ev_time <= tables["attendance"]["time"].to_numpy()).all()
        # Timed tables are in time order, so cutting at a date keeps a prefix and the keys stay 0..n-1.
        for t in ("events", "attendance"):
            assert tables[t]["time"].is_monotonic_increasing
        # Primary keys are 0..n-1 in row order (RelBench's key contract).
        for t, pk in (("users", "user_id"), ("events", "event_id"), ("attendance", "att_id")):
            assert (tables[t][pk].to_numpy() == np.arange(len(tables[t]))).all()
    assert shares[0] == 0.0 and shares[0] < shares[1] < shares[2]


def test_cells_share_users_and_rows():
    """Only the event assignment and the label weights differ between cells."""
    a, la = synth.generate("none", "0", n_users=400)
    b, lb = synth.generate("high", "1", n_users=400)
    pd.testing.assert_frame_equal(a["users"], b["users"])
    assert np.array_equal(np.sort(a["attendance"]["time"].to_numpy()), np.sort(b["attendance"]["time"].to_numpy()))
    for split in ("train", "val", "test"):
        assert la[split][["timestamp", "user_id"]].equals(lb[split][["timestamp", "user_id"]])
        assert 0.1 < la[split]["label"].mean() < 0.4


def test_loads_like_relbench(tmp_path, monkeypatch):
    """wtl.data.load reaches a synthetic cell through ensure_dataset, and RelBench reads it as a dataset."""
    from wtl import data
    monkeypatch.setattr(synth, "ensure_dataset", lambda name: synth.write(name, tmp_path, n_users=400))
    dataset, task, db = data.load("synth-smid-w0", synth.TASK)
    assert set(db.table_dict) == {"users", "events", "attendance"}
    assert task.entity_table == "users" and task.target_col == "label"
    val = task.get_table("val").df
    assert val[task.time_col].nunique() == 1 and len(val) >= 128      # one-day call lists are possible
    # Nothing after the test cutoff is in the database.
    assert db.table_dict["attendance"].df["time"].max() <= synth.TEST
