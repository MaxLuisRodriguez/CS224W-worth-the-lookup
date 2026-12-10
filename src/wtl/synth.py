"""Synthetic relational data with controlled entity sharing and wiring signal (a controlled study).

Why this exists:
    On RelBench, graph structure helps the scorer on some tasks and not others, and graph-aware policies add
    little. To show WHEN structure should matter, this module generates small rel-event-like databases where two
    things are set by hand:
      SHARING  how many prospects on a call list point to the same entity. With sharing, one enrichment informs
               several prospects at once, which is what list-level (graph-aware) lookup policies can exploit.
      WIRING   whether the label depends on WHICH entity hangs under WHICH row. A per-(table, hop) summary
               (wtl.flat.FlatEncoder: counts and means) keeps the rows' contents but not their pairing, so it
               can recover a label built from means but not one built from pairings; message passing can.

Schema (rel-event-like):
    users       user_id, x1 (signal), x2 (noise), segment (noise)            no time column
    events      event_id, time, q (latent quality: signal), size, category (noise)
    attendance  att_id, user_id -> users, event_id -> events, time, rsvp ("yes"/"no"), dwell (noise)
A user's attendance rows are its own (hop-1) rows; the events they point to are hop-2 entities. On a call list,
pull(user, attendance) reveals the rows and lists the events; enrich(events, e) reveals q_e for every prospect
that attended e.

Label of user u at prediction time t (rows dated at or before t only), y ~ Bernoulli(sigmoid(logit)) with
    logit = a * x1_u + b * z(mean_q_u) + c * z(wiring_u) + bias
    mean_q_u   = mean of q_e over u's attended events
    wiring_u   = mean over u's attendance rows of s * q_e, with s = +1 for rsvp "yes" and -1 for "no"
(z = standardized over all task rows; bias sets about 25% positives). rsvp is independent of q, so
mean(s * q) is not a function of mean(s) and mean(q): only the pairing reveals it.

Grid (dataset names):
    synth-s<none|mid|high>-w<0|1>
    sharing none: every attendance row has its own event (no two prospects share an entity);
            mid:  5,000 events over the year (about 20% of a list's listed events shared);
            high: 1,500 events (about half shared).
    wiring  0: (a, b, c) = (1.0, 1.8, 0.0)   the label depends on means only
            1: (a, b, c) = (1.0, 1.0, 1.5)   most of the lookup signal is in the pairing
    The two settings carry about the same lookup-dependent variance (1.8^2 = 3.24 vs 1.0 + 1.5^2 = 3.25).
Users join at staggered dates (so histories range from none to a year, as user tenure does on RelBench).
Users, attendance times and the label noise draws are the same in every cell (seed 0); only the event
assignment (sharing) and the label weights (wiring) differ.

The dataset is written as a RelBench 3 folder (manifest.yaml, db/*.parquet, tasks/user-label/*) under
~/.cache/wtl/synth/<name>, the first time wtl.data.load asks for it (ensure_dataset).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.home() / ".cache" / "wtl" / "synth"
TASK = "user-label"
VERSION = 3                                   # bump to regenerate every cell after a change to the generator

SHARING = {"none": None, "mid": 5000, "high": 1500}
WIRING = {"0": (1.0, 1.8, 0.0), "1": (1.0, 1.0, 1.5)}

N_USERS = 3000
RATE = 20.0                                   # attendances per user per year (Poisson)
JOIN_BEFORE = 180                             # users join between 180 days before START and the test date
START = pd.Timestamp("2021-01-01")
VAL = pd.Timestamp("2021-11-01")
TEST = pd.Timestamp("2021-12-01")
TRAIN_TIMES = pd.date_range("2021-03-01", "2021-10-18", freq="14D")   # 18 training prediction times
POSITIVE_RATE = 0.25


def parse(name: str):
    """'synth-smid-w1' -> ('mid', '1'). Raises ValueError for other names."""
    parts = name.split("-")
    if len(parts) != 3 or parts[0] != "synth" or not parts[1].startswith("s") or not parts[2].startswith("w"):
        raise ValueError(f"not a synthetic dataset name: {name!r}")
    s, w = parts[1][1:], parts[2][1:]
    if s not in SHARING or w not in WIRING:
        raise ValueError(f"unknown synthetic cell {name!r}: sharing in {list(SHARING)}, wiring in {list(WIRING)}")
    return s, w


def generate(sharing: str, wiring: str, n_users: int = N_USERS, seed: int = 0):
    """Build the three tables and the task tables for one grid cell.

    Returns:
        tables: {"users": df, "events": df, "attendance": df}
        labels: {"train": df, "val": df, "test": df}, columns timestamp, user_id, label
    """
    rng = np.random.default_rng(seed)
    days = (TEST - START).days + 30
    # Users: one signal column, two noise columns.
    users = pd.DataFrame({"user_id": np.arange(n_users), "x1": rng.normal(size=n_users),
                          "x2": rng.normal(size=n_users),
                          "segment": rng.choice(["a", "b", "c"], size=n_users)})
    # Users join at staggered dates (half a year before START up to the test date), so at any prediction time
    # some have a long history, some a short one and some none yet; the scorer is trained on every history
    # length (as on RelBench, where users differ in tenure). Attendance: Poisson count over the user's active
    # span, times uniform over it (same in every cell).
    join = rng.uniform(-JOIN_BEFORE, (TEST - START).days, size=n_users)        # days after START
    first = np.maximum(join, 0.0)
    span = days - first
    n_att = rng.poisson(RATE * span / 365.0)
    att_user = np.repeat(np.arange(n_users), n_att)
    att_time = START + pd.to_timedelta(first[att_user] + rng.uniform(0, 1, size=len(att_user)) * span[att_user],
                                       unit="D")
    rsvp = rng.random(len(att_user)) < 0.5
    dwell = rng.normal(size=len(att_user))
    lead = rng.uniform(0.5, 10.0, size=len(att_user))          # days between an event's creation and the RSVP
    label_u = rng.random(size=(len(TRAIN_TIMES) + 2, n_users))  # label noise draws (same in every cell)

    # Events: separate stream so the cells share everything above.
    erng = np.random.default_rng(seed + 1000 + list(SHARING).index(sharing))
    if SHARING[sharing] is None:
        # One event per attendance row, created `lead` days before it. Events are stored in time order (ids by
        # creation time), so cutting the database at a date keeps the ids 0..n-1, as RelBench requires.
        n_events = len(att_user)
        ev_time = att_time - pd.to_timedelta(lead, unit="D")
        order = np.argsort(ev_time.values, kind="stable")
        ev_time = ev_time[order]
        att_event = np.empty(n_events, dtype=np.int64)
        att_event[order] = np.arange(n_events)
    else:
        n_events = SHARING[sharing]
        ev_time = START - pd.Timedelta(days=10) + pd.to_timedelta(
            np.sort(erng.uniform(0, days + 10, size=n_events)), unit="D")
        # Each RSVP goes to an event created 0.5-10 days earlier, uniformly among those (the nearest earlier
        # event if none falls in the window).
        ev_ns = ev_time.values.astype("datetime64[ns]").astype(np.int64)
        t_ns = att_time.values.astype("datetime64[ns]").astype(np.int64)
        day = 86400 * 10**9
        lo = np.searchsorted(ev_ns, t_ns - 10 * day, side="left")
        hi = np.searchsorted(ev_ns, t_ns - day // 2, side="right")
        hi = np.maximum(hi, 1)
        lo = np.minimum(lo, hi - 1)
        att_event = lo + np.floor(erng.random(len(t_ns)) * (hi - lo)).astype(int)
    q = erng.normal(size=n_events)
    events = pd.DataFrame({"event_id": np.arange(n_events), "time": pd.DatetimeIndex(ev_time).astype("datetime64[ns]"),
                           "q": q, "size": erng.lognormal(3.0, 0.5, size=n_events),
                           "category": erng.choice(["music", "sport", "tech", "food", "art"], size=n_events)})
    attendance = pd.DataFrame({"user_id": att_user, "event_id": att_event,
                               "time": pd.DatetimeIndex(att_time).astype("datetime64[ns]"),
                               "rsvp": np.where(rsvp, "yes", "no"), "dwell": dwell})
    attendance = attendance.sort_values("time", kind="stable").reset_index(drop=True)
    attendance.insert(0, "att_id", np.arange(len(attendance)))

    # Labels at every prediction time, from rows dated at or before it.
    a, b, c = WIRING[wiring]
    s = np.where(attendance["rsvp"].to_numpy() == "yes", 1.0, -1.0)
    qa = q[attendance["event_id"].to_numpy()]
    t_att = attendance["time"].to_numpy()
    uid = attendance["user_id"].to_numpy()
    times = list(TRAIN_TIMES) + [VAL, TEST]
    rows = []
    for k, t in enumerate(times):
        m = t_att <= np.datetime64(t)
        cnt = np.bincount(uid[m], minlength=n_users)
        sum_q = np.bincount(uid[m], weights=qa[m], minlength=n_users)
        sum_sq = np.bincount(uid[m], weights=(s * qa)[m], minlength=n_users)
        # Every user who has joined by t; with no rows yet, mean_q and wiring are 0 (their population mean).
        ok = join <= (t - START).days
        u = np.flatnonzero(ok)
        den = np.maximum(cnt[ok], 1)
        rows.append(pd.DataFrame({"timestamp": t, "user_id": u, "mean_q": sum_q[ok] / den,
                                  "wiring": sum_sq[ok] / den, "k": k, "noise": label_u[k, u]}))
    lab = pd.concat(rows, ignore_index=True)
    z = lambda v: (v - v.mean()) / v.std()
    logit = a * users["x1"].to_numpy()[lab["user_id"]] + b * z(lab["mean_q"]) + c * z(lab["wiring"])
    # Bias: about POSITIVE_RATE positives overall (bisection on the mean probability).
    lo_b, hi_b = -10.0, 10.0
    for _ in range(60):
        mid = 0.5 * (lo_b + hi_b)
        if (1 / (1 + np.exp(-(logit + mid)))).mean() > POSITIVE_RATE:
            hi_b = mid
        else:
            lo_b = mid
    p = 1 / (1 + np.exp(-(logit + 0.5 * (lo_b + hi_b))))
    lab["label"] = (lab["noise"].to_numpy() < p).astype("int64")
    # RelBench converts times to Unix seconds assuming nanosecond precision, so every time column must be ns.
    lab["timestamp"] = pd.to_datetime(lab["timestamp"]).astype("datetime64[ns]")
    keep = ["timestamp", "user_id", "label"]
    labels = {"train": lab[lab["timestamp"] < VAL][keep].reset_index(drop=True),
              "val": lab[lab["timestamp"] == VAL][keep].reset_index(drop=True),
              "test": lab[lab["timestamp"] == TEST][keep].reset_index(drop=True)}
    return {"users": users, "events": events, "attendance": attendance}, labels


def write(name: str, root: Path = ROOT, n_users: int = N_USERS) -> Path:
    """Generate one cell and write it as a RelBench 3 dataset folder. Returns the folder."""
    from relbench.manifest import DatasetManifest, TableSpec, TaskManifest
    sharing, wiring = parse(name)
    tables, labels = generate(sharing, wiring, n_users=n_users)
    out = Path(root) / name
    (out / "db").mkdir(parents=True, exist_ok=True)
    for t, df in tables.items():
        df.to_parquet(out / "db" / f"{t}.parquet", index=False)
    DatasetManifest(
        name=name, val_timestamp=str(VAL.date()), test_timestamp=str(TEST.date()),
        description=f"Synthetic rel-event-like data (wtl.synth v{VERSION}): sharing={sharing}, wiring={wiring}.",
        tables={"users": TableSpec(pkey="user_id", time_col=None, fkeys={}),
                "events": TableSpec(pkey="event_id", time_col="time", fkeys={}),
                "attendance": TableSpec(pkey="att_id", time_col="time",
                                        fkeys={"user_id": "users", "event_id": "events"})},
    ).save(out / "manifest.yaml")
    tdir = out / "tasks" / TASK
    tdir.mkdir(parents=True, exist_ok=True)
    TaskManifest(name=TASK, kind="external", task_type="binary_classification",
                 description="Synthetic label from the user's row, its events' quality and the rsvp-event pairing.",
                 entity_table="users", entity_col="user_id", target_col="label", time_col="timestamp",
                 timedelta="14 days").save(tdir / "manifest.yaml")
    for split, df in labels.items():
        df.to_parquet(tdir / f"{split}.parquet", index=False)
    (out / f"VERSION_{VERSION}").write_text(f"n_users={n_users}\n")
    return out


def ensure_dataset(name: str, root: Path = ROOT) -> Path:
    """The dataset folder for a synthetic cell, generating it first if it is missing or out of date."""
    out = Path(root) / name
    if not (out / f"VERSION_{VERSION}").exists():
        parse(name)                                        # only ever touch synth-* caches
        import shutil
        # A regenerated cell must not reuse column types or tensors cached for an older version.
        shutil.rmtree(Path.home() / ".cache" / "wtl" / name, ignore_errors=True)
        write(name, root)
    return out
