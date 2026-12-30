"""
Federated-unlearning baselines against certified recovery at wave level.

    python experiments/unlearning_baselines.py [--quick] [--seeds N] [--only b1,b2] [--out DIR]

b1  retraining, early-stopped retraining, incremental certified recovery (full, entangled
    and random-selected retained clients), FedEraser, FedRecover, FedRecovery, SIFU-lite
    and plain update subtraction, on synthetic-linear, har-linear, har-mlp and nbaiot-mlp.
b2  Athena-style backdoor verification of the unlearning outcome (har-mlp and nbaiot-mlp).
    The federation is rebuilt without canaries, with a client-specific trigger planted
    on every client before training. The retrain model never saw the wave and is passed
    as the reference for the implant test.

--quick runs 2 seeds on synthetic data only (b1 on synthetic-linear, b2 on synthetic-mlp,
so that the script can be checked without the real datasets).

Statuses. Baseline statuses are single audits: ``status_single`` is one certificate
audit at alpha=0.05 with no gates. ICR's own sequential status (alpha split over blocks,
utility check inside the loop) is kept in ``status_seq`` and is None for other rows.
Every row also carries the same gates, so methods can be compared on one footing:
``power_ok`` (the pre-unlearning audit of the original model on the wave is REVOKED,
computed once per seed) and ``utility_ok`` (validation accuracy >= original validation
accuracy - 0.03). ``gated`` = ISSUED single audit & power_ok & utility_ok.

Seed offsets. The two reference retrainings use offsets 1 and 2. Early-stopped retraining
uses 4 and SIFU-lite uses 3, so no retraining baseline shares draws with a reference.

Gaps are measured against the reference retrainings: ``gap_ref2`` for every method (the
retrain row has gap_ref1 = NaN, as it is 0 by construction).
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import copy
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import unlearning_real as ur
from unlearning_experiments import pmap, save
from unlearning_review import cfg_for, split_eval, reveal_bytes, cert_status
from fortress_fl.unlearning import (UnlearnRequest, UnlearnableFL, LinearModel, MLPModel,
                                    incremental_certified_recovery, early_stopped_retrain,
                                    device_energy_j, participation_counts, data,
                                    federaser, fedrecover, fedrecovery, sifu_lite,
                                    plant_triggers, athena_verify)
from fortress_fl.unlearning import verification as V

MAX_DROP = 0.03


# ---------------------------------------------------------------------------
# b1: baseline comparison
# ---------------------------------------------------------------------------
def b1_job(args):
    ds, mod, seed = args
    cfg = cfg_for(ds, mod)
    fl, clients, test, man, wave, _, model = ur.build(cfg, seed)
    byid = {c["id"]: c for c in clients}
    val, te = split_eval(test)
    req = UnlearnRequest("client", client=wave[0], clients=wave)

    # two independent retrainings: the reference and the noise floor of retraining
    f1 = copy.deepcopy(fl)
    o1 = f1.unlearn(req, "retrain", seed_offset=1)
    ref1 = o1["theta"]
    ref2 = copy.deepcopy(fl).unlearn(req, "retrain", seed_offset=2)["theta"]
    realX = np.vstack([byid[w]["X"][:-cfg["m"]] for w in wave])
    realy = np.concatenate([byid[w]["y"][:-cfg["m"]] for w in wave])
    lref = V.per_sample_loss(ref1, realX, realy, model).mean()
    base_val = V.accuracy(fl.theta, val, model)
    # pre-unlearning audit of the original model on the wave: once per seed, shared by rows
    power_ok = bool(cert_status(fl.theta, man, wave, cfg, seed, model) == "REVOKED")

    # (name, theta, cost, participation, sequential status for ICR or None)
    runs = [("retrain", ref1, o1["cost"], participation_counts(f1, 0), None)]
    e = early_stopped_retrain(fl, wave, val, seed_offset=4)
    runs.append(("retrain_early", e["theta"], e["cost"], e["participation"], None))
    for name, q, sel in [("icr", 1.0, "entangle"), ("icr_q0.25", 0.25, "entangle"),
                         ("icr_q0.25_random", 0.25, "random")]:
        r = incremental_certified_recovery(fl, wave, man, eps=cfg["eps"], alpha=0.05, q=q,
                                           val=val, reveal_source="seeded", seed=seed,
                                           commit=False, selector=sel)
        runs.append((name, r["theta"], r["cost"], r["participation"], r["status"]))
    for name, o in [("federaser", federaser(fl, wave)),
                    ("fedrecover", fedrecover(fl, wave)),
                    ("fedrecovery", fedrecovery(fl, wave, seed=seed)),
                    ("sifu_lite", sifu_lite(fl, wave, seed=seed, seed_offset=3))]:
        runs.append((name, o["theta"], o["cost"], o["participation"], None))
    o = copy.deepcopy(fl).unlearn(req, "subtract")
    runs.append(("subtract", o["theta"], o["cost"], {}, None))

    rb = reveal_bytes(man, wave)
    rows = []
    for name, theta, cost, part, seq in runs:
        status_single = cert_status(theta, man, wave, cfg, seed, model)
        acc_val = V.accuracy(theta, val, model)
        utility_ok = bool(acc_val >= base_val - MAX_DROP)
        dev = device_energy_j(fl, part) if part else {}
        rows.append(dict(seed=seed, ds=ds, model=mod, method=name,
                         status_single=status_single, status_seq=seq,
                         power_ok=power_ok, utility_ok=utility_ok,
                         gated=bool(status_single == "ISSUED" and power_ok and utility_ok),
                         acc_val=acc_val, acc=V.accuracy(theta, te, model),
                         rounds=cost["rounds"],
                         bytes=cost["bytes"], flops=cost["flops"],
                         energy_mj=cost["energy_j"] * 1e3,
                         worst_dev_mj=1e3 * max(dev.values()) if dev else 0.0,
                         client_rounds=sum(part.values()), reveal_bytes=rb,
                         gap_ref1=np.nan if name == "retrain" else V.param_gap(theta, ref1, ref2),
                         gap_ref2=V.param_gap(theta, ref2, ref1),
                         loss_ratio=float(V.per_sample_loss(theta, realX, realy, model).mean()
                                          / (lref + 1e-12))))
    return rows


def b1(seeds, out, quick):
    settings = [("synthetic", "linear")] if quick else \
        [("synthetic", "linear"), ("har", "linear"), ("har", "mlp"), ("nbaiot", "mlp")]
    jobs = [(ds, m, s) for ds, m in settings for s in seeds]
    return save(sum(pmap(b1_job, jobs), []), out, "b1_compare")


def summarize_b1(df: pd.DataFrame) -> pd.DataFrame:
    """Per-method means over seeds. Gaps use gap_ref2 for every method."""
    df = df.copy()
    df["issued_single"] = df["status_single"] == "ISSUED"
    df["issued_seq"] = df["status_seq"].map(
        lambda s: np.nan if pd.isna(s) else float(s == "ISSUED"))
    df["gated"] = df["gated"].astype(float)
    g = df.groupby("method", sort=False)
    return pd.DataFrame({"n": g.size(), "acc": g["acc"].mean(),
                         "gap_ref2": g["gap_ref2"].mean(),
                         "issued_single": g["issued_single"].mean(),
                         "issued_seq": g["issued_seq"].mean(),
                         "power_ok": g["power_ok"].mean(), "utility_ok": g["utility_ok"].mean(),
                         "gated": g["gated"].mean(), "rounds": g["rounds"].mean(),
                         "energy_mj": g["energy_mj"].mean()})


# ---------------------------------------------------------------------------
# b2: Athena-style verification of the baselines
# ---------------------------------------------------------------------------
def plain_federation(ds, cfg, seed):
    """Same partitions as ``unlearning_real.build``, without canaries."""
    if ds == "har":
        return data.har_federation(data.fetch_har(ur.HAR_DIR), n_real=cfg["n_real"], seed=seed)
    if ds == "nbaiot":
        return data.nbaiot_federation(ur.NB_PATH, n_real=cfg["n_real"], seed=seed)
    return data.build_federation("synthetic", n_clients=60, n_per_client=12, dim=1024,
                                 alpha=1.0, seed=seed)


def b2_job(args):
    ds, mod, seed = args
    cfg = cfg_for(ds, mod)
    clients, test, info = plain_federation(ds, cfg, seed)
    dim = info["dim"]
    triggers = plant_triggers(clients, seed=seed)
    model = MLPModel(dim, cfg["hidden"]) if mod == "mlp" else LinearModel(dim)
    fl = UnlearnableFL(clients, dim, model=model, lr=cfg["lr"], participation=cfg["p"],
                       sigma_dp=cfg["sigma"], seed=seed)
    fl.train(cfg["T"])
    wave = [c["id"] for c in clients if not c["byzantine"]][:cfg["W"]]
    wave_tr = {c: triggers[c] for c in wave}
    req = UnlearnRequest("client", client=wave[0], clients=wave)

    zero = {"bytes": 0.0, "flops": 0.0, "energy_j": 0.0, "rounds": 0}
    # the retrain never saw the wave: its model is the reference for the implant test
    rt = copy.deepcopy(fl).unlearn(req, "retrain")
    ref = rt["theta"]
    runs = [("none", fl.theta, zero), ("retrain", ref, rt["cost"])]
    for name, o in [("subtract+10", copy.deepcopy(fl).unlearn(req, "subtract_recover",
                                                              recover_rounds=10)),
                    ("federaser", federaser(fl, wave)),
                    ("fedrecovery", fedrecovery(fl, wave, seed=seed))]:
        runs.append((name, o["theta"], o["cost"]))
    rows = []
    for name, theta, cost in runs:
        # The test has power only where the trigger is implanted (frac_implanted > 0 and
        # q_before well above the reference rate). Without an implant, 'deleted' reflects
        # trigger flips on near-chance rates and must not be read as deletion evidence.
        v = athena_verify(theta, fl.theta, model, test, wave_tr, alpha=0.05,
                          reference_theta=ref)
        p = v["pooled"]
        rows.append(dict(seed=seed, ds=ds, model=mod, method=name, n_wave=len(wave),
                         deleted=v["deleted"], max_p=v["max_p"],
                         n_implanted=v["n_implanted"],
                         frac_implanted=v["n_implanted"] / len(wave),
                         implant_rule=v["implant_rule"],
                         p_pooled=p["p_value"], deleted_pooled=p["deleted"],
                         q_before_pooled=p["q_before"], rate_after_pooled=p["rate_after"],
                         acc=V.accuracy(theta, test, model),
                         rounds=cost["rounds"], energy_mj=cost["energy_j"] * 1e3))
    return rows


def b2(seeds, out, quick):
    settings = [("synthetic", "mlp")] if quick else [("har", "mlp"), ("nbaiot", "mlp")]
    jobs = [(ds, m, s) for ds, m in settings for s in seeds]
    return save(sum(pmap(b2_job, jobs), []), out, "b2_athena")


def summarize_b2(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("method", sort=False)
    return pd.DataFrame({"n": g.size(), "deleted": g["deleted"].mean(),
                         "max_p_median": g["max_p"].median(),
                         "frac_implanted": g["frac_implanted"].mean(),
                         "deleted_pooled": g["deleted_pooled"].mean(),
                         "p_pooled_median": g["p_pooled"].median(),
                         "acc": g["acc"].mean(), "rounds": g["rounds"].mean()})


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default="results/unlearning")
    a = ap.parse_args()
    seeds = list(range(2 if a.quick else a.seeds))
    want = lambda n: (not a.only) or n in a.only.split(",")
    t0 = time.time()
    for name, fn, summ in [("b1", b1, summarize_b1), ("b2", b2, summarize_b2)]:
        if want(name):
            df = fn(seeds, a.out, a.quick)
            print(f"{name} done in {time.time() - t0:.0f}s, {len(df)} rows", flush=True)
            print(summ(df).to_string(float_format=lambda x: f"{x:.3f}"), flush=True)
    print(f"done in {time.time() - t0:.0f}s")
