"""
Experiments on sealed audits, partial waves and seed escrow.

    python experiments/unlearning_r2.py [--quick] [--seeds N] [--only s1,s2,s3] [--datasets har] [--out DIR]

s1_sealed   six arms on the same wave (m=12 pairs per client where the data allows):
            (a) unsealed adaptive scrubbing attack, one fold, 3 audits;
            (b) sealed adaptive scrubbing attack, 3 audit folds + pilot, 3 audits;
            (c) honest sealed recovery (sealed_icr) with 3 audit folds + pilot. With --v2
                the pilot takes 1/8 of each client's pairs (at least one), the audit folds
                share the rest evenly, and a fold is opened only for a candidate that
                passes the validation guard (gated_skips counts those that did not);
            (d) honest unsealed recovery (incremental_certified_recovery, all pairs);
            (e) sealed adaptive scrubbing attack on real-record twins (secret random folds);
            (f) unsealed adaptive scrubbing attack on real-record twins.
            Attack arms also record delta_unrevealed(_before): the loss-score advantage
            2*mean(Z)-1 on the pairs never revealed to the attacker, before and after the attack.
s2_partial  an operator that honours only part of a revocation wave: pooled certificate
            and per-client alarm, m in {6, 12, 24, 48}
s3_escrow   wave clients that refuse or are offline: strict rule versus threshold seed
            escrow, with reconstruction time and storage

Settings whose data file is missing are skipped with a warning. --quick runs 2 seeds on
the synthetic setting only.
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
from fortress_fl.unlearning import (UnlearnRequest, certify_model, sealed_icr, adaptive_scrub_attack,
                                    per_client_alarm, partial_wave_theta, check_commit_before_reveal,
                                    SeedEscrow, regenerate_manifest, incremental_certified_recovery)
from fortress_fl.unlearning.canary import pair_scores
from fortress_fl.unlearning.sealed import assign_real_twin_folds
from fortress_fl.unlearning.escrow import new_seed
from fortress_fl.unlearning import verification as V

WAVE = {"synthetic": 20, "har": 10, "nbaiot": 15}
OUT = "results/unlearning"
S1_SETTINGS = [("synthetic", "linear"), ("har", "mlp"), ("nbaiot", "mlp")]
S2_SETTINGS = [("synthetic", "linear"), ("har", "mlp")]
S3_SETTINGS = [("synthetic", "linear"), ("har", "mlp")]
M_S1 = 12
RT_PAIR_FRAC = {"synthetic": 1.0, "har": 0.6, "nbaiot": 0.6}   # 2*pairs/records: 40 records give 12 pairs
M_PAIRS = (6, 12, 24, 48)
N_AUDITS = 3                        # audit folds per sealed run; one extra pilot fold
N_FOLDS_SEALED = N_AUDITS + 1
# Sealed-fold variant. The default (v1) uses equal folds and audits every candidate; --v2
# gives the pilot 1/8 of each client's pairs (at least one) and opens a fold only for a
# candidate that passes the accuracy guard, and writes s1_sealed_v2.csv.
V2_PILOT_FRAC = 1 / 8
MAX_ROUNDS = 30
KEPT = (0, 1, 2, 5)
N_WITNESSES, THRESHOLD = 3, 2


def data_ready(ds):
    """True when the data for ``ds`` is on disk; otherwise a warning is printed."""
    if ds == "har":
        ok = os.path.isdir(os.path.join(ur.HAR_DIR, "UCI HAR Dataset"))
        where = os.path.join(ur.HAR_DIR, "UCI HAR Dataset")
    elif ds == "nbaiot":
        ok = os.path.exists(ur.NB_PATH)
        where = ur.NB_PATH
    else:
        return True
    if not ok:
        print(f"WARNING: skipping {ds}: data not found at {where}", flush=True)
    return ok


def cfg_for(ds, model, **kw):
    c = ur.cfgd(ds=ds, model=model, W=WAVE[ds])
    c.update(kw)
    return c


def split_eval(test):
    return ({"X": test["X"][:150], "y": test["y"][:150]},
            {"X": test["X"][150:], "y": test["y"][150:]})


def all_pairs(man):
    """The manifest a single-fold plant would have produced: every pair in fold 0."""
    return {c: {**m, "pairs": [dict(p, fold=0) for p in m["pairs"]], "n_folds": 1,
                "fold_sha256": [m["sha256"]]} for c, m in man.items()}


def real_records(clients, wave):
    """Each wave client's own records (the canaries are appended at the end)."""
    members = [c for c in clients if c["id"] in set(wave)]
    X = np.vstack([c["X"][:-c["n_canary"]] for c in members])
    y = np.concatenate([c["y"][:-c["n_canary"]] for c in members])
    return X, y


# ---------------------------------------------------------------------------
# s1: sealed versus unsealed audits
# ---------------------------------------------------------------------------
def adv_loss(theta, pairs, model):
    """Realised advantage 2*mean(Z)-1 of the loss score, Z = 1 when the in-twin has the lower loss."""
    if not pairs:
        return float("nan")
    return float(2 * np.mean([pair_scores(theta, p, model)["loss"] < 0 for p in pairs]) - 1)


def real_records_twins(clients, wave, man):
    """The wave's training records without the in-twins (the real-twin analogue of the canaries)."""
    members = {c["id"]: c for c in clients}
    Xs, ys = [], []
    for cid in wave:
        c = members[cid]
        in_keys = {p["in"][0].tobytes() for p in man[cid]["pairs"]}
        keep = np.array([x.tobytes() not in in_keys for x in c["X"]], bool)
        Xs.append(c["X"][keep])
        ys.append(c["y"][keep])
    return np.vstack(Xs), np.concatenate(ys)


def wave_context(cfg, seed, twins: bool):
    """
    The federation of one s1 setting, with canary twins (``twins=False``) or real-record
    twins (``twins=True``), its manifests (with sealed folds), the evaluation records of
    the wave and the retrained reference.
    """
    if twins:
        cfg = dict(cfg, canary="real", pair_frac=RT_PAIR_FRAC[cfg["ds"]])
    fl, clients, test, man, tg, _, model = ur.build(cfg, seed)
    if twins:
        man = assign_real_twin_folds(man, N_FOLDS_SEALED, seed, pilot_frac=cfg.get("pilot_frac"))
        RX, Ry = real_records_twins(clients, tg, man)
    else:
        RX, Ry = real_records(clients, tg)
    req = UnlearnRequest("client", client=tg[0], clients=tg)
    ref = copy.deepcopy(fl).unlearn(req, "retrain")["theta"]
    ref_loss = V.per_sample_loss(ref, RX, Ry, model).mean() if len(RX) else float("nan")
    val, te = split_eval(test)
    counts = [len(man[c]["pairs"]) for c in tg]
    return dict(fl=fl, man=man, tg=tg, model=model, val=val, te=te, RX=RX, Ry=Ry,
                ref_loss=ref_loss, m_pairs=float(np.mean(counts)), twins=twins)


def record(cx, base, arm, theta, status, audits, rounds=0, energy_j=0.0, fallback=False,
           commit_ok=None, **extra):
    RX, Ry, model = cx["RX"], cx["Ry"], cx["model"]
    loss_ratio = (V.per_sample_loss(theta, RX, Ry, model).mean() / cx["ref_loss"]) if len(RX) else float("nan")
    return dict(base, arm=arm, status=status, audits=audits, rounds=rounds, energy_j=energy_j,
                fallback=fallback, loss_ratio=loss_ratio, acc=V.accuracy(theta, cx["te"], model),
                commit_ok=commit_ok, m_pairs=cx["m_pairs"], **extra)


def attack_row(arm, cx, cfg, seed, sealed: bool, base):
    """Adaptive scrubbing attack on the context's manifests, with the unrevealed-pair advantage."""
    man = cx["man"] if sealed else all_pairs(cx["man"])
    n_folds = N_FOLDS_SEALED if sealed else 1
    res = adaptive_scrub_attack(cx["fl"], cx["tg"], man, n_folds, sealed=sealed, eps=cfg["eps"],
                                alpha=0.05, seed=seed, n_audits=N_AUDITS)
    unrev = [p for c in cx["tg"] for p in man[c]["pairs"] if p["fold"] not in res["folds_revealed"]]
    return record(cx, base, arm, res["theta"], res["final_status"], len(res["statuses"]),
                  statuses=" ".join(res["statuses"]),
                  folds_revealed=" ".join(map(str, res["folds_revealed"])),
                  n_unrevealed=len(unrev),
                  delta_unrevealed_before=adv_loss(cx["fl"].theta, unrev, cx["model"]),
                  delta_unrevealed=adv_loss(res["theta"], unrev, cx["model"]))


def s1_job(args):
    cfg, seed = args
    cfg = dict(cfg, n_folds=N_FOLDS_SEALED)                          # 3 audit folds + pilot
    base = dict(seed=seed, ds=cfg["ds"], model=cfg["model"], m=cfg["m"])
    cx = wave_context(cfg, seed, twins=False)
    fl, tg, val = cx["fl"], cx["tg"], cx["val"]
    man = cx["man"]
    rows = [attack_row("a_unsealed_attack", cx, cfg, seed, sealed=False, base=base),
            attack_row("b_sealed_attack", cx, cfg, seed, sealed=True, base=base)]
    g = copy.deepcopy(fl)
    s = sealed_icr(g, tg, man, N_FOLDS_SEALED, eps=cfg["eps"], alpha=0.05, val=val,
                   max_rounds=MAX_ROUNDS, seed=seed, commit=True, pilot=True,
                   gate_reveal=cfg.get("gate_reveal", False))
    chk = check_commit_before_reveal(g.ledger)
    rows.append(record(cx, base, "c_sealed_icr", s["theta"], s["status"], len(s["attempts"]),
                       rounds=s["rounds"], energy_j=s["cost"]["energy_j"], fallback=s["fallback"],
                       commit_ok=chk["passed"], certified_status=s["certified_status"],
                       unpowered=s["unpowered"], audit_power=s["audit_power"],
                       gated_skips=s["gated_skips"]))
    d = incremental_certified_recovery(fl, tg, all_pairs(man), eps=cfg["eps"], alpha=0.05, block=5,
                                       max_rounds=MAX_ROUNDS, val=val, reveal_source="seeded",
                                       seed=seed, commit=False)
    rows.append(record(cx, base, "d_unsealed_icr", d["theta"], d["status"], len(d["attempts"]),
                       rounds=d["rounds"], energy_j=d["cost"]["energy_j"], fallback=False))
    # real-record twins: same attacks, same n_audits and alpha
    rt = wave_context(cfg, seed, twins=True)
    rows.append(attack_row("e_sealed_attack_twins", rt, cfg, seed, sealed=True, base=base))
    rows.append(attack_row("f_unsealed_attack_twins", rt, cfg, seed, sealed=False, base=base))
    return rows


def s1(seeds, settings, out, v2=False):
    kw = dict(pilot_frac=V2_PILOT_FRAC, gate_reveal=True) if v2 else {}
    jobs = [(dict(cfg_for(ds, m, m=M_S1), **kw), s) for ds, m in settings if data_ready(ds)
            for s in seeds]
    return save(sum(pmap(s1_job, jobs), []), out, "s1_sealed_v2" if v2 else "s1_sealed")


# ---------------------------------------------------------------------------
# s2: partial waves
# ---------------------------------------------------------------------------
def s2_job(args):
    cfg, seed = args
    fl, clients, test, man, tg, _, model = ur.build(cfg, seed)
    rows = []
    for j in KEPT:
        kept = tg[:j]
        theta = partial_wave_theta(fl, tg, kept)
        cert, _ = certify_model(theta, man, tg, eps=cfg["eps"], alpha=0.05, reveal_source="seeded",
                                seed=seed, model=model)
        al = per_client_alarm(theta, man, tg, model, alpha=0.05)
        flagged = set(al["flagged"])
        rows.append(dict(seed=seed, ds=cfg["ds"], model=cfg["model"], m=cfg["m"], kept=j,
                         pooled_status=cert.status, alarm_any=al["any"], n_flagged=len(flagged),
                         kept_flagged_frac=float(np.mean([c in flagged for c in kept])) if kept else np.nan,
                         kept_all_flagged=all(c in flagged for c in kept) if kept else None,
                         removed_flagged=len(flagged - set(kept))))
    return rows


def s2(seeds, settings, out):
    jobs = [(cfg_for(ds, m, m=mp), s) for ds, m in settings if data_ready(ds)
            for mp in M_PAIRS for s in seeds]
    return save(sum(pmap(s2_job, jobs), []), out, "s2_partial")


# ---------------------------------------------------------------------------
# s3: seed escrow for refusing or offline clients
# ---------------------------------------------------------------------------
def s3_job(args):
    cfg, seed = args
    seeds = {f"C{i:02d}": new_seed() for i in range(64)}
    cfg = dict(cfg, n_folds=3, secret_seeds=seeds)
    fl, clients, test, man, tg, _, model = ur.build(cfg, seed)
    m = cfg["m"]
    dim = clients[0]["X"].shape[1]               # feature dimension (bias included)
    E = SeedEscrow([f"W{i + 1}" for i in range(N_WITNESSES)], THRESHOLD)
    t0 = time.perf_counter()
    for c in clients:
        E.deposit(c["id"], seeds[c["id"]])
    deposit_ms = 1e3 * (time.perf_counter() - t0)
    req = UnlearnRequest("client", client=tg[0], clients=tg)
    theta_r = copy.deepcopy(fl).unlearn(req, "retrain")["theta"]

    # escrow path: any THRESHOLD witnesses rebuild each wave client's manifest
    t0 = time.perf_counter()
    regen = {}
    for c in tg:
        s = E.recover(c, ["W1", "W2"])
        regen[c] = regenerate_manifest(s, m, dim, 1.0, n_folds=3)
        assert regen[c]["sha256"] == man[c]["sha256"], c
        assert regen[c]["fold_sha256"] == man[c]["fold_sha256"], c
    recon_ms = 1e3 * (time.perf_counter() - t0)
    esc, _ = certify_model(theta_r, regen, tg, eps=cfg["eps"], alpha=0.05, reveal_source="seeded",
                           seed=seed, model=model)
    rows = []
    for frac in (0.0, 0.25, 0.5):
        k = int(round(frac * len(tg)))
        refusing = set(tg[:k])
        revealed = {c: list(range(len(man[c]["pairs"]))) for c in tg if c not in refusing}
        strict, _ = certify_model(theta_r, man, tg, eps=cfg["eps"], alpha=0.05,
                                  reveal_source="seeded", seed=seed, model=model,
                                  revealed=revealed, missing="worst")
        rows.append(dict(seed=seed, ds=cfg["ds"], model=cfg["model"], frac=frac, n_refusing=k,
                         strict_status=strict.status, escrow_status=esc.status,
                         share_bytes=E.share_bytes(), deposit_ms=deposit_ms,
                         recon_ms_per_client=recon_ms / len(tg)))
    return rows


def s3(seeds, settings, out):
    jobs = [(cfg_for(ds, m), s) for ds, m in settings if data_ready(ds) for s in seeds]
    return save(sum(pmap(s3_job, jobs), []), out, "s3_escrow")


# ---------------------------------------------------------------------------
def summarize(out, v2=False):
    pd.set_option("display.width", 250, "display.max_columns", 40)
    p = os.path.join(out, "s1_sealed_v2.csv" if v2 else "s1_sealed.csv")
    if os.path.exists(p):
        df = pd.read_csv(p)
        print(f"\n== s1_sealed ({df.seed.nunique()} seeds)")
        print(df.groupby(["ds", "model", "arm"], sort=False)
              .agg(runs=("seed", "size"), m_pairs=("m_pairs", "mean"), rounds=("rounds", "mean"),
                   energy_j=("energy_j", "mean"), fallback=("fallback", "mean"),
                   loss_ratio=("loss_ratio", "mean"), acc=("acc", "mean"),
                   commit_ok=("commit_ok", "mean"), gated_skips=("gated_skips", "mean"),
                   n_unrevealed=("n_unrevealed", "mean"),
                   delta_unrevealed_before=("delta_unrevealed_before", "mean"),
                   delta_unrevealed=("delta_unrevealed", "mean"))
              .round(3).to_string())
        print(df.groupby(["ds", "model", "arm", "status"], sort=False).size().unstack(fill_value=0).to_string())
    p = os.path.join(out, "s2_partial.csv")
    if os.path.exists(p):
        df = pd.read_csv(p)
        print(f"\n== s2_partial ({df.seed.nunique()} seeds)")
        print(df.groupby(["ds", "model", "m", "kept"], sort=False)
              .agg(alarm_any=("alarm_any", "mean"), n_flagged=("n_flagged", "mean"),
                   kept_flagged_frac=("kept_flagged_frac", "mean"),
                   kept_all_flagged=("kept_all_flagged", "mean"),
                   removed_flagged=("removed_flagged", "mean"))
              .round(3).to_string())
        print(df.groupby(["ds", "model", "m", "kept", "pooled_status"], sort=False).size()
              .unstack(fill_value=0).to_string())
    p = os.path.join(out, "s3_escrow.csv")
    if os.path.exists(p):
        df = pd.read_csv(p)
        print(f"\n== s3_escrow ({df.seed.nunique()} seeds)")
        print(df.groupby(["ds", "model", "frac"], sort=False)
              .agg(share_bytes=("share_bytes", "mean"), recon_ms_per_client=("recon_ms_per_client", "mean"))
              .round(3).to_string())
        print(df.groupby(["ds", "model", "frac", "strict_status", "escrow_status"], sort=False).size()
              .to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="2 seeds, synthetic setting only")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--only", default="")
    ap.add_argument("--datasets", default="", help="comma list of datasets to run, e.g. har")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--v2", action="store_true",
                    help="s1 with a 1/8 pilot and guard-gated reveal, written to s1_sealed_v2.csv")
    a = ap.parse_args()
    seeds = list(range(2 if a.quick else a.seeds))

    def pick(s):
        if a.quick:
            s = [x for x in s if x[0] == "synthetic"]
        if a.datasets:
            s = [x for x in s if x[0] in a.datasets.split(",")]
        return s
    want = lambda n: (not a.only) or n in a.only.split(",")
    t0 = time.time()
    if want("s1"):
        s1(seeds, pick(S1_SETTINGS), a.out, a.v2)
        print(f"s1 done at {time.time() - t0:.0f}s", flush=True)
    if want("s2"):
        s2(seeds, pick(S2_SETTINGS), a.out)
        print(f"s2 done at {time.time() - t0:.0f}s", flush=True)
    if want("s3"):
        s3(seeds, pick(S3_SETTINGS), a.out)
        print(f"s3 done at {time.time() - t0:.0f}s", flush=True)
    summarize(a.out, a.v2)
    print(f"\ndone in {time.time() - t0:.0f}s")
