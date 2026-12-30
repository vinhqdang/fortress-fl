"""Tests for the federated-unlearning baselines, the client selector and Athena-style verification."""

import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fortress_fl.unlearning import (UnlearnableFL, UnlearnRequest, LinearModel, data,
                                    plant_canaries, incremental_certified_recovery,
                                    select_entangled, select_clients, fedrecovery, federaser,
                                    fedrecover, sifu_lite, lbfgs_hvp, plant_triggers,
                                    trigger_success, athena_verify)
from fortress_fl.unlearning.recovery import random_subset
from fortress_fl.unlearning.athena import _trigger_hits


def small_system(n=8, d=24, seed=0, T=10, n_per=20, **kw):
    clients, test, info = data.build_federation("synthetic", n_clients=n, n_per_client=n_per,
                                                dim=d, alpha=1.0, seed=seed)
    fl = UnlearnableFL(clients, info["dim"], participation=0.8, seed=seed,
                       security_param=256, **kw)
    fl.train(T)
    return fl, clients, test


def snapshot(fl):
    return (fl.theta.copy(), fl.round, len(fl.ledger.records), len(fl.checkpoints),
            sorted(fl.updates), fl.consent.active_clients())


def assert_same(fl, snap):
    th, rnd, nrec, nck, upd, act = snap
    assert np.array_equal(fl.theta, th)
    assert (fl.round, len(fl.ledger.records), len(fl.checkpoints), sorted(fl.updates),
            fl.consent.active_clients()) == (rnd, nrec, nck, upd, act)


def assert_result(fl, wave, out):
    assert set(out) >= {"theta", "cost", "participation"}
    assert out["theta"].shape == fl.theta.shape and np.all(np.isfinite(out["theta"]))
    assert set(out["cost"]) >= {"bytes", "flops", "energy_j", "rounds"}
    assert set(out["participation"]) <= set(fl.ids) - set(wave)


def test_fedrecovery_matches_subtract_without_noise():
    fl, clients, _ = small_system()
    wave = [clients[0]["id"], clients[1]["id"]]
    snap = snapshot(fl)
    out = fedrecovery(fl, wave, noise_mult=0.0)
    assert_result(fl, wave, out)
    assert out["cost"]["rounds"] == 0 and out["cost"]["bytes"] == 0.0
    ref = copy.deepcopy(fl).unlearn(UnlearnRequest("client", client=wave[0], clients=wave),
                                    "subtract")["theta"]
    assert np.allclose(out["theta"], ref, atol=1e-12)
    noisy = fedrecovery(fl, wave, noise_mult=0.05, seed=3)
    assert not np.allclose(noisy["theta"], out["theta"]) and np.all(np.isfinite(noisy["theta"]))
    assert_same(fl, snap)


def test_federaser_calibration_rounds_and_replay_equivalence():
    fl, clients, _ = small_system(T=10)
    wave = [clients[0]["id"], clients[1]["id"]]
    snap = snapshot(fl)
    out = federaser(fl, wave, calib_interval=2)
    assert_result(fl, wave, out)
    expect = sum(1 for t in range(1, fl.round + 1) if t % 2 == 0
                 and any(c not in wave for c in fl.round_meta[t]["participants"]))
    assert out["cost"]["rounds"] == expect > 0
    # with no calibration the rebuilt model is the stored-update replay of the system
    none = federaser(fl, wave, calib_interval=10 ** 9)
    assert none["cost"]["rounds"] == 0
    replay = copy.deepcopy(fl).unlearn(UnlearnRequest("client", client=wave[0], clients=wave),
                                       "replay")["theta"]
    assert np.allclose(none["theta"], replay, atol=1e-10)
    assert_same(fl, snap)


def test_fedrecover_counts_exact_rounds_and_is_finite():
    fl, clients, _ = small_system(T=20)
    wave = [clients[0]["id"], clients[1]["id"]]
    snap = snapshot(fl)
    out = fedrecover(fl, wave, warmup=5, correct_every=10, final_tune=5, buffer_size=5)
    assert_result(fl, wave, out)
    # exact rounds: 1..5, 10, 16..20 (every one of them has retained participants here)
    exact = [t for t in range(1, 21) if t <= 5 or t % 10 == 0 or t > 15]
    assert out["cost"]["rounds"] == len(exact) == 11
    assert_same(fl, snap)


def test_sifu_lite_rolls_back_and_retrains_remaining_rounds():
    fl, clients, _ = small_system(T=12)
    wave = [clients[0]["id"], clients[1]["id"]]
    snap = snapshot(fl)
    out = sifu_lite(fl, wave, seed=1)
    assert_result(fl, wave, out)
    assert 0 <= out["t_star"] <= fl.round
    assert out["cost"]["rounds"] == fl.round - out["t_star"]
    out_none = sifu_lite(fl, wave, zeta=1e12)     # budget never exceeded: nothing to retrain
    assert out_none["t_star"] == fl.round and out_none["cost"]["rounds"] == 0
    assert np.allclose(out_none["theta"], fl.theta)
    assert_same(fl, snap)


def test_lbfgs_hvp_matches_explicit_bfgs_recursion():
    rng = np.random.default_rng(0)
    d, k = 12, 4
    S = rng.normal(size=(d, k))
    Y = S + 0.3 * rng.normal(size=(d, k))          # s_i . y_i > 0
    gamma = (Y[:, -1] @ S[:, -1]) / (S[:, -1] @ S[:, -1])
    B = gamma * np.eye(d)
    for i in range(k):
        s, y = S[:, i], Y[:, i]
        Bs = B @ s
        B = B - np.outer(Bs, Bs) / (s @ Bs) + np.outer(y, y) / (y @ s)
    v = rng.normal(size=d)
    assert np.allclose(lbfgs_hvp(S, Y, v), B @ v, atol=1e-9)
    assert np.allclose(lbfgs_hvp(np.zeros((d, 0)), np.zeros((d, 0)), v), 0.0)


def test_random_selector_subset_size_and_difference_from_entangle():
    differs = False
    for seed in range(3):
        fl, clients, _ = small_system(n=12, T=8, seed=seed)
        wave = [clients[0]["id"], clients[1]["id"], clients[2]["id"]]
        active = [c for c in fl.consent.active_clients() if c not in wave]
        rnd = select_clients(fl, wave, 0.5, selector="random")
        ent = select_entangled(fl, wave, 0.5)
        assert set(rnd) <= set(active) and len(rnd) == len(ent) == max(4, int(np.ceil(0.5 * len(active))))
        assert rnd == random_subset(fl, wave, 0.5)
        assert select_clients(fl, wave, 0.5) == ent
        differs |= set(rnd) != set(ent)
        assert select_clients(fl, wave, 1.0, selector="random") == active
    assert differs


def test_icr_runs_with_random_selector():
    clients, test, info = data.build_federation("synthetic", n_clients=10, n_per_client=20,
                                                dim=16, seed=4)
    man = plant_canaries(clients, 3, info["dim"], seed=4)
    fl = UnlearnableFL(clients, info["dim"], participation=0.9, seed=4, security_param=256)
    fl.train(6)
    wave = [clients[0]["id"], clients[1]["id"]]
    snap = snapshot(fl)
    r = incremental_certified_recovery(fl, wave, man, eps=0.2, q=0.5, selector="random",
                                       commit=False, seed=0)
    assert r["status"] in {"ISSUED", "REVOKED", "UNDETERMINED", "UNPOWERED", "UTILITY_REJECTED"}
    assert r["targeted"] and np.all(np.isfinite(r["theta"]))
    assert_same(fl, snap)


def test_plant_triggers_stamps_fraction_and_success_counts():
    clients, test, info = data.build_federation("synthetic", n_clients=4, n_per_client=50,
                                                dim=32, seed=2)
    before = [(c["X"].copy(), c["y"].copy()) for c in clients]
    trig = plant_triggers(clients, frac=0.2, n_trigger=10, value=3.0, seed=2)
    assert set(trig) == {c["id"] for c in clients}
    for c, (X0, y0) in zip(clients, before):
        tr = trig[c["id"]]
        assert len(tr["idx"]) == max(1, int(0.2 * len(y0))) and tr["target"] in (0.0, 1.0)
        assert len(tr["pos"]) == 10 and len(set(tr["pos"].tolist())) == 10
        assert np.all(np.abs(c["X"][np.ix_(tr["idx"], tr["pos"])]) == 3.0)
        assert np.all(c["y"][tr["idx"]] == tr["target"])
        assert np.all(tr["pos"] < X0.shape[1] - 1)          # bias column untouched
        assert np.array_equal(c["X"][:, -1], X0[:, -1])
    k, n = trigger_success(np.zeros(info["dim"]), LinearModel(info["dim"]), test["X"],
                           test["y"], trig[clients[0]["id"]])
    assert isinstance(k, int) and isinstance(n, int) and 0 <= k <= n and n > 0


def test_athena_detects_deletion_of_a_trigger_wave():
    dim = 64
    clients, test, info = data.build_federation("synthetic", n_clients=8, n_per_client=60,
                                                dim=dim, seed=5)
    dim = info["dim"]
    ids = [c["id"] for c in clients]
    trig = plant_triggers(clients, frac=0.3, n_trigger=10, value=3.0, seed=5)
    wave = ids[:4]
    model = LinearModel(dim)
    fl = UnlearnableFL(clients, dim, model=model, participation=1.0, seed=5,
                       security_param=256, lr=1.0)
    fl.train(40)
    keep = UnlearnableFL(clients[4:], dim, model=model, participation=1.0, seed=5,
                         security_param=256, lr=1.0)
    keep.train(40)
    wave_tr = {c: trig[c] for c in wave}
    none = athena_verify(fl.theta, fl.theta, model, test, wave_tr)
    assert set(none) == {"clients", "deleted", "max_p", "n_implanted", "implant_rule", "pooled"}
    assert none["deleted"] is False
    if none["n_implanted"] == 0:
        assert np.isnan(none["max_p"])
    else:
        assert none["max_p"] == 1.0                                  # b = c = 0 gives p = 1
    assert set(none["pooled"]) == {"q_before", "rate_after", "p_value", "deleted"}
    assert all(v["p_value"] == 1.0 for v in none["clients"].values())   # b = c = 0
    out = athena_verify(keep.theta, fl.theta, model, test, wave_tr)
    assert isinstance(out["deleted"], bool) and 0.0 <= out["max_p"] <= 1.0
    print("athena", {k: v for k, v in out.items() if k != "clients"})
    assert set(out["clients"]) == set(wave)
    imp = [v["p_value"] for v in out["clients"].values() if v["implanted"]]
    assert out["max_p"] == max(imp)
    assert out["deleted"] == (out["max_p"] < 0.05)
    assert all(v["q_before"] > 0.5 and v["rate_after"] < v["q_before"]
               for v in out["clients"].values())
    assert out["implant_rule"] == "threshold" and out["n_implanted"] == len(wave)
    assert out["deleted"] is True
    assert out["pooled"]["q_before"] > 0.5 and out["pooled"]["rate_after"] < out["pooled"]["q_before"]


def test_athena_paired_p_value_is_exact_mcnemar_and_reference_rule():
    from scipy.stats import binomtest
    dim = 64
    clients, test, info = data.build_federation("synthetic", n_clients=8, n_per_client=60,
                                                dim=dim, seed=5)
    dim = info["dim"]
    ids = [c["id"] for c in clients]
    trig = plant_triggers(clients, frac=0.3, n_trigger=10, value=3.0, seed=5)
    wave = ids[:4]
    model = LinearModel(dim)
    fl = UnlearnableFL(clients, dim, model=model, participation=1.0, seed=5,
                       security_param=256, lr=1.0)
    fl.train(40)
    keep = UnlearnableFL(clients[4:], dim, model=model, participation=1.0, seed=5,
                         security_param=256, lr=1.0)
    keep.train(40)
    wave_tr = {c: trig[c] for c in wave}
    out = athena_verify(keep.theta, fl.theta, model, test, wave_tr, reference_theta=keep.theta)
    assert out["implant_rule"] == "reference"
    for cid, v in out["clients"].items():
        b, c = v["b"], v["c"]
        expect = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5, alternative="greater").pvalue
        assert np.isclose(v["p_value"], expect, rtol=0, atol=1e-12)
        # the reference is the retrain itself, so q_before - ref_rate >= 0.2 is the implant test
        assert v["implanted"] == bool(v["q_before"] - v["ref_rate"] >= 0.2)
    # a reference that has the same triggers as the 'before' model implants nothing
    same = athena_verify(keep.theta, fl.theta, model, test, wave_tr, reference_theta=fl.theta)
    assert same["n_implanted"] == 0 and same["implant_rule"] == "reference"
    # no implanted client: no deletion claim and no p-value
    assert same["deleted"] is False and np.isnan(same["max_p"])


def _dead_trigger(theta, model, X, y, pos, val):
    """A trigger the model never follows (the target is the class it never predicts)."""
    for target in (0.0, 1.0):
        tr = {"pos": pos, "val": val, "target": target, "idx": None}
        hits = _trigger_hits(theta, model, X, y, tr)
        if len(hits) and not hits.any():
            return tr
    raise AssertionError("no dead trigger for this model")


def test_athena_non_implanted_clients_do_not_enter_the_decision():
    dim = 64
    clients, test, info = data.build_federation("synthetic", n_clients=8, n_per_client=60,
                                                dim=dim, seed=5)
    dim = info["dim"]
    ids = [c["id"] for c in clients]
    trig = plant_triggers(clients, frac=0.3, n_trigger=10, value=3.0, seed=5)
    wave = ids[:4]
    model = LinearModel(dim)
    fl = UnlearnableFL(clients, dim, model=model, participation=1.0, seed=5,
                       security_param=256, lr=1.0)
    fl.train(40)
    keep = UnlearnableFL(clients[4:], dim, model=model, participation=1.0, seed=5,
                         security_param=256, lr=1.0)
    keep.train(40)
    base = athena_verify(keep.theta, fl.theta, model, test, {c: trig[c] for c in wave})
    assert base["deleted"] is True
    dead = _dead_trigger(fl.theta, model, test["X"], test["y"], np.arange(5), np.full(5, 3.0))
    out = athena_verify(keep.theta, fl.theta, model, test,
                        dict({c: trig[c] for c in wave}, dead=dead))
    assert out["clients"]["dead"]["implanted"] is False
    assert out["clients"]["dead"]["p_value"] == 1.0          # would force max_p to 1 if counted
    assert out["n_implanted"] == len(wave)
    assert out["max_p"] == base["max_p"] and out["deleted"] is True
    # a wave of only non-implanted clients is never deleted
    only = athena_verify(keep.theta, fl.theta, model, test, {"dead": dead})
    assert only["n_implanted"] == 0 and only["deleted"] is False and np.isnan(only["max_p"])


def test_lbfgs_hvp_skips_negative_curvature_pairs():
    rng = np.random.default_rng(1)
    d, k = 10, 3
    S = rng.normal(size=(d, k))
    Y = S + 0.2 * rng.normal(size=(d, k))
    Y[:, -1] = -S[:, -1]                       # last pair: s.y < 0, must be skipped
    v = rng.normal(size=d)
    out = lbfgs_hvp(S, Y, v)
    assert np.all(np.isfinite(out))
    # identical to the buffer without the invalid pair (gamma is taken from the last kept pair)
    assert np.allclose(out, lbfgs_hvp(S[:, :-1], Y[:, :-1], v), atol=1e-12)
    # s.y > 0 but with cosine ~1e-9 (below the 1e-8 tolerance): also rejected
    s = S[:, -1]
    r = rng.normal(size=d)
    w = r - (r @ s) / (s @ s) * s
    Y2 = Y.copy()
    Y2[:, -1] = w / np.linalg.norm(w) + 1e-9 * s / np.linalg.norm(s)
    assert Y2[:, -1] @ s > 0
    assert np.allclose(lbfgs_hvp(S, Y2, v), lbfgs_hvp(S[:, :-1], Y[:, :-1], v), atol=1e-12)
    # no valid pair at all: identity fallback (gamma = 1), finite
    allneg = lbfgs_hvp(S, -S, v)
    assert np.all(np.isfinite(allneg)) and np.allclose(allneg, v)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)


def test_entangled_selection_uses_wave_updates_before_subtract():
    from fortress_fl.unlearning.recovery import entanglement_scores, select_entangled
    fl, _, _ = small_system(n=12, seed=3, T=10)
    wave = sorted(fl.consent.active_clients())[:2]
    scores = entanglement_scores(fl, wave)
    assert len(scores) > 0
    f = copy.deepcopy(fl)
    f.unlearn(UnlearnRequest("client", client=wave[0], clients=wave), "subtract")
    assert entanglement_scores(f, wave) == {}          # why selection must precede subtract
    pick = select_entangled(fl, wave, 0.4)
    active = [c for c in fl.consent.active_clients() if c not in wave]
    ranked = sorted(active, key=lambda c: -scores.get(c, -1.0))[:len(pick)]
    assert pick == ranked
    assert pick != active[:len(pick)]                  # not plain id order here
