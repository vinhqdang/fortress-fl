"""Tests for the commitment, escrow and sealed-audit protocol components."""

import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fortress_fl.unlearning import (UnlearnableFL, UnlearnRequest, ShardedFL, data,
                                    plant_canaries, plant_real_twins, commit_ec, escrow,
                                    make_gaussian_pairs, regenerate_manifest, fold_manifests,
                                    check_commit_before_reveal, sealed_icr, canary_scrub,
                                    adaptive_scrub_attack, per_client_alarm, partial_wave_theta,
                                    SeedEscrow, LinearModel)

from fortress_fl.unlearning import FoldEscrow, fold_seed, fold_seeded_manifest, make_fold_pairs
from fortress_fl.unlearning.provenance import ProvenanceLedger, PILOT_FOLD
from fortress_fl.unlearning.canary import FOLD_SALT, _fold_labels, _pairs_digest, fold_base, pair_scores
from fortress_fl.unlearning.sealed import _check_folds, assign_real_twin_folds


def memorise(theta, model, pairs, steps=300, lr=1.0):
    """Gradient descent on the in-twins only (a model that has memorised them)."""
    X = np.array([p["in"][0] for p in pairs])
    y = np.array([p["in"][1] for p in pairs])
    theta = theta.copy()
    for _ in range(steps):
        theta = theta - lr * model.grad(theta, X, y)
    return theta


def margin_advantage(theta, pairs, model):
    return float(np.mean([pair_scores(theta, p, model)["margin"] for p in pairs]))


def test_ec_commitment_verify_and_binding():
    rng = np.random.default_rng(0)
    g = rng.normal(size=40)
    com, r = commit_ec.commit_gradient(g)
    assert len(com) == commit_ec.COMMITMENT_BYTES == 33
    assert 1 <= r < commit_ec.N
    assert commit_ec.verify_commitment(g, com, r)
    assert not commit_ec.verify_commitment(g + 1e-3, com, r)        # binding to the gradient
    assert not commit_ec.verify_commitment(g, com, r + 1)           # wrong blinding factor
    assert not commit_ec.verify_commitment(g, com, 0)               # out-of-range opening
    com2, _ = commit_ec.commit_gradient(g)
    assert com2 != com                                              # hiding: fresh blinding


def test_shamir_reconstruction_thresholds():
    secret = escrow.new_seed()
    shares = escrow.share_secret(secret, 5, 3)
    assert escrow.reconstruct_secret(shares[:3]) == secret
    assert escrow.reconstruct_secret(shares[2:]) == secret
    assert escrow.reconstruct_secret(shares) == secret
    assert escrow.reconstruct_secret(shares[:2]) != secret          # below threshold: no secret
    assert 0 <= secret < 2 ** 256


def test_seed_escrow_recovers_from_threshold_witnesses():
    E = SeedEscrow(["W1", "W2", "W3"], threshold=2)
    seeds = {f"C{i:02d}": escrow.new_seed() for i in range(4)}
    for c, s in seeds.items():
        E.deposit(c, s)
    assert E.recover("C01", ["W1", "W3"]) == seeds["C01"]
    assert E.recover("C02", ["W1", "W2", "W3"]) == seeds["C02"]
    assert E.share_bytes() == 66 * 3 * 4
    try:
        E.recover("C00", ["W2"])
        raise AssertionError("expected ValueError below threshold")
    except ValueError:
        pass


def test_regenerate_manifest_matches_planted_gaussian():
    clients, _, info = data.build_federation("synthetic", n_clients=4, n_per_client=10,
                                             dim=12, seed=11)
    D = info["dim"]
    seeds = {c["id"]: 500 + i for i, c in enumerate(clients)}
    man = plant_canaries(clients, 7, D, seeds=seeds, n_folds=3)
    for c in clients:
        again = regenerate_manifest(seeds[c["id"]], 7, D, 1.0, n_folds=3)
        assert again["sha256"] == man[c["id"]]["sha256"]
        assert again["fold_sha256"] == man[c["id"]]["fold_sha256"]
        assert len(again["fold_sha256"]) == 3
        pts = make_gaussian_pairs(seeds[c["id"]], 7, D, 1.0)
        assert all(np.array_equal(a["in"][0], b["in"][0]) for a, b in zip(pts, man[c["id"]]["pairs"]))


def test_fold_manifests_partitions_pairs():
    clients, _, info = data.build_federation("synthetic", n_clients=3, n_per_client=8,
                                             dim=10, seed=12)
    man = plant_canaries(clients, 9, info["dim"], seed=12, n_folds=3)
    parts = [fold_manifests(man, f) for f in range(3)]
    for c in man:
        assert sum(len(p[c]["pairs"]) for p in parts) == len(man[c]["pairs"]) == 9
        assert all(p["fold"] == f for f, pm in enumerate(parts) for p in pm[c]["pairs"])
        assert parts[0][c]["sha256"] == man[c]["sha256"]          # other keys preserved


def test_fold_assignment_is_balanced_seeded_and_regenerable():
    clients, _, info = data.build_federation("synthetic", n_clients=4, n_per_client=8,
                                             dim=10, seed=21)
    D = info["dim"]
    seeds = {c["id"]: (1 << 200) + 37 * i + 1 for i, c in enumerate(clients)}   # 256-bit scale
    man = plant_canaries(clients, 13, D, seeds=seeds, n_folds=4)
    for c in clients:
        cid = c["id"]
        labels = [p["fold"] for p in man[cid]["pairs"]]
        sizes = np.bincount(labels, minlength=4)
        assert sizes.max() - sizes.min() <= 1 and sizes.sum() == 13      # balanced
        again = regenerate_manifest(seeds[cid], 13, D, 1.0, n_folds=4)
        assert [p["fold"] for p in again["pairs"]] == labels               # reproducible
        assert again["fold_sha256"] == man[cid]["fold_sha256"]
    # a different seed gives a different labelling for at least one client
    other = {c["id"]: seeds[c["id"]] + 1 for c in clients}
    man2 = plant_canaries(clients, 13, D, seeds=other, n_folds=4)
    assert any([p["fold"] for p in man2[c]["pairs"]] != [p["fold"] for p in man[c]["pairs"]]
               for c in man)
    # the labelling is not the plain i % n_folds pattern for every client
    assert any([p["fold"] for p in man[c]["pairs"]] != [i % 4 for i in range(13)] for c in man)
    # n_folds = 1 keeps every pair in fold 0
    one = plant_canaries(clients, 5, D, seeds=seeds, n_folds=1)
    assert all(p["fold"] == 0 for c in one for p in one[c]["pairs"])
    assert regenerate_manifest(seeds[clients[0]["id"]], 5, D, 1.0)["fold_sha256"] == \
        one[clients[0]["id"]]["fold_sha256"]


def test_pilot_share_gives_pilot_and_even_audit_folds():
    clients, _, info = data.build_federation("synthetic", n_clients=4, n_per_client=8,
                                             dim=10, seed=31)
    D = info["dim"]
    seeds = {c["id"]: (1 << 180) + 41 * i + 3 for i, c in enumerate(clients)}
    man = plant_canaries(clients, 12, D, seeds=seeds, n_folds=4, pilot_frac=1 / 8)
    for cid in man:
        labels = [p["fold"] for p in man[cid]["pairs"]]
        sizes = np.bincount(labels, minlength=4)
        assert sizes[3] == 2                                            # pilot: ceil(12/8) = 2
        assert sorted(sizes[:3]) == [3, 3, 4]                           # audit folds share 10 pairs
        again = regenerate_manifest(seeds[cid], 12, D, 1.0, n_folds=4, pilot_frac=1 / 8)
        assert [p["fold"] for p in again["pairs"]] == labels
        assert again["fold_sha256"] == man[cid]["fold_sha256"]
    for bad in (dict(pilot_frac=0.0), dict(pilot_frac=1.0), dict(pilot_frac=0.9)):
        try:
            plant_canaries(clients, 12, D, seeds=seeds, n_folds=4, **bad)
            raise AssertionError(f"{bad} must be rejected")
        except ValueError:
            pass
    try:
        _fold_labels(5, 4, 4, pilot_frac=0.25)     # pilot 1 pair, 3 left for 3 audit folds: ok
        _fold_labels(5, 3, 4, pilot_frac=0.25)     # pilot 1 pair, 2 left for 3 audit folds
        raise AssertionError("too few pairs for the audit folds must be rejected")
    except ValueError:
        pass


def test_no_pilot_labels_match_the_old_formula():
    clients, _, info = data.build_federation("synthetic", n_clients=4, n_per_client=8,
                                             dim=10, seed=32)
    D = info["dim"]
    old = lambda key, m, n: np.random.default_rng(key).permutation(np.arange(m) % n)
    for key, m, n in [(7, 13, 4), ([3, FOLD_SALT], 12, 3), ([9, 1, FOLD_SALT], 5, 1)]:
        assert np.array_equal(_fold_labels(key, m, n), old(key, m, n))
    seeds = {c["id"]: (1 << 170) + 29 * i + 5 for i, c in enumerate(clients)}
    man = plant_canaries(clients, 13, D, seeds=seeds, n_folds=4, pilot_frac=None)
    for cid in man:
        assert [p["fold"] for p in man[cid]["pairs"]] == \
            list(old([seeds[cid], FOLD_SALT], 13, 4))
    fm = assign_real_twin_folds(plant_real_twins(clients, pair_fraction=1.0, seed=32), 4, seed=32)
    for cid in fm:
        rng = np.random.default_rng([32, 104729, int(cid[1:])])
        assert [p["fold"] for p in fm[cid]["pairs"]] == \
            list(rng.permutation(np.arange(len(fm[cid]["pairs"])) % 4))


def test_sealed_icr_passes_commit_before_reveal():
    clients, test, info = data.build_federation("synthetic", n_clients=10, n_per_client=12,
                                                dim=64, seed=13)
    man = plant_canaries(clients, 6, info["dim"], seed=13, n_folds=4)     # 3 audit folds + pilot
    fl = UnlearnableFL(clients, info["dim"], participation=0.8, seed=13, security_param=256)
    fl.train(12)
    tg = [c["id"] for c in clients[:5]]
    g = copy.deepcopy(fl)
    r = sealed_icr(g, tg, man, n_folds=4, eps=0.3, block=2, max_rounds=4, seed=0, commit=True)
    assert set(r["folds_used"]) <= {0, 1, 2} and r["folds_used"] == list(range(len(r["attempts"])))
    assert r["audit_power"] is not None
    assert any(rec["event"] == "audit_result" and rec["fold"] == "pilot" for rec in g.ledger.records)
    chk = check_commit_before_reveal(g.ledger)
    assert chk["passed"] and chk["violations"] == []
    assert g.ledger.verify_chain()


def test_gated_reveal_does_not_audit_failing_candidates(monkeypatch):
    # Stub of the reveal: the pilot always flags the model, audits never issue.
    from types import SimpleNamespace
    from fortress_fl.unlearning import sealed as sealed_mod
    calls = []

    def fake_reveal(fl, theta, fold_man, wave, label, eps, alpha, seed, reveal_source):
        calls.append(label)
        return SimpleNamespace(status="REVOKED" if label == "pilot" else "UNDETERMINED",
                               delta_upper=0.0)
    monkeypatch.setattr(sealed_mod, "_reveal", fake_reveal)
    clients, test, info = data.build_federation("synthetic", n_clients=10, n_per_client=12,
                                                dim=64, seed=13)
    man = plant_canaries(clients, 6, info["dim"], seed=13, n_folds=4)     # 3 audit folds + pilot
    fl = UnlearnableFL(clients, info["dim"], participation=0.8, seed=13, security_param=256)
    fl.train(12)
    tg = [c["id"] for c in clients[:5]]
    val = {"X": test["X"], "y": test["y"]}
    # max_drop < 0 demands more than the base accuracy plus one: no candidate passes the guard
    r = sealed_icr(copy.deepcopy(fl), tg, man, n_folds=4, eps=0.3, block=2, max_rounds=4, seed=0,
                   commit=True, val=val, max_drop=-1.0, gate_reveal=True)
    assert calls == ["pilot"]                                            # no audit fold opened
    assert r["attempts"] == [] and r["folds_used"] == [] and r["gated_skips"] == 3
    assert r["audit_power"] is True and r["recovery_rounds"] == 4        # candidates at 0, 2, 4
    assert r["certified_status"] == "NOT_AUDITED" and r["status"] == "RETRAINED"
    # guard always passes: every audit fold is opened in turn and nothing is skipped
    calls.clear()
    r = sealed_icr(copy.deepcopy(fl), tg, man, n_folds=4, eps=0.3, block=2, max_rounds=4, seed=0,
                   commit=True, val=val, max_drop=1.0, gate_reveal=True)
    assert calls == ["pilot", 0, 1, 2] and r["folds_used"] == [0, 1, 2]
    assert r["gated_skips"] == 0 and r["recovery_rounds"] == 4         # blocks of 2 and 2 rounds


def test_unpowered_pilot_skips_recovery_and_retrains():
    clients, test, info = data.build_federation("synthetic", n_clients=10, n_per_client=12,
                                                dim=64, seed=23)
    T = 8
    man = plant_canaries(clients, 6, info["dim"], seed=23, n_folds=4)     # 3 audit folds + pilot
    fl = UnlearnableFL(clients, info["dim"], participation=0.8, seed=23, security_param=256)
    fl.train(T)
    tg = [c["id"] for c in clients[:5]]
    g = copy.deepcopy(fl)
    r = sealed_icr(g, tg, man, n_folds=4, eps=0.3, block=2, max_rounds=4, seed=0, commit=True)
    assert r["audit_power"] is False                                   # the pilot misses the wave
    assert r["unpowered"] is True and r["fallback"] is True and r["status"] == "RETRAINED"
    assert r["certified_status"] == "UNPOWERED" and r["attempts"] == []
    assert r["folds_used"] == [] and r["recovery_rounds"] == 0
    assert r["rounds"] == r["cost"]["rounds"] == T                    # retraining cost only
    ref = copy.deepcopy(fl).unlearn(UnlearnRequest("client", client=tg[0], clients=tg),
                                    "retrain")["theta"]
    assert np.allclose(r["theta"], ref)
    audits = [rec for rec in g.ledger.records if rec["event"] == "audit_commit"]
    assert all(rec["fold"] == "pilot" for rec in audits)              # no audit fold was revealed
    assert any(rec["event"] == "release" and "unpowered" in str(rec.get("note", ""))
               for rec in g.ledger.records)
    assert check_commit_before_reveal(g.ledger)["passed"] and g.ledger.verify_chain()


def test_pilot_repeats_are_not_audit_repeats():
    led = ProvenanceLedger()
    for _ in range(3):                                           # pilot re-run is allowed
        led.log_audit_commit(["C00"], "pilot", "h")
        led.log_audit_result(["C00"], "pilot", "REVOKED", 4)
    led.log_audit_commit(["C00"], 0, "h")
    led.log_audit_result(["C00"], 0, "UNDETERMINED", 4)
    assert check_commit_before_reveal(led)["passed"]
    led.log_audit_commit(["C00"], 0, "h2")                       # real audit fold repeated
    assert not check_commit_before_reveal(led)["passed"]
    led2 = ProvenanceLedger()
    led2.log_audit_result(["C00"], "pilot", "ISSUED", 4)         # pilot result before commit
    assert not check_commit_before_reveal(led2)["passed"]


def test_growing_blocks_are_capped_and_fallback_retrains():
    clients, test, info = data.build_federation("synthetic", n_clients=10, n_per_client=12,
                                                dim=64, seed=22)
    T, max_rounds = 20, 30
    man = plant_canaries(clients, 10, info["dim"], seed=22, n_folds=5)  # 4 audit folds + pilot
    fl = UnlearnableFL(clients, info["dim"], participation=0.8, seed=22, security_param=256)
    fl.train(T)
    tg = [c["id"] for c in clients[:5]]
    g = copy.deepcopy(fl)
    eps_impossible = 0.01                                        # no audit can be ISSUED
    r = sealed_icr(g, tg, man, n_folds=5, eps=eps_impossible, block=5, max_rounds=max_rounds,
                   seed=0, commit=True, pilot=False)             # all 5 folds are audit folds
    assert [a["rounds"] for a in r["attempts"]] == [0, 5, 15, 30]   # 5, 10, then truncated to 15
    assert r["recovery_rounds"] <= max_rounds
    assert r["fallback"] is True and r["status"] == "RETRAINED"
    assert r["cost"]["rounds"] == r["recovery_rounds"] + T          # worst case max_rounds + T
    ref = copy.deepcopy(fl).unlearn(UnlearnRequest("client", client=tg[0], clients=tg),
                                    "retrain")["theta"]
    assert np.allclose(r["theta"], ref)
    assert check_commit_before_reveal(g.ledger)["passed"]


def test_commit_before_reveal_detects_bad_ledgers():
    led = ProvenanceLedger()
    led.log_audit_result(["C00", "C01"], 0, "ISSUED", 8)
    led.log_audit_commit(["C00", "C01"], 0, "h")
    chk = check_commit_before_reveal(led)
    assert not chk["passed"] and chk["violations"][0]["reason"] == "result before commit"

    led = ProvenanceLedger()
    led.log_audit_commit(["C00"], 1, "h1")
    led.log_audit_result(["C00"], 1, "UNDETERMINED", 4)
    led.log_audit_commit(["C00"], 1, "h2")                       # same fold audited again
    chk = check_commit_before_reveal(led)
    assert not chk["passed"] and any(v["reason"] == "fold audited twice" for v in chk["violations"])

    led = ProvenanceLedger()
    led.log_audit_commit(["C00"], 0, "h")
    led.log_audit_result(["C00"], 0, "UNDETERMINED", 4)
    led.log_audit_commit(["C00"], 1, "h")
    led.log_audit_result(["C00"], 1, "ISSUED", 4)
    assert check_commit_before_reveal(led)["passed"]


def test_canary_scrub_lowers_margin_advantage():
    clients, _, info = data.build_federation("synthetic", n_clients=3, n_per_client=10,
                                             dim=60, seed=14)
    model = LinearModel(info["dim"])
    man = plant_canaries(clients, 20, info["dim"], seed=14)
    pairs = man[clients[0]["id"]]["pairs"]
    theta = memorise(np.zeros(model.n_params), model, pairs)
    before = margin_advantage(theta, pairs, model)
    scrubbed = canary_scrub(theta, model, pairs)                 # new defaults: lr=2.0, 3000 steps
    after = margin_advantage(scrubbed, pairs, model)
    assert before > 0 and after < before / 2
    assert np.all(np.isfinite(scrubbed))


def test_real_twin_folds_partition_and_commit():
    clients, test, info = data.build_federation("synthetic", n_clients=6, n_per_client=24,
                                                dim=32, seed=19)
    man = plant_real_twins(clients, pair_fraction=1.0, seed=19)
    fm = assign_real_twin_folds(man, 4, seed=19)
    key = lambda p: p["in"][0].tobytes()
    for cid in man:
        pairs = fm[cid]["pairs"]
        assert len(pairs) == len(man[cid]["pairs"]) > 0 and all(p["fold"] in range(4) for p in pairs)
        parts = [{key(p) for p in fold_manifests(fm, f)[cid]["pairs"]} for f in range(4)]
        sizes = [len(s) for s in parts]
        assert sum(sizes) == len(pairs)                                  # disjoint folds
        assert set().union(*parts) == {key(p) for p in man[cid]["pairs"]}  # cover all pairs
        assert max(sizes) - min(sizes) <= 1                              # balanced
        assert len(fm[cid]["fold_sha256"]) == 4 and len(set(fm[cid]["fold_sha256"])) == 4
    again = assign_real_twin_folds(man, 4, seed=19)
    assert all(again[c]["fold_sha256"] == fm[c]["fold_sha256"] for c in man)   # deterministic
    other = assign_real_twin_folds(man, 4, seed=20)
    assert any(other[c]["fold_sha256"] != fm[c]["fold_sha256"] for c in man)  # seed-dependent
    try:
        _check_folds(man, 4)                                                 # unfolded plant
        raise AssertionError("unfolded manifest must be rejected")
    except ValueError:
        pass

    led = ProvenanceLedger()
    wave = list(fm)
    for f in range(4):                                                   # commit, then reveal
        led.log_audit_commit(wave, f, "h%d" % f)
        led.log_audit_result(wave, f, "UNDETERMINED", 1)
    assert check_commit_before_reveal(led)["passed"]

    fl = UnlearnableFL(clients, info["dim"], participation=0.8, seed=19, security_param=256)
    fl.train(8)
    tg = [c["id"] for c in clients[:4]]
    g = copy.deepcopy(fl)
    r = sealed_icr(g, tg, fm, n_folds=4, eps=0.3, block=2, max_rounds=4, seed=0, commit=True)
    assert r["audit_power"] is not None and set(r["folds_used"]) <= {0, 1, 2}
    assert check_commit_before_reveal(g.ledger)["passed"]
    s = adaptive_scrub_attack(fl, tg, fm, 4, sealed=True, eps=0.3, seed=0, n_audits=3)
    assert set(s["folds_revealed"]) <= {0, 1, 2} and np.all(np.isfinite(s["theta"]))


def test_per_client_alarm_flags_memorised_client_only():
    clients, _, info = data.build_federation("synthetic", n_clients=4, n_per_client=10,
                                             dim=200, seed=15)
    man = plant_canaries(clients, 30, info["dim"], seed=15)
    model = LinearModel(info["dim"])
    wave = [c["id"] for c in clients]
    theta = memorise(np.zeros(model.n_params), model, man[wave[0]]["pairs"])
    out = per_client_alarm(theta, man, wave, model, alpha=0.05)
    assert wave[0] in out["flagged"] and out["any"]
    assert out["log_e"][wave[0]] >= np.log(len(wave) / 0.05)
    quiet = per_client_alarm(np.zeros(model.n_params), man, wave, model, alpha=0.05)
    assert quiet["flagged"] == [] and not quiet["any"]


def test_partial_wave_theta_is_finite():
    clients, test, info = data.build_federation("synthetic", n_clients=8, n_per_client=12,
                                                dim=16, seed=16)
    fl = UnlearnableFL(clients, info["dim"], participation=0.8, seed=16, security_param=256)
    fl.train(6)
    wave = [c["id"] for c in clients[:4]]
    for kept in ([], wave[:1], wave[:2], wave):
        th = partial_wave_theta(fl, wave, kept)
        assert th.shape == fl.theta.shape and np.all(np.isfinite(th))


def test_adaptive_attack_reports_audits():
    clients, test, info = data.build_federation("synthetic", n_clients=10, n_per_client=12,
                                                dim=64, seed=17)
    man1 = plant_canaries(clients, 6, info["dim"], seed=17, n_folds=1)
    man4 = plant_canaries(clients, 6, info["dim"], seed=17, n_folds=4)   # 3 audit folds + pilot
    fl = UnlearnableFL(clients, info["dim"], participation=0.8, seed=17, security_param=256)
    fl.train(8)
    wave = [c["id"] for c in clients[:5]]
    for sealed, man, nf in ((False, man1, 1), (True, man4, 4)):
        r = adaptive_scrub_attack(fl, wave, man, nf, sealed=sealed, eps=0.3, seed=0, n_audits=3)
        assert 1 <= len(r["statuses"]) <= 3
        assert r["final_status"] == r["statuses"][-1]
        assert np.all(np.isfinite(r["theta"]))


def test_unlearnable_fl_with_ec_commitments():
    clients, test, info = data.build_federation("synthetic", n_clients=8, n_per_client=20,
                                                dim=24, seed=18)
    fl = UnlearnableFL(clients, info["dim"], participation=0.8, seed=18)
    assert fl.comm_params is None
    fl.train(6)
    assert np.all(np.isfinite(fl.theta))
    tg = [clients[0]["id"], clients[1]["id"]]
    out = fl.unlearn(UnlearnRequest("client", client=tg[0], clients=tg), "subtract")
    assert np.all(np.isfinite(out["theta"]))
    assert fl.ledger.verify_chain() and fl.ledger.audit_exclusion(tg, out["model_hash"])["passed"]
    assert fl.cost.commitment_bytes == 33
    sh = ShardedFL(clients, info["dim"], n_shards=2, participation=1.0, seed=18)
    assert np.all(np.isfinite(sh.train(2)))


class _SharedLedger(ProvenanceLedger):
    """Ledger that copy.deepcopy does not copy, so a sealed run writes into this log."""

    def __deepcopy__(self, memo):
        return self


def test_fold_pairs_regenerate_from_subseed_and_match_commitment():
    clients, _, info = data.build_federation("synthetic", n_clients=4, n_per_client=8,
                                             dim=10, seed=41)
    D = info["dim"]
    seeds = {c["id"]: (1 << 200) + 53 * i + 7 for i, c in enumerate(clients)}
    man = plant_canaries(clients, 12, D, seeds=seeds, n_folds=4, fold_seeded=True)
    counts = np.bincount(fold_base(12, 4), minlength=4)
    for c in clients:
        cid = c["id"]
        assert len(man[cid]["pairs"]) == 12 and man[cid]["n_folds"] == 4
        assert fold_seeded_manifest(seeds[cid], 12, D, 1.0, n_folds=4)["sha256"] == man[cid]["sha256"]
        for k in range(4):
            pairs = make_fold_pairs(fold_seed(seeds[cid], k), int(counts[k]), D, 1.0)
            assert _pairs_digest(pairs) == man[cid]["fold_sha256"][k]          # committed digest
            planted = [p for p in man[cid]["pairs"] if p["fold"] == k]
            assert all(np.array_equal(a["in"][0], b["in"][0]) for a, b in zip(pairs, planted))
        assert fold_seed(seeds[cid], 0) != fold_seed(seeds[cid], 1)
        assert 0 <= fold_seed(seeds[cid], 2) < 2 ** 256
    for bad in (dict(kind="crossover"), dict(seeds=None)):
        try:
            kw = dict(seeds=seeds, kind="gaussian") | bad
            plant_canaries(clients, 12, D, n_folds=4, fold_seeded=True, **kw)
            raise AssertionError(f"{bad} must be rejected")
        except ValueError:
            pass


def test_fold_escrow_releases_only_after_commitment():
    E = FoldEscrow(["W1", "W2", "W3"], threshold=2)
    s0, s1 = fold_seed(777, 0), fold_seed(777, 1)
    E.deposit("C00", {0: s0, 1: s1})
    led = ProvenanceLedger()
    committed = lambda k: led.has_audit_commit(["C00"], k)
    try:
        E.release("C00", 0, ["W1", "W2", "W3"], committed)
        raise AssertionError("release before the commitment must raise PermissionError")
    except PermissionError:
        pass
    assert E.released == []
    led.log_audit_commit(["C00"], 0, "h")
    assert E.release("C00", 0, ["W1", "W3"], committed) == s0
    try:
        E.release("C00", 0, ["W2"], committed)                 # one share is below threshold
        raise AssertionError("fewer than threshold shares must raise ValueError")
    except ValueError:
        pass
    try:
        E.release("C00", 1, ["W1", "W2"], committed)           # fold 1 is not committed yet
        raise AssertionError("uncommitted fold must raise PermissionError")
    except PermissionError:
        pass
    assert E.release("C00", 0, ["W2", "W3"], committed) == s0
    assert E.released == [("C00", 0), ("C00", 0)]
    assert E.share_bytes() == 66 * 3 * 2                      # two folds, three witnesses each


def test_sealed_icr_open_fold_matches_full_manifests():
    clients, test, info = data.build_federation("synthetic", n_clients=10, n_per_client=12,
                                                dim=64, seed=51)
    D = info["dim"]
    seeds = {c["id"]: (1 << 190) + 17 * i + 11 for i, c in enumerate(clients)}
    man = plant_canaries(clients, 6, D, seeds=seeds, n_folds=4, fold_seeded=True)
    fl = UnlearnableFL(clients, D, participation=0.8, seed=51, security_param=256)
    fl.train(12)
    tg = [c["id"] for c in clients[:5]]
    val = {"X": test["X"], "y": test["y"]}
    a = copy.deepcopy(fl)
    full = sealed_icr(a, tg, man, n_folds=4, eps=0.3, block=2, max_rounds=4,
                      seed=0, commit=True, val=val)
    led = _SharedLedger()
    led.__dict__.update(copy.deepcopy(fl.ledger.__dict__))
    g = copy.deepcopy(fl)
    g.ledger = led
    E = FoldEscrow(["W1", "W2", "W3"], threshold=2)
    for c in clients:
        E.deposit(c["id"], {k: fold_seed(seeds[c["id"]], k) for k in range(4)})
    counts = np.bincount(fold_base(6, 4), minlength=4)

    def committed(k):
        return led.has_audit_commit(tg, PILOT_FOLD if k == 3 else k)

    def open_fold(k):
        out = {}
        for cid in tg:                                        # every client via its escrow
            fseed = E.release(cid, k, ["W1", "W2"], committed)
            pairs = make_fold_pairs(fseed, int(counts[k]), D, 1.0)
            for p in pairs:
                p["fold"] = k
            out[cid] = {**man[cid], "pairs": pairs}
        return out

    esc = sealed_icr(g, tg, man, n_folds=4, eps=0.3, block=2, max_rounds=4, seed=0,
                     commit=True, val=val, open_fold=open_fold)
    assert (esc["status"], esc["rounds"], esc["model_hash"]) == \
        (full["status"], full["rounds"], full["model_hash"])
    assert np.allclose(esc["theta"], full["theta"])
    assert esc["certified_status"] == full["certified_status"] and esc["folds_used"] == full["folds_used"]
    assert led.records == a.ledger.records and len(E.released) > 0
    assert check_commit_before_reveal(led)["passed"]
    assert esc["opened_before_release"] == full["opened_before_release"]


def test_open_fold_is_called_only_after_commitment():
    clients, test, info = data.build_federation("synthetic", n_clients=10, n_per_client=12,
                                                dim=64, seed=52)
    D = info["dim"]
    man = plant_canaries(clients, 6, D, seed=52, n_folds=4)
    fl = UnlearnableFL(clients, D, participation=0.8, seed=52, security_param=256)
    fl.train(12)
    tg = [c["id"] for c in clients[:5]]
    val = {"X": test["X"], "y": test["y"]}
    assert not ProvenanceLedger().has_audit_commit(tg, 0)
    for max_drop, expected in ((1.0, None), (-1.0, [3])):   # guard passes; guard never passes
        led = _SharedLedger()
        led.__dict__.update(copy.deepcopy(fl.ledger.__dict__))
        g = copy.deepcopy(fl)
        g.ledger = led
        calls = []

        def open_fold(k):
            label = PILOT_FOLD if k == 3 else k
            calls.append((k, led.has_audit_commit(tg, label)))  # commitment in place at the call
            return fold_manifests(man, k)

        r = sealed_icr(g, tg, man, n_folds=4, eps=0.3, block=2, max_rounds=4, seed=0,
                       commit=True, val=val, max_drop=max_drop, gate_reveal=True,
                       open_fold=open_fold)
        assert calls and all(ok for _, ok in calls)
        assert [k for k, _ in calls] == [3] + r["folds_used"]
        if expected is not None:
            assert [k for k, _ in calls] == expected
    assert r["opened_before_release"] == []                 # nothing certified in the second run


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)


def test_opened_advantage_is_exact_on_the_opened_folds():
    from fortress_fl.unlearning.sealed import realised_advantage
    clients, _, info = data.build_federation("synthetic", n_clients=6, n_per_client=12, dim=64, seed=5)
    man = plant_canaries(clients, 6, info["dim"], seed=5, n_folds=3)
    fl = UnlearnableFL(clients, info["dim"], participation=1.0, seed=5, security_param=256)
    fl.train(15)
    pairs = [p for m in man.values() for p in m["pairs"]]
    adv = realised_advantage(fl.theta, pairs, fl.model)
    by_hand = 2 * np.mean([pair_scores(fl.theta, p, fl.model)["loss"] < 0 for p in pairs]) - 1
    assert abs(adv["loss"] - by_hand) < 1e-12 and adv["loss"] > 0.2      # memorised in-twins
    swapped = [dict(p, **{"in": p["ghost"], "ghost": p["in"]}) for p in pairs]
    assert abs(realised_advantage(fl.theta, swapped, fl.model)["loss"] + adv["loss"]) < 1e-12
