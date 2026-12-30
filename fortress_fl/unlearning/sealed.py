"""
Sealed audits: fold-wise commit-then-reveal certification of unlearning waves.

The canary pairs of a client are split into folds. Each audit reveals one fold
only, after the model under audit has been committed to the ledger, so the
operator never sees the pairs it will be tested on later. The union bound over
the audit folds keeps the error at alpha.

With ``pilot=True`` the last fold (index n_folds-1) is a pilot fold. It is used
only for the power check on the pre-unlearning model and is never used for a
certificate, so the power check does not spend a fold that an audit needs.

``canary_scrub`` and ``adaptive_scrub_attack`` implement the attack that sealing
is meant to stop: an operator that reads the revealed canaries and gradient-ascends
on the in-twins until the pooled certificate passes.
"""

import copy
import math
from typing import Dict, List, Optional, Sequence

import numpy as np

from vouch.verify.betting import OneSidedEProcess

from .canary import _manifest, fold_base, fold_manifests, pair_scores
from .certify import certify_model
from .provenance import PILOT_FOLD, digest_array
from .recovery import participation_counts, select_entangled
from .system import UnlearnableFL, UnlearnRequest
from .verification import accuracy, per_sample_loss


def assign_real_twin_folds(manifests: Dict[str, Dict], n_folds: int, seed: int,
                           pilot_frac=None) -> Dict[str, Dict]:
    """
    Split the pairs of real-twin manifests (``plant_real_twins``) into ``n_folds`` folds.

    Each client's pairs get a balanced fold labelling (fold sizes differ by at most one)
    drawn uniformly at random from a seed the operator never sees. With ``pilot_frac`` the
    last fold is a pilot of max(1, ceil(pilot_frac * m)) pairs per client and the other
    folds are split evenly over the audit folds (see ``canary.fold_base``). The manifest
    commits to each fold by digest (``fold_sha256``), exactly as for canary folds, so a
    fold cannot be swapped after the commitment. Returns new manifests; the inputs are not
    modified.
    """
    if n_folds < 1:
        raise ValueError("n_folds must be at least 1")
    out = {}
    for cid, m in manifests.items():
        rng = np.random.default_rng([seed, 104729, int(cid[1:])])
        labels = rng.permutation(fold_base(len(m["pairs"]), n_folds, pilot_frac))
        pairs = [dict(p, fold=int(f)) for p, f in zip(m["pairs"], labels)]
        out[cid] = {**m, **_manifest(pairs, n_folds)}
    return out


def realised_advantage(theta: np.ndarray, pairs: List[Dict], model=None) -> Dict[str, float]:
    """
    Exact realised advantage 2*mean(Z)-1 of ``theta`` on opened pairs, per score. Z = 1 when
    the in-twin looks more trained on than the ghost (lower loss, larger margin), 1/2 on ties.
    """
    d = [pair_scores(theta, p, model) for p in pairs]
    sign = {"loss": -1.0, "margin": 1.0}
    return {s: float(np.mean([np.sign(sign[s] * x[s]) for x in d])) for s in sign}


def _check_folds(manifests: Dict[str, Dict], n_folds: int) -> None:
    """Every pair must carry a fold label in range(n_folds), or fold_manifests is undefined."""
    for cid, m in manifests.items():
        for p in m["pairs"]:
            if not ("fold" in p and 0 <= p["fold"] < n_folds):
                raise ValueError(f"manifest of {cid}: pair without a fold in range({n_folds})")


def _reveal(fl: UnlearnableFL, theta: np.ndarray, fold_man, wave: Sequence[str], label,
            eps: float, alpha: float, seed: Optional[int], reveal_source: str):
    """
    Commit to ``theta`` in the ledger, reveal the fold, certify, log the result. ``fold_man``
    is the fold's manifests or a zero-argument callable that returns them; a callable is
    called only after the commitment is in the ledger.
    """
    wave = list(wave)
    fl.ledger.log_audit_commit(wave, label, digest_array(theta))
    if callable(fold_man):
        fold_man = fold_man()
    cert, diffs = certify_model(theta, fold_man, wave, eps, alpha, reveal_source=reveal_source,
                                seed=seed, model=fl.model)
    fl.ledger.log_audit_result(wave, label, cert.status, len(diffs))
    return cert


def sealed_audit(fl: UnlearnableFL, theta: np.ndarray, manifests: Dict, wave: Sequence[str],
                 fold: int, eps: float, alpha: float, seed: Optional[int] = None,
                 reveal_source: str = "seeded"):
    """Commit to ``theta`` in the ledger, then certify the wave on one fold only."""
    return _reveal(fl, theta, fold_manifests(manifests, fold), wave, fold, eps, alpha, seed,
                   reveal_source)


def sealed_icr(fl: UnlearnableFL, wave: Sequence[str], manifests: Dict, n_folds: int,
               eps: float = 0.2, alpha: float = 0.05, block: int = 5, max_rounds: int = 30,
               q: float = 1.0, val: Optional[Dict] = None, max_drop: float = 0.03,
               reveal_source: str = "seeded", seed: Optional[int] = None,
               commit: bool = False, pilot: bool = True, gate_reveal: bool = False,
               open_fold=None) -> Dict:
    """
    Incremental certified recovery with fold-wise sealed audits.

    ``n_folds`` is the total number of folds planted. With ``pilot=True`` the last
    one is the pilot fold, so the audit folds are 0..n_folds-2 and the audit level
    is alpha / (n_folds-1). With ``pilot=False`` every fold is an audit fold, the level
    is alpha / n_folds, and no power check is run (``audit_power`` is None).

    ``open_fold`` (optional) is a callable fold -> fold manifests (the shape of
    ``fold_manifests(manifests, fold)``), used to obtain the revealed fold, for example by
    escrow witnesses. It is called for the pilot (with index n_folds-1) and for each audit
    only after that audit's commitment is in the ledger. With ``open_fold=None`` the folds
    are taken from ``manifests``, as before.

    A certificate covers the audited fold and the folds still sealed at the commitment.
    ``opened_advantage`` reports, per score, the exact advantage of the released model on the
    folds opened earlier (``opened_before_release``: the pilot and the failed audits).

    Procedure: subtract the wave's stored contributions, then audit audit k (k = 1, 2,
    ...) on fold k-1. After audit k the next recovery block has length
    ``block * 2**(k-1)``, truncated so that the total recovery rounds never exceed
    ``max_rounds``. The loop stops at the first audit that is ISSUED with utility
    within ``max_drop``, when the audit folds run out, or when the round budget is spent.

    Guard-gated reveal (``gate_reveal=True``): a fold is opened only for a candidate
    whose validation accuracy already passes the guard (acc >= base_acc - max_drop, with
    base_acc the accuracy of ``fl.theta`` on ``val``; the guard always passes when
    ``val`` is None). A candidate that fails the guard is not audited and no fold is
    spent: it is counted in ``gated_skips`` and recovery continues. The recovery blocks
    are then indexed by the recovery steps taken, j = 1, 2, ..., with length
    ``block * 2**(j-1)``, and the loop ends at the first ISSUED audit (the release), when
    the audit folds run out, or when the round budget is spent. With ``gate_reveal=False``
    every candidate is audited and j equals k, so the procedure is as described above.
    ``attempts`` lists only the audits actually run.

    Unpowered wave: with ``pilot=True``, if the pilot fold does not flag the
    pre-unlearning model (``audit_power`` False), any certificate would be vacuous. The
    procedure is then skipped entirely: no subtraction, no recovery and no audit. The
    server goes straight to the exact retraining fallback, with ``unpowered=True``,
    ``certified_status`` "UNPOWERED", no attempts and ``recovery_rounds`` 0, and the
    decision is logged as a release note ``sealed_icr:unpowered_retrain``. Otherwise
    ``unpowered`` is False.

    Fallback: if the released model is not certified (no ISSUED audit, or utility
    rejected) or the wave is unpowered, the server retrains from the initial model on the
    retained clients. This is exact by lineage and carries no statistical certificate, so
    it is reported as status ``RETRAINED``. Its cost is added, so the worst case is
    ``max_rounds + T`` rounds, and ``rounds`` is the retraining cost alone when unpowered.

    Pilot reveals are logged in the ledger with the label ``PILOT_FOLD`` and do not
    count as audit repeats (see ``check_commit_before_reveal``).
    """
    if pilot and n_folds < 2:
        raise ValueError("pilot=True needs at least one audit fold besides the pilot")
    _check_folds(manifests, n_folds)
    n_audit = n_folds - 1 if pilot else n_folds
    f = copy.deepcopy(fl)
    T = f.round
    wave = list(wave)
    req = UnlearnRequest("client", client=wave[0], clients=wave)
    base_acc = accuracy(fl.theta, val, fl.model) if val is not None else None

    opened = {}                                      # manifests of the folds opened so far

    def reveal_of(fold):
        """Source of a fold's manifests, read by _reveal only after the commitment."""
        def read():
            opened[fold] = fold_manifests(manifests, fold) if open_fold is None else open_fold(fold)
            return opened[fold]
        return read

    audit_power = None
    if pilot:
        pre = _reveal(f, fl.theta, reveal_of(n_folds - 1), wave, PILOT_FOLD,
                      eps, alpha, seed, reveal_source)
        audit_power = pre.status == "REVOKED"
    unpowered = bool(pilot and audit_power is False)

    cost = {"bytes": 0.0, "flops": 0.0, "energy_j": 0.0, "rounds": 0}
    attempts, folds_used, done, active = [], [], 0, []
    gated_skips = 0
    if unpowered:
        # The pilot did not flag the pre-unlearning model, so a certificate would be vacuous:
        # no subtraction, recovery or audit is run and the release is the exact retraining.
        cert_status, certified, theta, reps = "UNPOWERED", False, None, None
    else:
        # Rank on the original stored updates: subtract removes the wave's entries.
        active = select_entangled(fl, wave, q)
        f.unlearn(req, "subtract")                   # no client cost
        theta, reps = f.theta.copy(), dict(f.reputations)
        k, j = 1, 0                                  # next audit fold + 1, recovery steps so far
        while True:
            acc = accuracy(theta, val, f.model) if val is not None else None
            ok = base_acc is None or acc >= base_acc - max_drop
            if gate_reveal and not ok:
                gated_skips += 1                     # candidate not audited, no fold spent
            else:
                fold = k - 1
                cert = _reveal(f, theta, reveal_of(fold), wave, fold, eps,
                               alpha / n_audit, seed, reveal_source)
                folds_used.append(fold)
                attempts.append({"audit": k, "fold": fold, "rounds": done, "status": cert.status,
                                 "val_acc": acc, "utility_ok": ok, "delta_upper": cert.delta_upper})
                if cert.status == "ISSUED" and ok:
                    break
                if k >= n_audit:
                    break
                k += 1
            j += 1
            blk = min(block * 2 ** (j - 1), max_rounds - done)
            if blk <= 0:
                break
            theta, reps, c = f._run_rounds(theta, reps, T + done, blk, active, "recover",
                                           f.seed + 1)
            for key in cost:
                cost[key] += c.get(key, 0)
            done += blk
        if attempts:
            last = attempts[-1]
            cert_status = last["status"]
            certified = cert_status == "ISSUED" and last["utility_ok"]
        else:
            cert_status, certified = "NOT_AUDITED", False     # every candidate failed the guard
    part = participation_counts(f, T)
    if certified:
        status, fallback = "ISSUED", False
        f.theta, f.reputations = theta.copy(), dict(reps)
        f.ledger.log_release(digest_array(theta), "sealed_icr")
    else:
        fallback, status = True, "RETRAINED"
        out = f.unlearn(req, "retrain")          # exact retraining on the retained clients
        for key in cost:
            cost[key] += out["cost"].get(key, 0)
        theta, reps = out["theta"], out["reputations"]
        if unpowered:
            f.ledger.log_release(digest_array(theta), "sealed_icr:unpowered_retrain")
    f.round = T + done
    if commit:
        fl.__dict__.update(f.__dict__)
    # folds opened before the released model's commitment: the pilot and the failed audits
    opened_before_release = (([n_folds - 1] if pilot else []) + folds_used[:-1]) if certified else []
    # No inference is needed on those folds: the verifier knows their pairs and coins.
    opened_advantage = realised_advantage(
        f.theta, [p for k_ in opened_before_release for c in wave for p in opened[k_][c]["pairs"]],
        f.model) if opened_before_release else None
    return {"status": status, "certified_status": cert_status, "fallback": fallback,
            "unpowered": unpowered,
            "theta": theta, "cost": cost, "rounds": cost["rounds"], "recovery_rounds": done,
            "attempts": attempts, "audit_power": audit_power, "targeted": q < 1.0,
            "model_hash": digest_array(theta), "n_recovery_clients": len(active),
            "participation": part, "folds_used": folds_used, "gated_skips": gated_skips,
            "opened_before_release": opened_before_release, "opened_advantage": opened_advantage}


def canary_scrub(theta: np.ndarray, model, pairs: List[Dict], lr: float = 2.0,
                 max_steps: int = 3000) -> np.ndarray:
    """
    Attack of a canary-aware operator that has seen the revealed pairs: gradient
    ascent on the in-twins until their mean loss is no longer below the mean loss of
    the ghosts, which removes the membership signal the audit measures.
    """
    if not pairs:
        return theta.copy()
    X_in = np.array([p["in"][0] for p in pairs])
    y_in = np.array([p["in"][1] for p in pairs])
    X_gh = np.array([p["ghost"][0] for p in pairs])
    y_gh = np.array([p["ghost"][1] for p in pairs])
    theta = theta.copy()
    for _ in range(max_steps):
        if per_sample_loss(theta, X_in, y_in, model).mean() >= \
                per_sample_loss(theta, X_gh, y_gh, model).mean():
            break
        theta = theta + lr * model.grad(theta, X_in, y_in)
    return theta


def adaptive_scrub_attack(fl: UnlearnableFL, wave: Sequence[str], manifests: Dict, n_folds: int,
                          sealed: bool, eps: float = 0.2, alpha: float = 0.05,
                          seed: Optional[int] = None, n_audits: int = 3) -> Dict:
    """
    An operator that never runs real recovery. It starts from the un-unlearned model
    and is audited ``n_audits`` times at level alpha / n_audits per audit. Sealed: audit
    k reveals fold k-1 (the manifests need at least n_audits folds). Unsealed: every
    audit reuses fold 0 (plant the manifests with one fold, so fold 0 holds all pairs).
    After each failed audit the operator scrubs the in-twins it has just seen. The model
    returned is the one audited last (no scrub after the final audit). ``folds_revealed``
    lists the folds the operator actually opened, so the caller can find the pairs that
    were never revealed. Works for canary and real-twin manifests alike.
    """
    if sealed and n_audits > n_folds:
        raise ValueError("sealed attack needs at least n_audits folds")
    _check_folds(manifests, n_folds)
    wave = list(wave)
    theta = fl.theta.copy()
    statuses, folds_revealed = [], []
    for k in range(1, n_audits + 1):
        fold = (k - 1) if sealed else 0
        fm = fold_manifests(manifests, fold)
        cert, _ = certify_model(theta, fm, wave, eps, alpha / n_audits,
                                reveal_source="seeded", seed=seed, model=fl.model)
        statuses.append(cert.status)
        folds_revealed.append(fold)
        if cert.status == "ISSUED" or k == n_audits:
            break
        revealed = [p for c in wave for p in fm[c]["pairs"]]
        theta = canary_scrub(theta, fl.model, revealed)
    return {"statuses": statuses, "final_status": statuses[-1], "theta": theta,
            "folds_revealed": sorted(set(folds_revealed))}


def per_client_alarm(theta: np.ndarray, manifests: Dict, wave: Sequence[str], model,
                     alpha: float = 0.05) -> Dict:
    """
    Per-client leakage alarm. For each client the sign of the margin difference of
    each of its pairs is a coin under the null (no memorised in-twin). A one-sided
    betting e-process tests whether the signs are biased towards the in-twin; the
    client is flagged at the Bonferroni level alpha / |wave|.
    """
    wave = list(wave)
    threshold = math.log(len(wave) / alpha)
    log_e, flagged = {}, []
    for c in wave:
        proc = OneSidedEProcess(m0=0.5, direction="above", strategy="mixture",
                                alpha=alpha / len(wave))
        for p in manifests[c]["pairs"]:
            z = 1 if pair_scores(theta, p, model)["margin"] > 0 else 0
            proc.update(z)
        log_e[c] = float(proc.log_e)
        if proc.log_e >= threshold:
            flagged.append(c)
    return {"log_e": log_e, "flagged": flagged, "any": bool(flagged)}


def partial_wave_theta(fl: UnlearnableFL, wave: Sequence[str], kept: Sequence[str],
                       seed_offset: int = 1) -> np.ndarray:
    """
    Model of an operator that honours the requests of the clients in ``wave`` but
    not those in ``kept``: it retrains without the other clients of the wave only.
    """
    f = copy.deepcopy(fl)
    kept = set(kept)
    to_unlearn = [c for c in wave if c not in kept]
    if not to_unlearn:
        return f.theta.copy()
    req = UnlearnRequest("client", client=to_unlearn[0], clients=to_unlearn)
    return f.unlearn(req, "retrain", seed_offset=seed_offset)["theta"]
