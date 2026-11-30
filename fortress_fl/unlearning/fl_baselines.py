"""
Federated-unlearning baselines for wave-level client removal.

Every baseline takes a trained ``UnlearnableFL`` ``fl`` (with stored updates, not yet
unlearned) and a wave of client ids, works on a deep copy, and returns a dict with

* ``theta``: the unlearned model,
* ``cost``: ``bytes``, ``flops``, ``energy_j`` and ``rounds`` accumulated from
  ``fl.cost.round_cost`` for every round in which retained clients compute fresh
  gradients (as ``UnlearnableFL._run_rounds`` charges them); reuse of stored
  updates is free,
* ``participation``: rounds in which each retained client computed a fresh gradient.

Retained clients of round t are the recorded participants of that round minus the
wave, with the stored aggregation weights renormalised over them.

* ``fedrecovery``: subtraction of the wave's weighted updates plus calibrated
  Gaussian noise (Zhang et al., IEEE TIFS 2023). No client computation.
* ``federaser``: stored updates reused, with the wave-free updates calibrated to the
  current model's gradient direction every ``calib_interval`` rounds (Liu et al.,
  IWQoS 2021), adapted to FedSGD.
* ``fedrecover``: exact fresh rounds at warm-up, periodic and final rounds, and an
  L-BFGS Hessian-vector approximation of every retained client's gradient in between
  (Cao et al., IEEE S&P 2023), adapted to FedSGD.
* ``sifu_lite``: a simplified re-implementation of the rollback-with-sensitivity-bound
  idea of SIFU (Fraboni et al.). It rolls back to the last checkpoint whose cumulative
  wave contribution stays below a budget zeta and retrains from there. It does not
  implement SIFU's Lipschitz-propagated bound, so zeta is a tunable budget rather than
  a certified one.

Common fidelity gaps: every baseline replays with the stored aggregation weights, runs
no re-detection of Byzantine clients, drops the sigma_dp noise of the training system,
and requires max_staleness=0 and store_updates=True. These requirements are documented
here and are not enforced by a guard.
"""

import copy
from typing import Dict, List, Optional, Sequence

import numpy as np

from .recovery import participation_counts
from .system import UnlearnableFL


def _zero_cost() -> Dict:
    return {"bytes": 0.0, "flops": 0.0, "energy_j": 0.0, "rounds": 0}


def _charge(fl: UnlearnableFL, cost: Dict, part: Dict[str, int], ids: List[str]) -> None:
    """Cost of one round in which the clients ``ids`` compute fresh gradients."""
    if not ids:
        return
    c = fl.cost.round_cost([len(fl.clients[i]["y"]) for i in ids], fl.dim,
                           fl.model.flops_per_sample)
    for k in ("bytes", "flops", "energy_j"):
        cost[k] += c[k]
    cost["rounds"] += 1
    for i in ids:
        part[i] = part.get(i, 0) + 1


def _retained(fl: UnlearnableFL, wave: Sequence[str], t: int) -> List[str]:
    ws = set(wave)
    return [c for c in fl.round_meta[t]["participants"] if c not in ws]


def _weights(fl: UnlearnableFL, t: int, ids: List[str]) -> np.ndarray:
    """Stored aggregation weights of ``ids`` renormalised (uniform if all zero)."""
    w = np.array([fl.round_meta[t]["weights"].get(c, 0.0) for c in ids], dtype=float)
    s = w.sum()
    return w / s if s > 0 else np.ones(len(ids)) / len(ids)


def _clip(fl: UnlearnableFL, g: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(g)
    return g * (fl.clip / n) if n > fl.clip else g


CURVATURE_TOL = 1e-8


def _valid_pair(s: np.ndarray, y: np.ndarray) -> bool:
    """Secant pair with positive curvature: s.y > 1e-8 * ||s|| * ||y||."""
    return float(s @ y) > CURVATURE_TOL * np.linalg.norm(s) * np.linalg.norm(y)


# ---------------------------------------------------------------------------
def fedrecovery(fl: UnlearnableFL, wave: Sequence[str], noise_mult: float = 0.05,
                seed: int = 0) -> Dict:
    """
    Remove the wave's stored weighted updates from the trained model (the 'subtract'
    operator of ``UnlearnableFL.unlearn``), then add Gaussian noise with per-coordinate
    standard deviation sigma = noise_mult * ||theta_T - theta_sub|| / sqrt(dim), so
    that the residual influence is masked by calibrated noise. No client computation.

    Fidelity gap: this subtracts the wave's stored weighted updates rather than the
    gradient residuals of the FedRecovery paper, and the noise is scaled by noise_mult
    instead of being calibrated to an (eps, delta) bound.
    """
    theta = fl.theta.copy()
    for t in range(1, fl.round + 1):
        meta = fl.round_meta[t]
        for c in wave:
            w = meta["weights"].get(c, 0.0)
            if w > 0 and c in fl.updates.get(t, {}):
                theta = theta + fl.lr * w * fl.updates[t][c]
    sigma = noise_mult * np.linalg.norm(fl.theta - theta) / np.sqrt(fl.dim)
    rng = np.random.default_rng(seed)
    theta = theta + rng.normal(0.0, sigma, fl.dim)
    return {"theta": theta, "cost": _zero_cost(), "participation": {}}


def federaser(fl: UnlearnableFL, wave: Sequence[str], calib_interval: int = 2) -> Dict:
    """
    Rebuild the model from the initial checkpoint with the retained clients' stored
    updates. In every ``calib_interval``-th round each retained client computes a
    fresh clipped gradient u'_c at the current model and its stored update g_c is
    replaced by ||g_c|| * u'_c / ||u'_c|| (direction from the current model, magnitude
    from the stored trajectory). Other rounds reuse the stored updates.

    Fidelity gap: adapted to FedSGD, so every round is replayed from the initial
    checkpoint and calibration happens only every calib_interval rounds; the original
    FedEraser calibrates periodic local multi-step training instead.
    """
    theta = fl.checkpoints[0][0].copy()
    cost, part = _zero_cost(), {}
    for t in range(1, fl.round + 1):
        R = _retained(fl, wave, t)
        if not R:
            continue
        w = _weights(fl, t, R)
        calib = t % calib_interval == 0
        fresh = {}
        if calib:
            _charge(fl, cost, part, R)
            fresh = {c: fl._local_update(c, theta) for c in R}
        agg = np.zeros(fl.dim)
        for wi, c in zip(w, R):
            g = fl.updates[t][c]
            if calib:
                nu = np.linalg.norm(fresh[c])
                u = np.zeros(fl.dim) if nu == 0 else np.linalg.norm(g) * fresh[c] / nu
            else:
                u = g
            agg += wi * u
        theta = theta - fl.lr * agg
    return {"theta": theta, "cost": cost, "participation": part}


def lbfgs_hvp(S: np.ndarray, Y: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    Compact L-BFGS approximation B v of a Hessian-vector product (Byrd, Nocedal and
    Schnabel, 1994). The columns of S (d x k) and Y (d x k) are secant pairs
    s_i = theta_i - theta'_i and y_i = g_i - g'_i. The initial matrix is
    gamma I with gamma = y_last.s_last / s_last.s_last, and
    B = gamma I - [gamma S, Y] M^{-1} [gamma S^T v; Y^T v] with
    M = [[gamma S^T S, L], [L^T, -D]], where L is the strictly lower triangular part
    of S^T Y and D its diagonal. Pairs without positive curvature
    (s.y <= 1e-8 ||s|| ||y||) are dropped, and gamma comes from the last kept pair.
    An empty buffer gives zeros. If the buffer is non-empty but no pair is kept, the
    identity is used (gamma = 1), so the result is v.
    """
    if S.shape[1] == 0:
        return np.zeros_like(v)
    keep = [i for i in range(S.shape[1]) if _valid_pair(S[:, i], Y[:, i])]
    if not keep:
        return np.array(v, dtype=float, copy=True)
    S, Y = S[:, keep], Y[:, keep]
    s, y = S[:, -1], Y[:, -1]
    gamma = float(y @ s / (s @ s))
    if not gamma > 0:
        return np.array(v, dtype=float, copy=True)
    SY = S.T @ Y
    L = np.tril(SY, -1)
    D = np.diag(np.diag(SY))
    M = np.block([[gamma * (S.T @ S), L], [L.T, -D]])
    P = np.hstack([gamma * S, Y])
    rhs = np.concatenate([gamma * (S.T @ v), Y.T @ v])
    z = np.linalg.lstsq(M, rhs, rcond=None)[0]
    return gamma * v - P @ z


def fedrecover(fl: UnlearnableFL, wave: Sequence[str], warmup: int = 5,
               correct_every: int = 10, final_tune: int = 5, buffer_size: int = 5) -> Dict:
    """
    Rebuild the model from the initial checkpoint with the retained clients only.
    Exact rounds (t <= warmup, t % correct_every == 0, or the last final_tune rounds)
    use fresh clipped gradients, and each such gradient yields a secant pair
    (s = theta - theta_orig_t, y = g_fresh - g_stored) kept in that client's buffer
    (last ``buffer_size`` pairs). Other rounds estimate
    g_c = g_stored + B_c (theta - theta_orig_t), with B_c = ``lbfgs_hvp`` on the
    client's buffer, and clip the estimate to ``fl.clip``. theta_orig_t is the model
    before round t in the original trajectory. Pairs without positive curvature are
    not stored (see ``lbfgs_hvp``).

    Fidelity gap: abnormality fixing of the original FedRecover is not implemented;
    the estimated gradients are clipped to fl.clip instead.
    """
    T = fl.round
    theta = fl.checkpoints[0][0].copy()
    cost, part = _zero_cost(), {}
    pairs: Dict[str, List] = {}
    for t in range(1, T + 1):
        R = _retained(fl, wave, t)
        if not R:
            continue
        w = _weights(fl, t, R)
        theta_orig = fl.checkpoints[t - 1][0]
        s_now = theta - theta_orig
        exact = t <= warmup or t % correct_every == 0 or t > T - final_tune
        fresh = {}
        if exact:
            _charge(fl, cost, part, R)
            for c in R:
                g = fl._local_update(c, theta)
                fresh[c] = g
                y_now = g - fl.updates[t][c]
                if np.linalg.norm(s_now) >= 1e-12 and _valid_pair(s_now, y_now):
                    pr = pairs.get(c, []) + [(s_now.copy(), y_now)]
                    pairs[c] = pr[-buffer_size:]
        agg = np.zeros(fl.dim)
        for wi, c in zip(w, R):
            if exact:
                g = fresh[c]
            else:
                g = fl.updates[t][c]
                pr = pairs.get(c, [])
                if pr:
                    S = np.column_stack([p[0] for p in pr])
                    Y = np.column_stack([p[1] for p in pr])
                    g = g + lbfgs_hvp(S, Y, s_now)
                g = _clip(fl, g)
            agg += wi * g
        theta = theta - fl.lr * agg
    return {"theta": theta, "cost": cost, "participation": part}


def sifu_lite(fl: UnlearnableFL, wave: Sequence[str], zeta: Optional[float] = None,
              noise_mult: float = 0.0, seed: int = 0, seed_offset: int = 3) -> Dict:
    """
    Simplified rollback-with-sensitivity-bound unlearning, after SIFU (Fraboni et al.).

    s_t = lr * sum_{c in wave} w_{c,t} ||g_{c,t}|| is the wave's contribution to round
    t and S_t = sum_{tau <= t} s_tau its cumulative size. The model is rolled back to
    t* = max{t : S_t <= zeta} (t* = 0 if none; zeta defaults to 0.1 * S_T), perturbed
    with Gaussian noise of sigma = noise_mult * zeta / sqrt(dim), and the remaining
    rounds are retrained on the retained clients with the wave's consent revoked.
    The retraining uses seed fl.seed + seed_offset (default 3), which is distinct from
    the reference retrainings (offsets 1 and 2) so that it does not share their draws.
    This is a simplified re-implementation: it does not include SIFU's
    Lipschitz-propagated bound on the residual influence, so zeta is a budget, not a
    certified quantity, and this gives no certification.
    """
    T = fl.round
    ws = list(wave)
    per_round = np.zeros(T + 1)
    for t in range(1, T + 1):
        meta = fl.round_meta[t]
        contrib = 0.0
        for c in ws:
            if c in fl.updates.get(t, {}):
                contrib += meta["weights"].get(c, 0.0) * np.linalg.norm(fl.updates[t][c])
        per_round[t] = fl.lr * contrib
    S = np.cumsum(per_round)
    if zeta is None:
        zeta = 0.1 * S[T]
    if zeta < 0:
        raise ValueError("zeta must be non-negative")
    t_star = int(np.max(np.where(S <= zeta)[0]))

    f = copy.deepcopy(fl)
    for c in ws:
        f.consent.revoke(c, {"kind": "client", "method": "sifu_lite"}, f.round)
    theta = fl.checkpoints[t_star][0].copy()
    sigma = noise_mult * zeta / np.sqrt(fl.dim)
    rng = np.random.default_rng(seed)
    theta = theta + rng.normal(0.0, sigma, fl.dim)
    reps = dict(fl.checkpoints[t_star][1])
    active = f.consent.active_clients()
    theta, reps, cost = f._run_rounds(theta, reps, t_star, T - t_star, active, "recover",
                                      f.seed + seed_offset)
    return {"theta": theta, "cost": cost, "participation": participation_counts(f, t_star),
            "t_star": t_star, "zeta": float(zeta)}
