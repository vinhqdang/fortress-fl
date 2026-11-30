"""
Backdoor-based probabilistic verification of client-level unlearning, in the style of
Athena (Sommer et al., PoPETs 2022). This is our re-implementation, not the authors'
code.

Before training, every client plants its own trigger on a fraction of its records
and relabels them to a client-specific target (``plant_triggers``). When the client
asks to be forgotten, the verifier checks whether the trigger's effect has gone.

For every client c of the wave, on the same trigger test rows (clean rows whose true
label differs from the target):

* ``q_before_c`` is the trigger success rate on the model before unlearning.
* ``rate_after_c`` is the trigger success rate on the unlearned model.
* ``p_value_c`` is a paired exact McNemar-style test. With b the rows where the trigger
  succeeded before and failed after, and c the rows that failed before and succeeded
  after, p_c = P(X >= b) for X ~ Binomial(b + c, 1/2), i.e. the one-sided exact test
  of 'the switch away from success is no more likely than the switch towards it'.
  p_c = 1 when b + c = 0.
* ``implanted_c``: with a reference model that never saw the wave (e.g. the retrain),
  the trigger is implanted when q_before_c - ref_rate_c >= 0.2, where ref_rate_c is the
  reference's success rate on the same rows (``implant_rule='reference'``). Without a
  reference, the fallback is q_before_c > 0.5 (``implant_rule='threshold'``).

The wave is 'deleted' by an intersection-union rule over the implanted clients only:
deleted iff at least one client is implanted and max_c p_c < alpha, taken over the
implanted clients c. A client whose trigger was never implanted has no power, and its
p-value (1 when b + c = 0) would otherwise deflate the deletion decision. Each implanted
client is tested at level alpha and no multiplicity correction is needed.

The previous pooled one-sample test (counts summed over the wave, against an estimated
q_before) is still returned under ``pooled`` for comparison.
"""

from typing import Dict, Optional, Tuple

import numpy as np
from scipy.stats import binomtest

from .verification import predict_proba

IMPLANT_MARGIN = 0.2
THRESHOLD_IMPLANT = 0.5


def plant_triggers(clients, frac: float = 0.2, n_trigger: int = 10, value: float = 3.0,
                   seed: int = 0) -> Dict[str, Dict]:
    """
    Give every client its own trigger: ``n_trigger`` feature positions (excluding the
    bias column), each set to +value or -value at random, and a random target label.
    A random ``frac`` of the client's records is stamped and relabelled, in place on
    copies of c['X'] and c['y'] (as ``data.add_backdoor`` does). Returns the trigger
    of every client, keyed by client id.
    """
    rng = np.random.default_rng(seed)
    triggers = {}
    for c in clients:
        n, d = c["X"].shape
        pos = rng.choice(d - 1, size=n_trigger, replace=False)
        vals = value * rng.choice([-1.0, 1.0], size=n_trigger)
        target = float(rng.random() < 0.5)
        m = max(1, int(frac * n))
        idx = rng.choice(n, m, replace=False)
        c["X"] = c["X"].copy()
        c["y"] = c["y"].copy()
        c["X"][np.ix_(idx, pos)] = vals
        c["y"][idx] = target
        triggers[c["id"]] = {"pos": pos, "val": vals, "target": target, "idx": idx}
    return triggers


def _trigger_hits(theta, model, X_clean, y_clean, trigger: Dict) -> np.ndarray:
    """
    Per-row success indicators of the trigger on the clean inputs whose true label
    differs from the target (the same rows for every model).
    """
    keep = np.asarray(y_clean) != trigger["target"]
    X = np.array(X_clean[keep], dtype=float, copy=True)
    if len(X) == 0:
        return np.zeros(0, dtype=bool)
    X[:, trigger["pos"]] = trigger["val"]
    pred = (predict_proba(theta, X, model) > 0.5).astype(float)
    return pred == trigger["target"]


def trigger_success(theta, model, X_clean, y_clean, trigger: Dict) -> Tuple[int, int]:
    """
    Stamp the trigger on the clean inputs whose true label differs from the target,
    and count how many are classified as the target. Returns (k, n).
    """
    hits = _trigger_hits(theta, model, X_clean, y_clean, trigger)
    return int(hits.sum()), len(hits)


def _paired_mcnemar(hits_before: np.ndarray, hits_after: np.ndarray):
    """(b, c, p) with p = P(X >= b), X ~ Binomial(b + c, 1/2); p = 1 if b + c = 0."""
    b = int(np.sum(hits_before & ~hits_after))
    c = int(np.sum(~hits_before & hits_after))
    if b + c == 0:
        return b, c, 1.0
    return b, c, float(binomtest(b, b + c, 0.5, alternative="greater").pvalue)


def _pooled(kb: int, nb: int, ka: int, na: int, alpha: float) -> Dict:
    """The earlier pooled test: H0 'success probability >= q_before' vs 'lower'."""
    if nb == 0 or na == 0:
        return {"q_before": kb / nb if nb else float("nan"),
                "rate_after": ka / na if na else float("nan"),
                "p_value": 1.0, "deleted": False}
    q_before = kb / nb
    p = binomtest(ka, na, q_before, alternative="less").pvalue
    return {"q_before": float(q_before), "rate_after": float(ka / na),
            "p_value": float(p), "deleted": bool(p < alpha)}


def athena_verify(theta_after, theta_before, model, test: Dict, triggers: Dict[str, Dict],
                  alpha: float = 0.05, reference_theta: Optional[np.ndarray] = None) -> Dict:
    """
    Verify the deletion of the wave whose triggers are ``triggers`` (client id ->
    trigger). For every client, the paired exact test (see the module docstring) runs on
    the same trigger rows before and after unlearning. The wave is deleted iff some client
    is implanted and the largest p-value among the implanted clients is below alpha.

    ``reference_theta`` is a model that never saw the wave (e.g. a retrain). When given,
    a client counts as implanted if its q_before exceeds the reference success rate by at
    least IMPLANT_MARGIN; otherwise the threshold q_before > 0.5 is used.

    Returns a dict with
      clients      client id -> {q_before, rate_after, p_value, implanted, b, c, n,
                                 ref_rate}
      deleted      wave decision: n_implanted > 0 and max_p < alpha (False without an
                   implanted client)
      max_p        largest p-value over the implanted clients (NaN if none is implanted)
      n_implanted  number of clients whose trigger is implanted
      implant_rule 'reference' or 'threshold'
      pooled       the earlier pooled one-sample test, for comparison
    """
    per: Dict[str, Dict] = {}
    kb = nb = ka = na = 0
    for cid, tr in triggers.items():
        hb = _trigger_hits(theta_before, model, test["X"], test["y"], tr)
        ha = _trigger_hits(theta_after, model, test["X"], test["y"], tr)
        kb, nb = kb + int(hb.sum()), nb + len(hb)
        ka, na = ka + int(ha.sum()), na + len(ha)
        b, c, p = _paired_mcnemar(hb, ha)
        q = float(hb.mean()) if len(hb) else float("nan")
        rate = float(ha.mean()) if len(ha) else float("nan")
        if reference_theta is not None:
            hr = _trigger_hits(reference_theta, model, test["X"], test["y"], tr)
            ref = float(hr.mean()) if len(hr) else float("nan")
            implanted = bool(q - ref >= IMPLANT_MARGIN)
        else:
            ref = None
            implanted = bool(q > THRESHOLD_IMPLANT)
        per[cid] = {"q_before": q, "rate_after": rate, "p_value": p,
                    "implanted": implanted, "b": b, "c": c, "n": len(hb), "ref_rate": ref}
    imp_ps = [v["p_value"] for v in per.values() if v["implanted"]]
    n_implanted = len(imp_ps)
    max_p = float(max(imp_ps)) if imp_ps else float("nan")
    return {"clients": per,
            "deleted": bool(n_implanted > 0 and max_p < alpha),
            "max_p": max_p,
            "n_implanted": n_implanted,
            "implant_rule": "reference" if reference_theta is not None else "threshold",
            "pooled": _pooled(kb, nb, ka, na, alpha)}
