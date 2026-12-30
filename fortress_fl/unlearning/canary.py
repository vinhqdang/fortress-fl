"""
Paired ghost canaries for federated unlearning audits.

Each client privately draws m twin pairs of exchangeable random-label records
before training and commits to the manifest. A fair coin decides which twin
joins the client's training data; the other (the ghost) is never used. After a
revocation wave the verifier compares how the released model scores the in-twin
and its ghost. If the revoked clients' influence has been removed, the sign of
that difference is a fair coin, which is the exact null used by VOUCH
(Dang, Machine Learning, 2026) and by the e-process verifier called below.
"""

import hashlib
import json
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .models import sigmoid as _sigmoid


def _twin(rng, dim, scale):
    x = rng.normal(0.0, scale, size=dim)
    x[-1] = 1.0                      # bias column of the feature map
    return x, float(rng.random() < 0.5)


def _twin_crossover(rng, X):
    """Features mixed per coordinate from two random real records, random label:
    in-distribution canaries that an outlier detector cannot single out."""
    a, b = X[rng.integers(len(X))], X[rng.integers(len(X))]
    x = np.where(rng.random(len(a)) < 0.5, a, b).astype(float)
    x[-1] = 1.0
    return x, float(rng.random() < 0.5)


def _draw_pairs(rng, m: int, dim: int, scale: float, kind: str = "gaussian",
                real_X=None) -> Tuple[List[Dict], List]:
    """Draw m twin pairs; returns the pairs and the in-twins (features, label)."""
    pairs, twins = [], []
    for _ in range(m):
        if kind == "crossover":
            a = _twin_crossover(rng, real_X)
            b = _twin_crossover(rng, real_X)
        else:
            a = _twin(rng, dim, scale)
            b = _twin(rng, dim, scale)
        coin = int(rng.random() < 0.5)
        inn, gho = (a, b) if coin == 0 else (b, a)
        pairs.append({"in": (inn[0], inn[1]), "ghost": (gho[0], gho[1])})
        twins.append(inn)
    return pairs, twins


def make_gaussian_pairs(seed: int, m: int, dim: int, scale: float) -> List[dict]:
    """
    The gaussian canary pairs of a client, regenerated from its seed alone (the
    draw sequence is twin a, twin b, coin, per pair, from ``default_rng(seed)``).
    """
    pairs, _ = _draw_pairs(np.random.default_rng(seed), m, dim, scale)
    return pairs


def fold_seed(seed: int, fold: int) -> int:
    """
    256-bit sub-seed of one fold of a client: SHA-256 over a domain tag, the client seed
    (66 big-endian bytes) and the fold index (4 big-endian bytes). Knowing the sub-seed of
    fold k reveals nothing about the pairs of the other folds.
    """
    body = b"FORTRESS-FL fold seed v1" + seed.to_bytes(66, "big") + fold.to_bytes(4, "big")
    return int.from_bytes(hashlib.sha256(body).digest(), "big")


def make_fold_pairs(fseed: int, n_pairs: int, dim: int, scale: float) -> List[Dict]:
    """The gaussian pairs of one fold, regenerated from the fold sub-seed alone."""
    pairs, _ = _draw_pairs(np.random.default_rng(fseed), n_pairs, dim, scale)
    return pairs


def _pairs_digest(pairs: List[Dict]) -> str:
    return hashlib.sha256(json.dumps(
        [[p["in"][0].round(6).tolist(), p["in"][1], p["ghost"][0].round(6).tolist(),
          p["ghost"][1]] for p in pairs]).encode()).hexdigest()


FOLD_SALT = 7919


def pilot_count(m: int, n_folds: int, pilot_frac) -> int:
    """
    Number of pilot pairs of a client with m pairs: max(1, ceil(pilot_frac * m)). Returns 0
    when ``pilot_frac`` is None. Raises ValueError unless 0 < pilot_frac < 1, n_folds >= 2
    and every one of the n_folds-1 audit folds gets at least one of the other m - n_pilot pairs.
    """
    if pilot_frac is None:
        return 0
    if not 0 < pilot_frac < 1:
        raise ValueError("pilot_frac must be None or strictly between 0 and 1")
    if n_folds < 2:
        raise ValueError("pilot_frac needs n_folds >= 2 (one pilot and one audit fold)")
    n_pilot = max(1, math.ceil(pilot_frac * m))
    if m - n_pilot < n_folds - 1:
        raise ValueError(f"{m} pairs with pilot_frac={pilot_frac} leave fewer than "
                         f"{n_folds - 1} pairs for the audit folds")
    return n_pilot


def fold_base(m: int, n_folds: int, pilot_frac=None) -> np.ndarray:
    """
    Fold labels before the secret shuffle. Without a pilot: [i % n_folds]. With
    ``pilot_frac``: n_pilot entries equal to the pilot fold n_folds-1, then the remaining
    pairs spread as evenly as possible over the audit folds 0..n_folds-2.
    """
    n_pilot = pilot_count(m, n_folds, pilot_frac)
    if pilot_frac is None:
        return np.arange(m) % n_folds
    return np.concatenate([np.full(n_pilot, n_folds - 1, dtype=int),
                           np.arange(m - n_pilot) % (n_folds - 1)])


def _fold_labels(key, m: int, n_folds: int, pilot_frac=None) -> np.ndarray:
    """
    Balanced fold labels for m pairs: a uniform random permutation of [i % n_folds],
    drawn from ``key`` (the client's secret seed, with a fixed salt). Fold sizes differ
    by at most one, and nobody without the seed knows which pair is in which fold.
    With ``pilot_frac`` the pilot fold n_folds-1 gets max(1, ceil(pilot_frac * m)) pairs
    and the rest are split over the audit folds (see ``fold_base``); the same permutation
    of the labels is drawn from ``key``.
    """
    rng = np.random.default_rng(key)
    return rng.permutation(fold_base(m, n_folds, pilot_frac))


def _assign_folds(pairs: List[Dict], labels) -> None:
    for p, f in zip(pairs, labels):
        p["fold"] = int(f)


def _manifest(pairs: List[Dict], n_folds: int) -> Dict:
    return {"pairs": pairs, "sha256": _pairs_digest(pairs), "n_folds": n_folds,
            "fold_sha256": [_pairs_digest([p for p in pairs if p["fold"] == f])
                            for f in range(n_folds)]}


def plant_canaries(clients: List[Dict], pairs_per_client: int, dim: int,
                   seed: int = 0, scale: float = 1.0, kind: str = "gaussian",
                   seeds: Dict[str, int] = None, n_folds: int = 1,
                   pilot_frac=None, fold_seeded: bool = False) -> Dict[str, Dict]:
    """
    Append the in-twin of every pair to its client's data and return the
    per-client manifests (kept by the client; only their digest is published).

    ``seeds`` gives each client a private seed for its canaries (gaussian canaries
    can then be regenerated by ``regenerate_manifest``, which is what escrow relies
    on). Crossover canaries depend on the client's real records and cannot be
    regenerated from a seed alone. The pairs are split into ``n_folds`` balanced folds by
    a secret random labelling derived from the same seed (``_fold_labels``), so the fold
    of a pair is unknown to anyone without the seed. The manifest carries a digest per
    fold, so each fold can be revealed separately. With ``n_folds=1`` every pair is in
    fold 0. With ``pilot_frac`` the last fold is a pilot of max(1, ceil(pilot_frac * m))
    pairs and the other folds are the audit folds (see ``pilot_count``).
    With ``fold_seeded`` (gaussian canaries and seeds only) each fold is instead drawn from
    its own sub-seed (see ``fold_seeded_manifest``), so one fold can be regenerated alone.
    """
    if n_folds < 1:
        raise ValueError("n_folds must be at least 1")
    pilot_count(pairs_per_client, n_folds, pilot_frac)     # validate before any client changes
    if fold_seeded and (kind != "gaussian" or seeds is None):
        raise ValueError("fold_seeded needs kind='gaussian' and per-client seeds")
    manifests = {}
    for c in clients:
        if fold_seeded:
            # each fold's pairs come from that fold's own sub-seed (see fold_seeded_manifest)
            man = fold_seeded_manifest(seeds[c["id"]], pairs_per_client, dim, scale, n_folds,
                                       pilot_frac)
            twins = [p["in"] for p in man["pairs"]]
            c["X"] = np.vstack([c["X"], np.array([t[0] for t in twins])])
            c["y"] = np.concatenate([c["y"], np.array([t[1] for t in twins])])
            if "latent" in c:
                c["latent"] = np.concatenate([c["latent"], -np.ones(len(twins), int)])
            c["n_canary"] = pairs_per_client
            manifests[c["id"]] = man
            continue
        if seeds is not None:
            rng = np.random.default_rng(seeds[c["id"]])
            fold_key = [seeds[c["id"]], FOLD_SALT]
        else:
            rng = np.random.default_rng([seed, int(c["id"][1:])])
            fold_key = [seed, int(c["id"][1:]), FOLD_SALT]
        real_X = c["X"].copy()
        pairs, twins = _draw_pairs(rng, pairs_per_client, dim, scale, kind, real_X)
        Xin = [t[0] for t in twins]
        yin = [t[1] for t in twins]
        c["X"] = np.vstack([c["X"], np.array(Xin)])
        c["y"] = np.concatenate([c["y"], np.array(yin)])
        if "latent" in c:
            c["latent"] = np.concatenate([c["latent"], -np.ones(len(Xin), int)])
        c["n_canary"] = pairs_per_client
        _assign_folds(pairs, _fold_labels(fold_key, len(pairs), n_folds, pilot_frac))
        manifests[c["id"]] = _manifest(pairs, n_folds)
    return manifests


def regenerate_manifest(seed: int, m: int, dim: int, scale: float = 1.0,
                        n_folds: int = 1, pilot_frac=None) -> Dict:
    """The manifest ``plant_canaries`` produced for a client with this gaussian seed."""
    pairs = make_gaussian_pairs(seed, m, dim, scale)
    _assign_folds(pairs, _fold_labels([seed, FOLD_SALT], len(pairs), n_folds, pilot_frac))
    return _manifest(pairs, n_folds)


def fold_seeded_manifest(seed: int, m: int, dim: int, scale: float = 1.0, n_folds: int = 1,
                         pilot_frac=None) -> Dict:
    """
    Manifest of a client whose fold f is drawn from its own sub-seed ``fold_seed(seed, f)``.
    Fold f holds as many pairs as there are entries equal to f in ``fold_base``. The pairs
    are listed fold by fold, and each pair carries its fold, so the digest of fold f can be
    checked from that fold's sub-seed alone.
    """
    counts = np.bincount(fold_base(m, n_folds, pilot_frac), minlength=n_folds)
    pairs = []
    for f in range(n_folds):
        fp = make_fold_pairs(fold_seed(seed, f), int(counts[f]), dim, scale)
        for p in fp:
            p["fold"] = f
        pairs += fp
    return _manifest(pairs, n_folds)


def fold_manifests(manifests: Dict[str, Dict], fold: int) -> Dict[str, Dict]:
    """Copy of the manifests keeping only the pairs of one fold (other keys kept)."""
    return {cid: {**m, "pairs": [p for p in m["pairs"] if p["fold"] == fold]}
            for cid, m in manifests.items()}


def commit_manifests(manifests: Dict[str, Dict]) -> Dict[str, str]:
    return {cid: m["sha256"] for cid, m in manifests.items()}


def _logit(theta, x, model=None):
    return float(x @ theta) if model is None else float(model.logit(theta, x[None, :])[0])


def pair_scores(theta: np.ndarray, pair: Dict, model=None) -> Dict[str, float]:
    """
    Score differences D = s(in) - s(ghost) for the declared score class. The 'loss'
    score is the logistic loss (lower for a memorised record, so D<0 signals leakage)
    and 'margin' is the signed logit margin (higher for a memorised record, D>0). The
    verifier tests both directions, so the sign convention does not affect validity.
    """
    out = {}
    for name in ("loss", "margin"):
        s = []
        for key in ("in", "ghost"):
            x, y = pair[key]
            z = _logit(theta, x, model)
            if name == "loss":
                p = float(np.clip(_sigmoid(np.array(z)), 1e-12, 1 - 1e-12))
                s.append(-(y * np.log(p) + (1 - y) * np.log(1 - p)))
            else:
                s.append((2 * y - 1) * z)
        out[name] = s[0] - s[1]
    return out


def cohort_diffs(theta: np.ndarray, manifests: Dict[str, Dict],
                 client_ids: Sequence[str], model=None,
                 revealed: Dict[str, Sequence[int]] = None, missing: str = "worst"
                 ) -> List[Dict[str, float]]:
    """
    Score differences for the committed cohort. ``revealed`` lists, per client, the
    indices of pairs the client actually opened. A committed pair that is not opened
    is scored as the worst case (the in-twin looks memorised, D>0) when
    ``missing="worst"``, so withholding ghosts can only hurt the revoking client; with
    ``missing="drop"`` it is skipped, which is exploitable (see the cherry-pick attack).
    """
    out = []
    for cid in client_ids:
        pairs = manifests[cid]["pairs"]
        idx = range(len(pairs)) if revealed is None else revealed.get(cid, [])
        shown = set(idx)
        for i, p in enumerate(pairs):
            if i in shown:
                out.append(pair_scores(theta, p, model))
            elif missing == "worst":
                out.append({"loss": 1e6, "margin": 1e6})
    return out
