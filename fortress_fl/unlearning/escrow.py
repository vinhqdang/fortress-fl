"""
Shamir escrow of client canary seeds.

A client draws one secret seed (256 bits) that determines its canary pairs
(see ``canary.make_gaussian_pairs``). The seed is split with a (t, n) Shamir
scheme among witnesses, so that a revocation wave can still be audited when some
clients refuse or are offline: any t witnesses reconstruct the seed, the audit
manifest is regenerated from it, and its digest is checked against the committed
one. Fewer than t witnesses reveal nothing about the seed.
"""

import secrets
from typing import Callable, Dict, List, Tuple

PRIME = 2 ** 521 - 1          # Mersenne prime, larger than any 256-bit seed
SHARE_BYTES = 66              # one field element of 521 bits, rounded up


def share_secret(secret: int, n: int, t: int) -> List[Tuple[int, int]]:
    """Points (x, f(x)) for x = 1..n of a random degree t-1 polynomial f with f(0) = secret."""
    if not 1 <= t <= n:
        raise ValueError("need 1 <= t <= n")
    coeffs = [secret % PRIME] + [secrets.randbelow(PRIME) for _ in range(t - 1)]
    shares = []
    for x in range(1, n + 1):
        y = 0
        for a in reversed(coeffs):            # Horner evaluation
            y = (y * x + a) % PRIME
        shares.append((x, y))
    return shares


def reconstruct_secret(shares: List[Tuple[int, int]]) -> int:
    """Lagrange interpolation at 0 over the field of order PRIME."""
    if not shares:
        raise ValueError("no shares")
    xs = [x for x, _ in shares]
    if len(set(xs)) != len(xs):
        raise ValueError("duplicate share indices")
    secret = 0
    for i, (xi, yi) in enumerate(shares):
        num, den = 1, 1
        for j, xj in enumerate(xs):
            if j != i:
                num = (num * (-xj)) % PRIME
                den = (den * (xi - xj)) % PRIME
        secret = (secret + yi * num * pow(den, -1, PRIME)) % PRIME
    return secret


class SeedEscrow:
    """Threshold escrow: witness w holds one share of every deposited seed."""

    def __init__(self, witnesses: List[str], threshold: int):
        if not 1 <= threshold <= len(witnesses):
            raise ValueError("need 1 <= threshold <= number of witnesses")
        self.witnesses = list(witnesses)
        self.threshold = threshold
        self.store: Dict[str, Dict[str, Tuple[int, int]]] = {w: {} for w in self.witnesses}

    def deposit(self, client_id: str, seed: int) -> None:
        shares = share_secret(seed, len(self.witnesses), self.threshold)
        for w, share in zip(self.witnesses, shares):
            self.store[w][client_id] = share

    def recover(self, client_id: str, available: List[str]) -> int:
        """Reconstruct a client's seed from the shares of the available witnesses."""
        held = [w for w in available if w in self.store and client_id in self.store[w]]
        if len(held) < self.threshold:
            raise ValueError(f"{len(held)} shares available, threshold is {self.threshold}")
        return reconstruct_secret([self.store[w][client_id] for w in held])

    def share_bytes(self) -> int:
        """Total bytes held by all witnesses."""
        return SHARE_BYTES * sum(len(s) for s in self.store.values())


class FoldEscrow:
    """
    Fold-level threshold escrow. Each fold sub-seed of a client (``canary.fold_seed``) is
    shared on its own, so witnesses can release the shares of fold k without disclosing the
    other folds. A witness releases its share of fold k only once ``committed(k)`` holds,
    that is, once the ledger contains the operator's commitment for audit k.
    """

    def __init__(self, witnesses: List[str], threshold: int):
        if not 1 <= threshold <= len(witnesses):
            raise ValueError("need 1 <= threshold <= number of witnesses")
        self.witnesses = list(witnesses)
        self.threshold = threshold
        self.store: Dict[str, Dict[Tuple[str, int], Tuple[int, int]]] = \
            {w: {} for w in self.witnesses}
        self.released: List[Tuple[str, int]] = []

    def deposit(self, client_id: str, fold_seeds: Dict[int, int]) -> None:
        for fold, fseed in fold_seeds.items():
            shares = share_secret(fseed, len(self.witnesses), self.threshold)
            for w, share in zip(self.witnesses, shares):
                self.store[w][(client_id, fold)] = share

    def release(self, client_id: str, fold: int, available: List[str],
                committed: Callable[[int], bool]) -> int:
        """Reconstruct the sub-seed of one fold once its audit commitment is in the ledger."""
        if not committed(fold):
            raise PermissionError(f"no audit commitment for fold {fold} in the ledger")
        held = [w for w in available if w in self.store and (client_id, fold) in self.store[w]]
        if len(held) < self.threshold:
            raise ValueError(f"{len(held)} shares available, threshold is {self.threshold}")
        fseed = reconstruct_secret([self.store[w][(client_id, fold)] for w in held])
        self.released.append((client_id, fold))
        return fseed

    def share_bytes(self) -> int:
        """Total bytes held by all witnesses."""
        return SHARE_BYTES * sum(len(s) for s in self.store.values())


def new_seed() -> int:
    """A fresh 256-bit client seed from the OS entropy source."""
    return secrets.randbits(256)
