"""
Pedersen commitments to gradients over secp256k1.

C = m*G + r*H, where m is the gradient digest interpreted as a scalar and r is a
uniform blinding factor. The commitment is hiding because r is uniform, and
binding under the discrete logarithm assumption because H is derived by hashing
a fixed label (nothing-up-my-sleeve), so nobody knows log_G(H).
"""

import hashlib
import secrets
from typing import Tuple

import numpy as np
from coincurve import PublicKey

N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
COMMITMENT_BYTES = 33


def _generator_g() -> PublicKey:
    return PublicKey.from_valid_secret((1).to_bytes(32, "big"))


def _generator_h() -> PublicKey:
    for ctr in range(1000):
        x = hashlib.sha256(b"FORTRESS-FL Pedersen H v1" + ctr.to_bytes(4, "big")).digest()
        try:
            return PublicKey(b"\x02" + x)
        except ValueError:
            continue
    raise RuntimeError("no valid point found for H")


G = _generator_g()
H = _generator_h()


def message_scalar(gradient: np.ndarray) -> int:
    """Scalar digest of a gradient (float32 wire format), never zero."""
    digest = hashlib.sha256(np.ascontiguousarray(gradient, dtype=np.float32).tobytes()).digest()
    m = int.from_bytes(digest, "big") % N
    return m if m != 0 else 1


def _mul(point: PublicKey, scalar: int) -> PublicKey:
    return point.multiply(scalar.to_bytes(32, "big"))


def commit_gradient(gradient: np.ndarray) -> Tuple[bytes, int]:
    """Commit to a gradient; returns (compressed commitment, blinding factor)."""
    r = secrets.randbelow(N - 1) + 1
    m = message_scalar(gradient)
    C = PublicKey.combine_keys([_mul(G, m), _mul(H, r)])
    return C.format(compressed=True), r


def verify_commitment(gradient: np.ndarray, commitment: bytes, r: int) -> bool:
    """Check that ``commitment`` opens to ``gradient`` with blinding factor ``r``."""
    if not (1 <= r < N):
        return False
    try:
        expected = PublicKey.combine_keys(
            [_mul(G, message_scalar(gradient)), _mul(H, r)]).format(compressed=True)
    except ValueError:
        return False
    return secrets.compare_digest(expected, bytes(commitment))
