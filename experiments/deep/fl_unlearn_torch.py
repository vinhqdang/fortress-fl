#!/usr/bin/env python3
"""
Federated unlearning with real-record leakage: PyTorch experiment harness.

Single self-contained script. It builds a federated CIFAR-10 or FEMNIST
population, plants paired ghost canaries (and optionally real-record twins),
trains the original federation, runs the unlearning operators for a revocation
wave, audits every model with VOUCH certificates and with an independent
U-LiRA-style client-level membership test, and writes one CSV row per
(seed, model).

Run on CPU smoke test:
    python fl_unlearn_torch.py --smoke --seeds 0 --rounds 4 --shadows 3

Run on Colab (T4):
    python fl_unlearn_torch.py --dataset cifar10 --real-twins --seeds 0 1 2
    python fl_unlearn_torch.py --dataset femnist --real-twins --seeds 0 1 2

Adaptations and approximations (read before interpreting results):
  * federaser: this is a FedEraser-style adaptation, not the original code. The
    unlearned trajectory starts from the initial model and visits only every
    --calib-interval-th round of the original run. At each visited round the
    retained clients retrain locally for max(1, local_epochs // 2) epochs from
    the current model. Their weighted update direction is rescaled to the stored
    norm of the original retained aggregate. Client rounds are charged only for
    these calibration rounds.
  * fedrecovery is an approximation: subtract plus isotropic Gaussian noise with
    sigma = fr_sigma * ||global_T - subtracted|| / sqrt(dim). It is not the
    calibrated mechanism of the original FedRecovery paper.
  * Participation coins are blake2b hashes of (seed, round, client), so removing
    clients does not change other clients' coins. The minimum-participant
    fill-up draws from the remaining active clients in hash order.
  * Local shuffling is seeded per (seed, round, client), so retrain reproduces
    every retained client's local run exactly.
  * The wave is a seeded random sample of the clients that participated at
    least once in the original run. Wave ids are printed to the log.
  * Canary ghosts and in-twins come from a pool that is disjoint from every
    client's training data and from the test/validation splits. Client c uses a
    disjoint slice of 2m pool images. A run stops if the pool is too small
    (unless --smoke). Ghost images are hash-checked against all training images.
  * Reveal order for VOUCH. By default (--reveal salted) the reveal seed for
    each audit is a keyed blake2b hash of (seed, audit tag) under a secret salt
    drawn from os.urandom at the start of the run. The SHA-256 of the salt is
    printed at start. The salt is written to <out>_reveal.json only after all
    audits, so the reveal order is fixed by the commitment. With --reveal local,
    VOUCH draws the order from OS entropy and the reveal is not reproducible.
  * CIFAR CNN size. --cnn large is the stated layers with fc256 on the 8x8 map
    (about 2.2M parameters). --cnn small (default) puts an adaptive 2x2 pool
    before fc256 and has 227,146 parameters. The exact count is written to n_params.
  * Canary repeats. --canary-repeat R duplicates each in-twin canary R times in
    the client's training set. The canary audit still uses each pair once.
  * Storage. Only the wave's float16 deltas, their aggregation weights, and a
    per-round scalar norm of the retained aggregate are kept. These are all that
    the operators read.
  * U-LiRA. Per-record Gaussians are fit on the shadow models. Out-shadow
    threshold is the 95th percentile of leave-one-out out-shadow mean LRs. For
    out-shadow j the out-group fit excludes j. Targets and in-shadows use fits
    on all shadows. With few shadows the per-record variances are dominated by
    the floor, so the test reduces to a pooled-variance mean-shift test.
  * Real-record twins. A fraction --real-frac (0.2) of each client's real records
    is drawn at random and paired consecutively. A fair coin picks the trained
    twin. The other is withheld from training and used as the ghost. The real
    twin audit is a fixed post-hoc audit at level alpha for every model. Only
    the canary audit drives the ICR stopping rule.
  * ICR. Audit k is at level alpha/(k(k+1)) when folds=1, so the levels sum to
    at most alpha. With folds>1 it uses fold k-1 at level alpha/folds. A block is
    released only if its canary audit is ISSUED and its validation accuracy is at
    least the original model's validation accuracy minus --max-drop (default
    0.03). Otherwise recovery continues, up to --r-max rounds or the folds. If no
    block passes, ICR falls back to the exact retrained model (the same model as
    the retrain row for this seed). Its client rounds are charged to icr, its
    status is RETRAINED, and fallback=1. Validation data is used for the guard,
    never the test split.
  * icr_sealed (--sealed-folds F >= 2, method icr_sealed). The same recovery loop
    with fold-wise sealed audits. Each client's canary pairs get a balanced fold
    labelling from a seeded permutation, and fold F-1 is the pilot. With
    --sealed-pilot-frac p the pilot holds max(1, ceil(p*m)) pairs of each client's m
    and the audit folds share the rest evenly; without it the pilot is the same
    labelling as before. The pilot audits the pre-unlearning model at level alpha. If
    it is not REVOKED the wave is UNPOWERED: no subtraction, recovery or audit is run,
    and the exact retrained model is released with status_canary UNPOWERED and
    fallback=1. Otherwise audit k reveals fold k-1 only, at level alpha/(F-1). Recovery
    blocks grow as --sealed-block * 2**(j-1) rounds for the j-th recovery step, capped
    by --sealed-r-max in total. A block is released under the same rule as icr, and if no
    audit passes the retrained model is released as in icr. With --sealed-gate 1 a fold
    is opened only for a candidate whose validation accuracy passes the guard. A
    candidate that fails it is not audited and spends no fold: recovery continues, the
    skip is counted as gated_skips, and the loop ends at the first released block, when
    the folds run out, or when the round budget is spent. With --sealed-gate 0 every
    candidate is audited, as in icr.
  * Gate. gated = 1 iff status_canary == ISSUED and utility_ok, applied the same
    way to every method. utility_ok = val_acc >= original val_acc - max_drop.
  * Determinism. CPU runs are bit-reproducible with the settings below. On GPU,
    cuDNN and atomic-add kernels can still differ slightly between runs. The
    deterministic flags use warn_only, so ops without a deterministic variant
    run with a warning.
  * The output CSV is rewritten after each seed with all rows so far, not
    appended to a file from an earlier run.
  * Stages. --stage targets trains the original and the operators and saves their
    phi on the wave's real records to <out>_s<seed>_targets_phi.npz. --stage shadows
    --shadow-ids i j trains only those shadow pairs and saves <out>_s<seed>_shadows_
    <ids>.npz. Both record a hash of the record set and of the configuration.
    combine_ulira.py fills the U-LiRA columns from these files and must give the same
    numbers as --stage all. Shadows do not retrain the original: its validation
    accuracy comes from the targets file, so utility_ok and gated of shadow rows are
    filled by combine_ulira.py.
  * --amp runs local training and evaluation under fp16 autocast with a GradScaler on
    CUDA. It changes numerics and is off by default. On CPU it has no effect.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for deterministic CUDA

import argparse
import contextlib
import csv
import hashlib
import json
import math
import sys
import tarfile
import time
import urllib.request
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)

try:
    from vouch.verify import VouchConfig, VouchVerifier
    _VOUCH_ERROR: Optional[ImportError] = None
except ImportError as exc:  # the stats helpers (combine_ulira.py) do not need VOUCH
    VouchConfig = VouchVerifier = None
    _VOUCH_ERROR = exc


def _require_vouch() -> None:
    if VouchVerifier is None:
        raise SystemExit(
            "The 'vouch' package is required. Install it with:\n"
            "  pip install git+https://github.com/vinhqdang/VOUCH-Verifiable-Online-"
            "Unlearning-Certification-via-Hypothesis-betting.git"
        ) from _VOUCH_ERROR

FEMNIST_URL = "https://storage.googleapis.com/tff-datasets-public/fed_emnist.tar.bz2"
CIFAR_MEAN = np.array([0.4914, 0.4822, 0.4465], np.float32)
CIFAR_STD = np.array([0.2470, 0.2435, 0.2616], np.float32)
DATASETS = {
    "cifar10": {"n_classes": 10, "shape": (3, 32, 32), "clients": 100},
    "femnist": {"n_classes": 62, "shape": (1, 28, 28), "clients": 200},
}
CSV_COLUMNS = [
    "dataset", "seed", "method", "status_canary", "delta_upper_canary", "alpha_level",
    "status_real", "delta_upper_real", "ulira_mean_lr", "ulira_frac_pos",
    "ulira_leaky", "acc", "client_rounds", "bytes", "n_params", "n_clients",
    "wave_size", "m", "folds", "reveal_mode",
    "val_acc", "utility_ok", "gated", "fallback",
]
BYTES_OVERHEAD = 33  # commitment bytes per participation


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
class CifarCNN(nn.Module):
    """conv32-conv64-pool-conv128-pool-fc256-fc10, with a flatten of the 8x8x128 map
    for size "large" (about 2.2M parameters), or an adaptive 2x2 average pool before
    fc256 for size "small" (227,146 parameters, the default)."""

    def __init__(self, n_classes: int = 10, size: str = "small"):
        super().__init__()
        if size not in ("small", "large"):
            raise ValueError(f"unknown CIFAR CNN size {size!r}")
        self.c1 = nn.Conv2d(3, 32, 3, padding=1)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1)
        self.c3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.adapt = nn.AdaptiveAvgPool2d(2) if size == "small" else None
        self.f1 = nn.Linear(128 * 2 * 2 if size == "small" else 128 * 8 * 8, 256)
        self.f2 = nn.Linear(256, n_classes)

    def forward(self, x):
        x = F.relu(self.c1(x))
        x = self.pool(F.relu(self.c2(x)))
        x = self.pool(F.relu(self.c3(x)))
        if self.adapt is not None:
            x = self.adapt(x)
        return self.f2(F.relu(self.f1(x.flatten(1))))


class FemnistCNN(nn.Module):
    """conv32-conv64-pool-fc128-fc62."""

    def __init__(self, n_classes: int = 62):
        super().__init__()
        self.c1 = nn.Conv2d(1, 32, 3, padding=1)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.f1 = nn.Linear(64 * 14 * 14, 128)
        self.f2 = nn.Linear(128, n_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.c2(F.relu(self.c1(x)))))
        return self.f2(F.relu(self.f1(x.flatten(1))))


def make_model(dataset: str, cnn: str = "small") -> nn.Module:
    """``cnn`` only affects CIFAR-10. FEMNIST always uses FemnistCNN for both values."""
    k = DATASETS[dataset]["n_classes"]
    return CifarCNN(k, cnn) if dataset == "cifar10" else FemnistCNN(k)


# ----------------------------------------------------------------------------
# Deterministic hashing for participation and local shuffling
# ----------------------------------------------------------------------------
def _h64(*parts) -> int:
    s = "|".join(str(p) for p in parts).encode()
    return int.from_bytes(hashlib.blake2b(s, digest_size=8).digest(), "big")


def coin(seed: int, t: int, c: int) -> float:
    return _h64(seed, "part", t, c) / 2.0 ** 64


def shuffle_seed(seed: int, t: int, c: int) -> int:
    return _h64(seed, "shuf", t, c) % (2 ** 32)


def participants(seed: int, t: int, active: Sequence[int], p: float, min_part: int) -> List[int]:
    base = [c for c in active if coin(seed, t, c) < p]
    need = min(min_part, len(active))
    if len(base) < need:
        in_base = set(base)
        extra = sorted((c for c in active if c not in in_base), key=lambda c: coin(seed, t, c))
        base = base + extra[: need - len(base)]
    return sorted(base)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def _find(root: str, name: str) -> Optional[str]:
    for d, _, files in os.walk(root):
        if name in files:
            return os.path.join(d, name)
    return None


def _safe_extract(tar_path: str, dest: str) -> None:
    dest_real = os.path.realpath(dest)
    with tarfile.open(tar_path, "r:bz2") as tf:
        for m in tf.getmembers():
            target = os.path.realpath(os.path.join(dest, m.name))
            if target != dest_real and not target.startswith(dest_real + os.sep):
                raise RuntimeError(f"unsafe path in archive: {m.name}")
        if hasattr(tarfile, "data_filter"):
            tf.extractall(dest, filter="data")
        else:
            tf.extractall(dest)


HF_CIFAR_URL = "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/{name}"
HF_CIFAR_FILES = {"train": "train-00000-of-00001.parquet",
                  "test": "test-00000-of-00001.parquet"}


def _download(url: str, dest: str) -> None:
    t0 = time.time()
    part = dest + ".part"
    with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(part, dest)
    print(f"downloaded {os.path.basename(dest)}: {os.path.getsize(dest) / 1e6:.1f} MB "
          f"in {time.time() - t0:.1f}s", flush=True)


def _read_hf_split(path: str):
    import io
    import pandas as pd
    from PIL import Image

    df = pd.read_parquet(path, columns=["img", "label"])
    X = np.empty((len(df), 32, 32, 3), np.uint8)
    for i, cell in enumerate(df["img"].values):
        X[i] = np.asarray(Image.open(io.BytesIO(cell["bytes"])).convert("RGB"), np.uint8)
    return X, df["label"].to_numpy(np.int64)


def load_cifar_hf(a):
    """CIFAR-10 from the Hugging Face parquet files (uoft-cs/cifar10). Returns the
    same uint8 NHWC arrays and int64 labels as the torchvision path."""
    root = os.path.join(a.data_dir, "cifar10_hf")
    os.makedirs(root, exist_ok=True)
    out = {}
    for split, name in HF_CIFAR_FILES.items():
        path = os.path.join(root, name)
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            _download(HF_CIFAR_URL.format(name=name), path)
        try:
            out[split] = _read_hf_split(path)
        except Exception:
            os.remove(path)  # corrupt cache: fetch again on the next run
            raise
    (tr_X, tr_y), (te_X, te_y) = out["train"], out["test"]
    for split, X, y, n in (("train", tr_X, tr_y, 50000), ("test", te_X, te_y, 10000)):
        counts = np.bincount(y, minlength=10)
        if X.shape != (n, 32, 32, 3) or not np.array_equal(counts, np.full(10, n // 10)):
            raise ValueError(f"unexpected CIFAR-10 {split} split: shape {X.shape}, "
                             f"class counts {counts.tolist()}")
    return tr_X, tr_y, te_X, te_y


def load_cifar_torchvision(a):
    from torchvision import datasets

    tr = datasets.CIFAR10(root=a.data_dir, train=True, download=True)
    te = datasets.CIFAR10(root=a.data_dir, train=False, download=True)
    return (np.asarray(tr.data), np.asarray(tr.targets, np.int64),
            np.asarray(te.data), np.asarray(te.targets, np.int64))


def load_cifar(a) -> Dict:
    tr_X = tr_y = te_X = te_y = None
    if a.cifar_source == "hf":
        try:
            tr_X, tr_y, te_X, te_y = load_cifar_hf(a)
            print("CIFAR-10 loaded from Hugging Face uoft-cs/cifar10", flush=True)
        except Exception as exc:
            print(f"CIFAR-10 Hugging Face load failed ({type(exc).__name__}: {exc}); "
                  "falling back to torchvision", flush=True)
    if tr_X is None:
        tr_X, tr_y, te_X, te_y = load_cifar_torchvision(a)

    def norm(x_uint8):
        x = (x_uint8.astype(np.float32) / 255.0 - CIFAR_MEAN) / CIFAR_STD
        return np.ascontiguousarray(x.transpose(0, 3, 1, 2))

    test_X_all = norm(te_X)
    test_y_all = te_y
    perm = np.random.default_rng(12345).permutation(len(test_y_all))
    t_idx, v_idx, p_idx = perm[:2000], perm[2000:2500], perm[2500:]  # pool: remaining 7500
    return {
        "dataset": "cifar10", "partition": "dirichlet", "n_classes": 10,
        "train_X": norm(tr_X), "train_y": tr_y,
        "pool_X": test_X_all[p_idx], "pool_y": test_y_all[p_idx],
        "val_X": test_X_all[v_idx], "val_y": test_y_all[v_idx],
        "test_X": test_X_all[t_idx], "test_y": test_y_all[t_idx],
    }


def load_femnist(a) -> Dict:
    import h5py

    root = os.path.join(a.data_dir, "femnist")
    os.makedirs(root, exist_ok=True)
    ext = os.path.join(root, "extracted")
    train_h5 = _find(ext, "fed_emnist_train.h5") if os.path.isdir(ext) else None
    if train_h5 is None:
        tar_path = os.path.join(root, "fed_emnist.tar.bz2")
        if not os.path.exists(tar_path):
            print(f"downloading {FEMNIST_URL}", flush=True)
            urllib.request.urlretrieve(FEMNIST_URL, tar_path)
        os.makedirs(ext, exist_ok=True)
        _safe_extract(tar_path, ext)
        train_h5 = _find(ext, "fed_emnist_train.h5")
    test_h5 = _find(ext, "fed_emnist_test.h5")
    if train_h5 is None or test_h5 is None:
        raise FileNotFoundError("fed_emnist_train.h5 / fed_emnist_test.h5 not found")

    rng = np.random.default_rng(777)
    need = a.n_clients * 2 * a.m
    with h5py.File(train_h5, "r") as ftr:
        ex = ftr["examples"]
        names = sorted(ex.keys())
        chosen: List[str] = []
        for w in names:
            if len(ex[w]["label"]) >= 20:
                chosen.append(w)
                if len(chosen) == a.n_clients:
                    break
        if len(chosen) < a.n_clients:
            raise RuntimeError(f"only {len(chosen)} writers with >=20 examples")
        # FEMNIST holds byte-identical images, within and across writers. Keep the
        # first copy of each, so no ghost twin or canary can equal a trained image.
        seen: set = set()

        def _dedup(X, y):
            keep = []
            for i, x in enumerate(X):
                k = hashlib.blake2b(np.ascontiguousarray(x).tobytes(), digest_size=16).digest()
                if k not in seen:
                    seen.add(k)
                    keep.append(i)
            return X[keep], y[keep]

        writers = []
        n_dup = 0
        for w in chosen:
            X = np.asarray(ex[w]["pixels"][()], np.float32).reshape(-1, 1, 28, 28)
            y = np.asarray(ex[w]["label"][()], np.int64)
            n0 = len(y)
            X, y = _dedup(X, y)
            n_dup += n0 - len(y)
            writers.append((X, y))
        # Canary pool: examples from writers that are not in the federation.
        chosen_set = set(chosen)
        pool_X, pool_y = [], []
        n_pool = 0
        for w in names:
            if n_pool >= need:
                break
            if w in chosen_set:
                continue
            X = np.asarray(ex[w]["pixels"][()], np.float32).reshape(-1, 1, 28, 28)
            y = np.asarray(ex[w]["label"][()], np.int64)
            n0 = len(y)
            X, y = _dedup(X, y)
            n_dup += n0 - len(y)
            pool_X.append(X)
            pool_y.append(y)
            n_pool += len(y)
        if pool_X:
            pool_X = np.concatenate(pool_X)[:need]
            pool_y = np.concatenate(pool_y)[:need]
        else:
            pool_X = np.zeros((0, 1, 28, 28), np.float32)
            pool_y = np.zeros(0, np.int64)
        print(f"femnist: dropped {n_dup} duplicate images", flush=True)

    tX, tY = [], []
    with h5py.File(test_h5, "r") as fte:
        exT = fte["examples"]
        for w in chosen:
            if w in exT:
                tX.append(np.asarray(exT[w]["pixels"][()], np.float32).reshape(-1, 1, 28, 28))
                tY.append(np.asarray(exT[w]["label"][()], np.int64))
    tX, tY = np.concatenate(tX), np.concatenate(tY)
    perm = rng.permutation(len(tY))
    tX, tY = tX[perm], tY[perm]
    nv = min(500, len(tY) // 5)
    nt = min(4000, len(tY) - nv)
    return {
        "dataset": "femnist", "partition": "writers", "n_classes": 62,
        "writers": writers, "pool_X": pool_X, "pool_y": pool_y,
        "val_X": tX[:nv], "val_y": tY[:nv],
        "test_X": tX[nv:nv + nt], "test_y": tY[nv:nv + nt],
    }


def smoke_raw(a) -> Dict:
    rng = np.random.default_rng(0)
    K = DATASETS[a.dataset]["n_classes"]
    shape = DATASETS[a.dataset]["shape"]
    need = a.n_clients * 2 * a.m  # smoke pool is sized so the pool check passes

    def rand(n):
        return rng.normal(0.0, 1.0, size=(n,) + shape).astype(np.float32)

    n_pool = max(200, need)
    raw = {"dataset": a.dataset, "n_classes": K,
           "pool_X": rand(n_pool), "pool_y": rng.integers(0, K, n_pool).astype(np.int64),
           "val_X": rand(50), "val_y": rng.integers(0, K, 50).astype(np.int64),
           "test_X": rand(200), "test_y": rng.integers(0, K, 200).astype(np.int64)}
    if a.dataset == "cifar10":
        raw["partition"] = "dirichlet"
        raw["train_X"] = rand(2000)
        raw["train_y"] = rng.integers(0, K, 2000).astype(np.int64)
    else:
        raw["partition"] = "writers"
        raw["writers"] = []
        for _ in range(a.n_clients):
            n = int(rng.integers(20, 41))
            raw["writers"].append((rand(n), rng.integers(0, K, n).astype(np.int64)))
    return raw


def dirichlet_partition(y: np.ndarray, n_clients: int, alpha: float, rng) -> List[np.ndarray]:
    K = int(y.max()) + 1
    client_idx: List[List[int]] = [[] for _ in range(n_clients)]
    for k in range(K):
        idx = rng.permutation(np.where(y == k)[0])
        props = rng.dirichlet(alpha * np.ones(n_clients))
        cuts = (np.cumsum(props) * len(idx)).astype(int)[:-1]
        for c, part in enumerate(np.split(idx, cuts)):
            client_idx[c].extend(part.tolist())
    return [np.array(ci, dtype=np.int64) for ci in client_idx]


def _img_keys(arr: np.ndarray) -> set:
    return {hashlib.blake2b(np.ascontiguousarray(x).tobytes(), digest_size=16).digest() for x in arr}


def build_clients(H, seed: int) -> List[Dict]:
    """Per-seed data split, real-record twins and paired canaries on device."""
    a, raw = H.args, H.raw
    rng = np.random.default_rng([seed, 101])
    K = raw["n_classes"]
    if raw["partition"] == "dirichlet":
        parts = dirichlet_partition(raw["train_y"], a.n_clients, a.dirichlet, rng)
        recs = []
        for idx in parts:
            idx = rng.permutation(idx)[: a.per_client]
            recs.append((raw["train_X"][idx], raw["train_y"][idx]))
    else:
        recs = []
        for X, y in raw["writers"][: a.n_clients]:
            idx = rng.permutation(len(y))[: a.per_client]
            recs.append((X[idx], y[idx]))

    pool_X, pool_y = raw["pool_X"], raw["pool_y"]
    pool_perm = np.random.default_rng([seed, 202]).permutation(len(pool_y))
    clients = []
    for c, (X, y) in enumerate(recs):
        cl: Dict = {"id": c, "rt": None, "cn": None}
        if a.real_twins:
            n = len(y)
            k = int(a.real_frac * n)
            k -= k % 2
            if k >= 2:
                sel = rng.permutation(n)[:k].reshape(-1, 2)
                flip = rng.random(len(sel)) < 0.5
                in_i = np.where(flip, sel[:, 1], sel[:, 0])
                gh_i = np.where(flip, sel[:, 0], sel[:, 1])
                cl["rt"] = {"in_X": X[in_i], "in_y": y[in_i],
                            "gh_X": X[gh_i], "gh_y": y[gh_i]}
                keep = np.ones(n, bool)
                keep[gh_i] = False
                X, y = X[keep], y[keep]
        cl["n_real"] = len(y)
        if a.m > 0:
            # Disjoint slice per client: no wrap-around, so no image is both a
            # ghost for one client and an in-twin for another.
            ids = pool_perm[c * 2 * a.m:(c + 1) * 2 * a.m]
            assert len(ids) == 2 * a.m, "canary pool too small (should have been caught)"
            ia, ib = ids[0::2], ids[1::2]
            ya = (pool_y[ia] + rng.integers(1, K, size=a.m)) % K   # != true label
            yb = (pool_y[ib] + rng.integers(1, K, size=a.m)) % K
            flip = rng.random(a.m) < 0.5
            in_img = np.where(flip, ib, ia)
            gh_img = np.where(flip, ia, ib)
            in_lab = np.where(flip, yb, ya).astype(np.int64)
            gh_lab = np.where(flip, ya, yb).astype(np.int64)
            cl["cn"] = {"in_X": pool_X[in_img], "in_y": in_lab,
                        "gh_X": pool_X[gh_img], "gh_y": gh_lab}
            # --canary-repeat R: each in-twin enters the training set R times. The
            # canary audit still uses cl["cn"] (one entry per pair), and ghosts are
            # never added. Real records stay first, so X[:n_real] is still real.
            # Record counts used for FedAvg weights, FedEraser weights and client
            # cost are len(cl["y"]), so they include the repeats. This is a choice:
            # a repeated canary carries as much weight as the records it duplicates.
            X = np.concatenate([X] + [pool_X[in_img]] * a.canary_repeat)
            y = np.concatenate([y] + [in_lab] * a.canary_repeat)
        cl["X"] = X
        cl["y"] = y.astype(np.int64)
        clients.append(cl)

    # Ghost images (canary and withheld real twins) must not appear in any client's
    # training data. Pool and writers are disjoint by construction; this checks it.
    train_keys: set = set()
    for cl in clients:
        train_keys |= _img_keys(cl["X"])
    ghost_keys: set = set()
    for cl in clients:
        for key in ("cn", "rt"):
            if cl[key] is not None:
                ghost_keys |= _img_keys(cl[key]["gh_X"])
    assert not (ghost_keys & train_keys), "a ghost image appears in some client's training set"

    dev = H.device
    for cl in clients:
        cl["X"] = torch.as_tensor(np.ascontiguousarray(cl["X"]), dtype=torch.float32, device=dev)
        cl["y"] = torch.as_tensor(cl["y"], dtype=torch.long, device=dev)
        for key in ("rt", "cn"):
            if cl[key] is not None:
                d = cl[key]
                cl[key] = {
                    "in_X": torch.as_tensor(np.ascontiguousarray(d["in_X"]), dtype=torch.float32, device=dev),
                    "in_y": torch.as_tensor(d["in_y"], dtype=torch.long, device=dev),
                    "gh_X": torch.as_tensor(np.ascontiguousarray(d["gh_X"]), dtype=torch.float32, device=dev),
                    "gh_y": torch.as_tensor(d["gh_y"], dtype=torch.long, device=dev),
                }
    return clients


# ----------------------------------------------------------------------------
# Harness: model, local training, rounds, evaluation
# ----------------------------------------------------------------------------
class Harness:
    def __init__(self, args, raw, device):
        self.args = args
        self.raw = raw
        self.device = device
        self.model: Optional[nn.Module] = None
        self.clients: List[Dict] = []
        # --amp applies to CUDA only; on CPU the flag is a no-op.
        self.use_amp = bool(args.amp) and device.type == "cuda"
        self.reveal_salt = os.urandom(32)  # secret; committed by SHA-256 at start
        self.P = sum(p.numel() for p in make_model(args.dataset, args.cnn).parameters())

        def T(x, dtype=torch.float32):
            return torch.as_tensor(np.ascontiguousarray(x), dtype=dtype, device=device)

        self.val_X, self.val_y = T(raw["val_X"]), T(raw["val_y"], torch.long)
        self.test_X, self.test_y = T(raw["test_X"]), T(raw["test_y"], torch.long)

    # -- parameters --------------------------------------------------------
    def init_theta(self, seed: int) -> torch.Tensor:
        torch.manual_seed(seed)
        self.model = make_model(self.args.dataset, self.args.cnn).to(self.device)
        return parameters_to_vector(self.model.parameters()).detach().clone()

    def load(self, theta: torch.Tensor) -> None:
        # clone: vector_to_parameters aliases the vector, and SGD writes in place
        vector_to_parameters(theta.clone(), self.model.parameters())

    def _autocast(self):
        if self.use_amp:
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    @torch.no_grad()
    def logits(self, theta: torch.Tensor, X: torch.Tensor, bs: int = 2048) -> torch.Tensor:
        self.load(theta)
        self.model.eval()
        if len(X) == 0:
            return torch.zeros(0, self.raw["n_classes"], device=self.device)
        with self._autocast():
            out = torch.cat([self.model(X[i:i + bs]) for i in range(0, len(X), bs)])
        return out.float() if self.use_amp else out

    def accuracy(self, theta, X, y) -> float:
        return float((self.logits(theta, X).argmax(1) == y).float().mean().item())

    def test_acc(self, theta) -> float:
        return self.accuracy(theta, self.test_X, self.test_y)

    def val_acc(self, theta) -> float:
        return self.accuracy(theta, self.val_X, self.val_y)

    # -- local training ------------------------------------------------------
    def local_update(self, theta: torch.Tensor, c: int, seed: int, t: int,
                     epochs: Optional[int] = None) -> torch.Tensor:
        a = self.args
        epochs = a.local_epochs if epochs is None else epochs
        cl = self.clients[c]
        X, y = cl["X"], cl["y"]
        n = len(y)
        self.load(theta)
        self.model.train()
        opt = torch.optim.SGD(self.model.parameters(), lr=a.lr)
        # A disabled GradScaler is a pass-through, so the fp32 path is unchanged.
        scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        g = np.random.default_rng(shuffle_seed(seed, t, c))
        for _ in range(epochs):
            perm = torch.as_tensor(g.permutation(n), device=self.device)
            for i in range(0, n, a.batch):
                idx = perm[i:i + a.batch]
                with self._autocast():
                    loss = F.cross_entropy(self.model(X[idx]), y[idx])
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
        delta = parameters_to_vector(self.model.parameters()).detach() - theta
        nrm = float(delta.norm())
        if nrm > a.clip:
            delta = delta * (a.clip / nrm)
        return delta

    # -- rounds ----------------------------------------------------------------
    def run_round(self, theta, seed: int, t: int, active: Sequence[int], record=None):
        """One FedAvg round. ``record`` (dict with keys wave, hist) stores what the
        unlearning operators read: wave deltas, weights, and the retained norm."""
        a = self.args
        parts = participants(seed, t, active, a.p, min(a.min_participants, len(active)))
        deltas = {c: self.local_update(theta, c, seed, t) for c in parts}
        n = {c: len(self.clients[c]["y"]) for c in parts}
        tot = float(sum(n.values()))
        w = {c: n[c] / tot for c in parts}
        agg = torch.zeros_like(theta)
        for c in parts:
            agg += w[c] * deltas[c]
        new = theta + a.server_lr * agg
        if record is not None:
            wave = record["wave"]
            ret = [c for c in parts if c not in wave]
            ret_norm = 0.0
            if ret:
                rt = float(sum(n[c] for c in ret))
                ragg = torch.zeros_like(theta)
                for c in ret:
                    ragg += (n[c] / rt) * deltas[c]
                ret_norm = float(ragg.norm())
            record["hist"].append({
                "t": t, "parts": parts,
                "w": {c: w[c] for c in parts if c in wave},
                "deltas": {c: deltas[c].half().cpu() for c in parts if c in wave},
                "ret_norm": ret_norm,
            })
        return new, parts

    def train(self, seed: int, removed, T: int, record=None):
        theta = self.init_theta(seed)
        active = [c for c in range(len(self.clients)) if c not in removed]
        cr = 0
        for t in range(T):
            theta, parts = self.run_round(theta, seed, t, active, record)
            cr += len(parts)
        return theta, {"client_rounds": cr, "rounds": T}

    def train_early(self, seed: int, removed, T: int, val_pre: float, tol: float):
        a = self.args
        theta = self.init_theta(seed)
        active = [c for c in range(len(self.clients)) if c not in removed]
        done, cr = 0, 0
        while done < T:
            nb = min(a.block, T - done)
            for j in range(nb):
                theta, parts = self.run_round(theta, seed, done + j, active)
                cr += len(parts)
            done += nb
            if abs(self.val_acc(theta) - val_pre) <= tol:
                break
        return theta, {"client_rounds": cr, "rounds": done}


# ----------------------------------------------------------------------------
# Canaries, real twins and the VOUCH audit
# ----------------------------------------------------------------------------
def stack_pairs(H: Harness, ids: Sequence[int], key: str) -> Optional[Dict]:
    items = [(c, H.clients[c][key]) for c in ids if H.clients[c][key] is not None]
    if not items:
        return None

    def cat(k):
        return torch.cat([d[k] for _, d in items])

    pidx = np.concatenate([np.arange(len(d["in_y"])) for _, d in items])
    cl = np.concatenate([np.full(len(d["in_y"]), c) for c, d in items])
    return {"in_X": cat("in_X"), "in_y": cat("in_y"), "gh_X": cat("gh_X"),
            "gh_y": cat("gh_y"), "pidx": pidx, "client": cl, "n": len(pidx)}


def real_records(H: Harness, ids: Sequence[int]):
    Xs = [H.clients[c]["X"][: H.clients[c]["n_real"]] for c in ids]
    ys = [H.clients[c]["y"][: H.clients[c]["n_real"]] for c in ids]
    return torch.cat(Xs), torch.cat(ys)


def _margin(L: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    ly = L.gather(1, y[:, None]).squeeze(1)
    other = L.clone()
    other.scatter_(1, y[:, None], float("-inf"))
    return ly - other.max(1).values


def pair_diffs(H: Harness, theta, PS: Optional[Dict]):
    """D = s(in) - s(ghost), with s oriented so that higher = more memorised for
    both scores: s_loss = -CE and s_margin = logit_y - max other logit. For loss,
    D = CE(ghost) - CE(in)."""
    if PS is None or PS["n"] == 0:
        return np.zeros(0), np.zeros(0)
    k = PS["n"]
    L = H.logits(theta, torch.cat([PS["in_X"], PS["gh_X"]]))
    Li, Lg = L[:k], L[k:]
    loss_d = F.cross_entropy(Lg, PS["gh_y"], reduction="none") - \
        F.cross_entropy(Li, PS["in_y"], reduction="none")
    marg_d = _margin(Li, PS["in_y"]) - _margin(Lg, PS["gh_y"])
    return loss_d.double().cpu().numpy(), marg_d.double().cpu().numpy()


def reveal_kw(H: Harness, seed: int, tag: str) -> Dict:
    """Reveal-order arguments for one audit. The salted mode is a keyed hash of
    (seed, audit tag), so each audit has its own domain-separated order."""
    if H.args.reveal == "local":
        return {"reveal_source": "local", "shuffle_seed": None}
    h = hashlib.blake2b(f"reveal|{seed}|{tag}".encode(), key=H.reveal_salt, digest_size=8).digest()
    return {"reveal_source": "seeded", "shuffle_seed": int.from_bytes(h, "big") % (2 ** 31)}


def vouch_audit(H: Harness, dl: np.ndarray, dm: np.ndarray, alpha: float, rev: Dict) -> Dict:
    if len(dl) == 0:
        return {"status": "NA", "delta_upper": float("nan"), "level": alpha}
    diffs = [{"loss": float(a_), "margin": float(b_)} for a_, b_ in zip(dl, dm)]
    ver = VouchVerifier(["loss", "margin"], VouchConfig(eps=H.args.eps, alpha=alpha))
    cert = ver.run(diffs, early_stop=True, **rev)
    return {"status": cert.status, "delta_upper": float(cert.delta_upper), "level": alpha}


def audit_pairs(H: Harness, theta, PS, alpha: float, seed: int, tag: str, mask=None) -> Dict:
    if PS is None:
        return {"status": "NA", "delta_upper": float("nan"), "level": alpha}
    dl, dm = pair_diffs(H, theta, PS)
    if mask is not None:
        dl, dm = dl[mask], dm[mask]
    return vouch_audit(H, dl, dm, alpha, reveal_kw(H, seed, tag))


# ----------------------------------------------------------------------------
# Unlearning operators
# ----------------------------------------------------------------------------
def subtract(H: Harness, theta_T, rec, W) -> torch.Tensor:
    s = torch.zeros_like(theta_T)
    for e in rec["hist"]:
        for c in e["parts"]:
            if c in W:
                s += e["w"][c] * e["deltas"][c].to(H.device, torch.float32)
    return theta_T - H.args.server_lr * s


def fedrecovery(H: Harness, theta_T, theta_sub, seed: int) -> torch.Tensor:
    """Approximation: subtract plus isotropic Gaussian noise. Not the calibrated
    mechanism of the original FedRecovery paper."""
    P = theta_T.numel()
    sigma = H.args.fr_sigma * float((theta_T - theta_sub).norm()) / math.sqrt(P)
    g = torch.Generator(device="cpu").manual_seed(_h64(seed, "fedrec") % (2 ** 63))
    noise = torch.randn(P, generator=g).to(H.device) * sigma
    return theta_sub + noise


def federaser(H: Harness, seed: int, rec, W):
    """FedEraser-style adaptation (see module docstring). Visits only every
    calib_interval-th round; retained clients retrain for half the local epochs;
    the retained update direction is rescaled to the stored retained norm."""
    a = H.args
    cal_epochs = max(1, a.local_epochs // 2)
    theta = H.init_theta(seed)
    cr, visited = 0, 0
    for e in rec["hist"]:
        t = e["t"]
        if t % a.calib_interval != 0:
            continue
        ret = [c for c in e["parts"] if c not in W]
        if not ret or e["ret_norm"] == 0.0:
            continue
        n = {c: len(H.clients[c]["y"]) for c in ret}
        rt = float(sum(n.values()))
        agg = torch.zeros_like(theta)
        for c in ret:
            d = H.local_update(theta, c, seed, t, epochs=cal_epochs)
            agg += (n[c] / rt) * d
        dn = float(agg.norm())
        if dn > 0.0:
            agg = agg * (e["ret_norm"] / dn)
        theta = theta + a.server_lr * agg
        cr += len(ret)
        visited += 1
    return theta, {"client_rounds": cr, "rounds": visited}


def icr(H: Harness, theta_T, rec, W, seed: int, T: int, PS_c: Optional[Dict],
        ref_val: float, fallback: Dict):
    """Release the first block whose canary audit is ISSUED and whose validation
    accuracy is >= ref_val - max_drop. If none passes within r_max rounds or the
    folds, release the exact retrained model in ``fallback`` ({theta, cr}) and
    charge its client rounds to ICR."""
    a = H.args
    theta = subtract(H, theta_T, rec, W)
    active = [c for c in range(len(H.clients)) if c not in W]
    k, done, cr = 1, 0, 0
    attempts = []
    while True:
        if a.folds > 1:
            lvl = a.alpha / a.folds
            mask = (PS_c["pidx"] % a.folds == k - 1) if PS_c is not None else None
        else:
            lvl = a.alpha / (k * (k + 1))
            mask = None
        last = audit_pairs(H, theta, PS_c, lvl, seed, f"icr|canary|{k}", mask)
        val = H.val_acc(theta)
        ok = val >= ref_val - a.max_drop
        attempts.append({"k": k, "rounds": done, "status": last["status"],
                         "delta_upper": last["delta_upper"], "level": lvl,
                         "val_acc": val, "utility_ok": ok})
        if last["status"] == "ISSUED" and ok:
            return theta, last, {"client_rounds": cr, "rounds": done, "attempts": attempts,
                                 "fallback": 0}
        if done >= a.r_max:
            break
        if a.folds > 1 and k >= a.folds:
            break  # folds run out: stop before any unaudited recovery
        for j in range(a.block):
            theta, parts = H.run_round(theta, seed, T + done + j, active)
            cr += len(parts)
        done += a.block
        k += 1
    # No block passed: release the exact retrained model instead.
    fb = {"status": "RETRAINED", "delta_upper": float("nan"), "level": last["level"]}
    return fallback["theta"], fb, {"client_rounds": cr + fallback["cr"], "rounds": done,
                                   "attempts": attempts, "fallback": 1}


def _pilot_base(m: int, F: int, pilot_frac: Optional[float]) -> np.ndarray:
    """Fold labels of m pairs before the shuffle. Without a pilot share: i % F. With one:
    max(1, ceil(pilot_frac * m)) pilot entries (fold F-1), then the rest over folds 0..F-2."""
    if pilot_frac is None:
        return np.arange(m) % F
    n_pilot = max(1, math.ceil(pilot_frac * m))
    return np.concatenate([np.full(n_pilot, F - 1, dtype=int),
                           np.arange(m - n_pilot) % (F - 1)])


def sealed_fold_labels(PS: Optional[Dict], F: int, seed: int,
                       pilot_frac: Optional[float] = None) -> Optional[np.ndarray]:
    """One fold label in range(F) per pair of PS, in PS's pair order. Each client's
    pairs get a balanced labelling drawn from a seeded permutation. With pilot_frac the
    pilot fold F-1 of each client holds max(1, ceil(pilot_frac * m_c)) of its m_c pairs."""
    if PS is None:
        return None
    labels = np.zeros(PS["n"], dtype=int)
    for c in np.unique(PS["client"]):
        idx = np.nonzero(PS["client"] == c)[0]
        rng = np.random.default_rng([seed, 104729, int(c)])
        lab_c = rng.permutation(_pilot_base(len(idx), F, pilot_frac))
        labels[idx] = lab_c[PS["pidx"][idx]]
    return labels


def icr_sealed(H: Harness, theta_T, rec, W, seed: int, T: int, PS_c: Optional[Dict],
               ref_val: float, fallback: Dict):
    """icr with fold-wise sealed audits. Fold F-1 is a pilot that checks the power of
    the pre-unlearning model. If it is not REVOKED the wave is UNPOWERED and the exact
    retrained model is released without recovery. Otherwise audit k reveals fold k-1 at
    level alpha/(F-1), and the j-th recovery block has sealed_block * 2**(j-1) rounds,
    capped by sealed_r_max in total. With sealed_gate 1 a fold is revealed only for a
    candidate that passes the validation guard; a failing candidate is skipped and counted
    in gated_skips. The release rule and the fallback are those of icr."""
    a = H.args
    F = a.sealed_folds
    n_audit = F - 1
    labels = sealed_fold_labels(PS_c, F, seed, a.sealed_pilot_frac)
    pre = audit_pairs(H, theta_T, PS_c, a.alpha, seed, "icr_sealed|pilot",
                      None if labels is None else labels == F - 1)
    powered = pre["status"] == "REVOKED"
    if not powered:
        last = {"status": "UNPOWERED", "delta_upper": float("nan"), "level": a.alpha}
        info = {"client_rounds": fallback["cr"], "rounds": 0, "attempts": [], "fallback": 1,
                "unpowered": 1, "pilot_delta_upper": pre["delta_upper"], "gated_skips": 0}
        return fallback["theta"], last, info
    theta = subtract(H, theta_T, rec, W)
    active = [c for c in range(len(H.clients)) if c not in W]
    k, j, done, cr = 1, 0, 0, 0                  # k: next audit fold + 1, j: recovery blocks run
    attempts, gated_skips = [], 0
    lvl = a.alpha / n_audit
    last = {"status": "NOT_AUDITED", "delta_upper": float("nan"), "level": lvl}
    while True:
        val = H.val_acc(theta)
        ok = val >= ref_val - a.max_drop
        if a.sealed_gate and not ok:
            gated_skips += 1                     # candidate not audited, no fold spent
        else:
            last = audit_pairs(H, theta, PS_c, lvl, seed, f"icr_sealed|canary|{k}",
                               labels == k - 1)
            attempts.append({"k": k, "rounds": done, "status": last["status"],
                             "delta_upper": last["delta_upper"], "level": lvl,
                             "val_acc": val, "utility_ok": ok})
            if last["status"] == "ISSUED" and ok:
                return theta, last, {"client_rounds": cr, "rounds": done, "attempts": attempts,
                                     "fallback": 0, "unpowered": 0,
                                     "pilot_delta_upper": pre["delta_upper"],
                                     "gated_skips": gated_skips}
            if k >= n_audit:
                break
            k += 1
        j += 1
        blk = min(a.sealed_block * 2 ** (j - 1), a.sealed_r_max - done)
        if blk <= 0:
            break
        for jj in range(blk):
            theta, parts = H.run_round(theta, seed, T + done + jj, active)
            cr += len(parts)
        done += blk
    fb = {"status": "RETRAINED", "delta_upper": float("nan"), "level": last["level"]}
    return fallback["theta"], fb, {"client_rounds": cr + fallback["cr"], "rounds": done,
                                   "attempts": attempts, "fallback": 1, "unpowered": 0,
                                   "pilot_delta_upper": pre["delta_upper"],
                                   "gated_skips": gated_skips}


# ----------------------------------------------------------------------------
# U-LiRA style client-level membership test
# ----------------------------------------------------------------------------
def phi_of(H: Harness, theta, X: torch.Tensor, y: torch.Tensor) -> np.ndarray:
    """phi = log p_y - log(1 - p_y), computed as lp - log1p(-exp(lp))."""
    if len(y) == 0:
        return np.zeros(0)
    L = H.logits(theta, X).double()
    lp = F.log_softmax(L, 1).gather(1, y[:, None]).squeeze(1).cpu().numpy()
    lp = np.minimum(lp, -1e-12)  # keep log(1 - p) finite
    return lp - np.log1p(-np.exp(lp))


def fit_ulira(phi_in: np.ndarray, phi_out: np.ndarray):
    """Per-record Gaussians with a global variance floor. With few shadows the
    per-record variances are dominated by the floor, so the test reduces to a
    pooled-variance mean-shift test."""
    mu_in, mu_out = phi_in.mean(0), phi_out.mean(0)
    v_in, v_out = phi_in.var(0), phi_out.var(0)
    pooled = float(np.concatenate([phi_in.ravel(), phi_out.ravel()]).var())
    floor = max(1e-4, 0.05 * pooled)
    return mu_in, np.maximum(v_in, floor), mu_out, np.maximum(v_out, floor)


def lr_vector(phi: np.ndarray, fit) -> np.ndarray:
    mu_in, v_in, mu_out, v_out = fit
    return (-0.5 * np.log(v_in) - (phi - mu_in) ** 2 / (2 * v_in)
            + 0.5 * np.log(v_out) + (phi - mu_out) ** 2 / (2 * v_out))


# ----------------------------------------------------------------------------
# Experiment driver
# ----------------------------------------------------------------------------
def write_csv(path: str, rows: List[Dict]) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def _fmt(x):
    if x is None:
        return ""
    if isinstance(x, float):
        return "" if math.isnan(x) else x
    return x


def _lr_stats(lr: np.ndarray, thr: float) -> Dict:
    mean = float(lr.mean())
    return {"mean_lr": _fmt(mean), "frac_pos": _fmt(float((lr > 0).mean())),
            "leaky": int(mean > thr)}


def ulira_table(phi_in: np.ndarray, phi_out: np.ndarray, target_phi: Dict[str, np.ndarray]):
    """U-LiRA quantities, shared by the in-process path and combine_ulira.py.

    phi_in and phi_out have shape (S, n): row j is shadow j's phi on the wave's real
    records. Targets and in-shadows use the Gaussian fit on all shadows. Out-shadow j
    uses the fit that leaves j out. The threshold is the 95th percentile of the
    leave-one-out out-shadow mean LRs. Returns (thr, stats): stats maps every key of
    target_phi and every out_shadow_<j> to its mean LR, fraction positive and leaky flag.
    """
    S = len(phi_out)
    full_fit = fit_ulira(phi_in, phi_out)
    loo_fits = [fit_ulira(phi_in, np.delete(phi_out, j, 0)) for j in range(S)]
    loo_scores = [float(lr_vector(phi_out[j], loo_fits[j]).mean()) for j in range(S)]
    thr = float(np.percentile(loo_scores, 95))
    stats = {name: _lr_stats(lr_vector(phi, full_fit), thr) for name, phi in target_phi.items()}
    for j in range(S):
        stats[f"out_shadow_{j}"] = _lr_stats(lr_vector(phi_out[j], loo_fits[j]), thr)
    return thr, stats


def gate_row(row: Dict, val: float, val_T: float, max_drop: float) -> None:
    """Utility and gate columns, the same rule for every model (see the module docstring)."""
    ok = val >= val_T - max_drop
    row["utility_ok"] = int(ok)
    row["gated"] = int(row["status_canary"] == "ISSUED" and ok)


def apply_ulira(seed: int, rows_by_method: Dict[str, Dict], phi_in: np.ndarray,
                phi_out: np.ndarray, target_phi: Dict[str, np.ndarray]) -> Optional[float]:
    """Fill the three U-LiRA columns of each row in place. Needs at least two shadows
    and at least one wave record; otherwise nothing is filled and None is returned."""
    if len(phi_out) < 2 or phi_out.shape[-1] == 0:
        return None
    thr, stats = ulira_table(phi_in, phi_out, target_phi)
    for name, row in rows_by_method.items():
        st = stats[name]
        row["ulira_mean_lr"] = st["mean_lr"]
        row["ulira_frac_pos"] = st["frac_pos"]
        row["ulira_leaky"] = st["leaky"]
        print(f"[seed {seed}] ulira {name:<14} mean_lr={row['ulira_mean_lr']!s:<10.10} "
              f"frac_pos={row['ulira_frac_pos']!s:<6.6} leaky={row['ulira_leaky']}", flush=True)
    return thr


def record_hash(wave: Sequence[int], XR: torch.Tensor, yR: torch.Tensor) -> str:
    """Identity of the U-LiRA record set: the wave ids and the exact bytes of the real
    records every phi is computed on. Stages compare this hash and refuse to mix."""
    h = hashlib.sha256()
    h.update(json.dumps([int(c) for c in wave]).encode())
    h.update(np.ascontiguousarray(yR.cpu().numpy()).tobytes())
    h.update(np.ascontiguousarray(XR.cpu().numpy()).tobytes())
    return h.hexdigest()


_CONFIG_EXCLUDE = {"out", "device", "seeds", "stage", "shadow_ids", "data_dir", "reveal",
                   "sealed_folds", "sealed_block", "sealed_r_max", "sealed_pilot_frac",
                   "sealed_gate"}


def config_hash(args) -> str:
    """Fingerprint of every argument that changes training or the audits' inputs.
    Stages must share it, so that targets and shadows come from the same setup."""
    cfg = {k: v for k, v in vars(args).items() if k not in _CONFIG_EXCLUDE}
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


def seed_setup(H: Harness, seed: int, t0: float) -> SimpleNamespace:
    """Everything the stages of one seed share. It depends only on the seed and the
    arguments: data split, canaries, wave and real records. Training does not run here."""
    a = H.args
    H.clients = build_clients(H, seed)
    N = len(H.clients)
    T = a.rounds
    minp = min(a.min_participants, N)
    print(f"[seed {seed}] built {N} clients, {sum(len(c['y']) for c in H.clients)} training "
          f"records ({time.time() - t0:.1f}s)", flush=True)

    # Wave: seeded random sample of clients that participated at least once.
    full = [participants(seed, t, list(range(N)), a.p, minp) for t in range(T)]
    ever = sorted({c for parts in full for c in parts})
    k = min(a.wave, len(ever))
    wave = sorted(int(c) for c in np.random.default_rng([seed, 303]).choice(ever, size=k, replace=False))
    W = set(wave)
    print(f"[seed {seed}] wave ids {wave} (sampled from {len(ever)} clients that took part)",
          flush=True)

    PS_c = stack_pairs(H, wave, "cn")
    PS_r = stack_pairs(H, wave, "rt") if a.real_twins else None
    XR, yR = real_records(H, wave)
    return SimpleNamespace(seed=seed, N=N, T=T, wave=wave, W=W, PS_c=PS_c, PS_r=PS_r,
                           XR=XR, yR=yR, record_hash=record_hash(wave, XR, yR))


def emit_row(H: Harness, st: SimpleNamespace, e: Dict, val_T: Optional[float]):
    """Audit one model (canary, and real twins when present) and build its CSV row.
    val_T is None in the shadows stage: utility_ok and gated stay empty there and are
    filled by combine_ulira.py from the original model's validation accuracy."""
    a = H.args
    if e["canary"] is None:
        e["canary"] = audit_pairs(H, e["theta"], st.PS_c, a.alpha, st.seed, f"{e['method']}|canary|0")
    e["real"] = (audit_pairs(H, e["theta"], st.PS_r, a.alpha, st.seed, f"{e['method']}|real|0")
                 if st.PS_r is not None else None)
    acc = H.test_acc(e["theta"])
    val = H.val_acc(e["theta"])
    cr = e["cr"]
    row = {
        "dataset": a.dataset, "seed": st.seed, "method": e["method"],
        "status_canary": e["canary"]["status"],
        "delta_upper_canary": _fmt(e["canary"]["delta_upper"]),
        "alpha_level": e["canary"]["level"],
        "status_real": e["real"]["status"] if e["real"] is not None else "NA",
        "delta_upper_real": _fmt(e["real"]["delta_upper"]) if e["real"] is not None else "",
        "ulira_mean_lr": "", "ulira_frac_pos": "", "ulira_leaky": "",
        "acc": round(acc, 6), "client_rounds": cr,
        "bytes": int(cr * (2 * H.P * 4 + BYTES_OVERHEAD)), "n_params": H.P,
        "n_clients": st.N, "wave_size": len(st.wave), "m": a.m, "folds": a.folds,
        "reveal_mode": a.reveal,
        "val_acc": round(val, 6), "utility_ok": "", "gated": "",
        "fallback": int(e.get("fallback", 0)),
    }
    if val_T is not None:
        utility_ok = val >= val_T - a.max_drop
        row["utility_ok"] = int(utility_ok)
        row["gated"] = int(e["canary"]["status"] == "ISSUED" and utility_ok)
    e["row"] = row
    return row, acc, val


def _print_row(seed: int, row: Dict, acc: float, val: float) -> None:
    print(f"[seed {seed}] {row['method']:<14} canary={row['status_canary']:<12} "
          f"dU={row['delta_upper_canary']!s:<8.8} alpha={row['alpha_level']:.4g} "
          f"real={row['status_real']:<12} acc={acc:.4f} val={val:.4f} "
          f"gated={row['gated']} client_rounds={row['client_rounds']} "
          f"bytes={row['bytes']}", flush=True)


def run_targets(H: Harness, st: SimpleNamespace, rows: List[Dict], csv_path: str, t0: float) -> Dict:
    """Original model and the unlearning operators, each audited and checkpointed to
    csv_path after it is trained. Returns the phi on the wave's real records per model
    (keyed by method) and the original model's validation accuracy."""
    a = H.args
    seed, T, W = st.seed, st.T, st.W
    phi: Dict[str, np.ndarray] = {}

    def emit(e: Dict, val_T: Optional[float]) -> None:
        row, acc, val = emit_row(H, st, e, val_T)
        rows.append(row)
        phi[e["method"]] = phi_of(H, e["theta"], st.XR, st.yR)
        _print_row(seed, row, acc, val)
        write_csv(csv_path, rows)

    rec = {"wave": W, "hist": []}
    theta_T, _ = H.train(seed, set(), T, rec)
    acc_T = H.test_acc(theta_T)
    val_T = H.val_acc(theta_T)
    print(f"[seed {seed}] original trained ({time.time() - t0:.1f}s): test acc {acc_T:.4f}, "
          f"val acc {val_T:.4f}", flush=True)

    emit({"method": "none", "theta": theta_T, "cr": 0, "canary": None}, val_T)

    th, c = H.train(seed, W, T)
    retrain_out = {"theta": th, "cr": c["client_rounds"]}
    emit({"method": "retrain", "theta": th, "cr": c["client_rounds"], "canary": None}, val_T)
    print(f"[seed {seed}] retrain done ({time.time() - t0:.1f}s)", flush=True)

    th, c = H.train_early(seed, W, T, val_T, a.early_tol)
    emit({"method": "retrain_early", "theta": th, "cr": c["client_rounds"], "canary": None}, val_T)
    print(f"[seed {seed}] retrain_early done after {c['rounds']} rounds", flush=True)

    th_s = subtract(H, theta_T, rec, W)
    emit({"method": "subtract", "theta": th_s, "cr": 0, "canary": None}, val_T)

    th, last, info = icr(H, theta_T, rec, W, seed, T, st.PS_c, val_T, retrain_out)
    emit({"method": "icr", "theta": th, "cr": info["client_rounds"], "canary": last,
          "fallback": info["fallback"]}, val_T)
    last_att = info["attempts"][-1]
    print(f"[seed {seed}] icr: {info['rounds']} recovery rounds, {len(info['attempts'])} audits, "
          f"final {last['status']} at level {last['level']:.4g}, fallback={info['fallback']}, "
          f"last val_acc {last_att['val_acc']:.4f} utility_ok={last_att['utility_ok']}",
          flush=True)
    for at in info["attempts"]:
        print(f"[seed {seed}] icr audit k={at['k']} rounds={at['rounds']} status={at['status']} "
              f"dU={at['delta_upper']:.4f} level={at['level']:.4g} val={at['val_acc']:.4f} "
              f"utility_ok={at['utility_ok']}", flush=True)

    if a.sealed_folds >= 2:
        th, last, info = icr_sealed(H, theta_T, rec, W, seed, T, st.PS_c, val_T, retrain_out)
        emit({"method": "icr_sealed", "theta": th, "cr": info["client_rounds"], "canary": last,
              "fallback": info["fallback"]}, val_T)
        print(f"[seed {seed}] icr_sealed: {info['rounds']} recovery rounds, "
              f"{len(info['attempts'])} audits, final {last['status']} at level "
              f"{last['level']:.4g}, fallback={info['fallback']}, unpowered={info['unpowered']}, "
              f"pilot dU={info['pilot_delta_upper']:.4f}, gated_skips={info['gated_skips']}",
              flush=True)
        for at in info["attempts"]:
            print(f"[seed {seed}] icr_sealed audit k={at['k']} rounds={at['rounds']} "
                  f"status={at['status']} dU={at['delta_upper']:.4f} level={at['level']:.4g} "
                  f"val={at['val_acc']:.4f} utility_ok={at['utility_ok']}", flush=True)

    th, c = federaser(H, seed, rec, W)
    emit({"method": "federaser", "theta": th, "cr": c["client_rounds"], "canary": None}, val_T)

    th = fedrecovery(H, theta_T, th_s, seed)
    emit({"method": "fedrecovery", "theta": th, "cr": 0, "canary": None}, val_T)
    print(f"[seed {seed}] operators done ({time.time() - t0:.1f}s)", flush=True)
    return {"phi": phi, "val_T": val_T}


def run_shadows(H: Harness, st: SimpleNamespace, ids: Sequence[int], rows: List[Dict],
                csv_path: str, t0: float):
    """For each shadow id j: the 'in' federation (all clients) and the 'out' federation
    (wave removed), both with the seed 100000 * seed + 1000 + j, as before. Returns the
    phi of the in and out models on the wave's real records, and the out models'
    validation accuracy, keyed by j."""
    a = H.args
    seed, T, W = st.seed, st.T, st.W
    S = a.shadows
    phi_in: Dict[int, np.ndarray] = {}
    phi_out: Dict[int, np.ndarray] = {}
    val_out: Dict[int, float] = {}
    for j in ids:
        sj = 100000 * seed + 1000 + j
        th_in, _ = H.train(sj, set(), T)
        phi_in[j] = phi_of(H, th_in, st.XR, st.yR)
        print(f"[seed {seed}] shadow {j + 1}/{S} in done ({time.time() - t0:.1f}s)", flush=True)
        th_out, c_out = H.train(sj, W, T)
        e = {"method": f"out_shadow_{j}", "theta": th_out, "cr": c_out["client_rounds"],
             "canary": None, "out_j": j}
        row, acc, val = emit_row(H, st, e, None)
        rows.append(row)
        _print_row(seed, row, acc, val)
        write_csv(csv_path, rows)
        phi_out[j] = phi_of(H, th_out, st.XR, st.yR)
        val_out[j] = val
        print(f"[seed {seed}] shadow {j + 1}/{S} out done ({time.time() - t0:.1f}s)", flush=True)
    return phi_in, phi_out, val_out


def stage_paths(args, seed: int, stage: str, ids: Optional[Sequence[int]] = None):
    """Output files of one stage session: (csv, npz, reveal, tag). The prefix is --out
    without its extension."""
    prefix = os.path.splitext(args.out)[0]
    if stage == "targets":
        tag = "targets"
        csv_p = f"{prefix}_s{seed}_targets.csv"
        npz_p = f"{prefix}_s{seed}_targets_phi.npz"
    else:
        tag = "shadows_" + "_".join(str(int(i)) for i in ids)
        csv_p = f"{prefix}_s{seed}_{tag}.csv"
        npz_p = f"{prefix}_s{seed}_{tag}.npz"
    return csv_p, npz_p, f"{prefix}_s{seed}_{tag}_reveal.json", tag


def save_stage(npz_path: str, args, device, st: SimpleNamespace, res: Dict, stage: str) -> None:
    """Phi arrays (float64, exact) and the identity fields that combine_ulira.py checks."""
    common = dict(seed=np.int64(st.seed), S=np.int64(args.shadows),
                  n_records=np.int64(len(st.yR)), record_hash=np.array(st.record_hash),
                  config_hash=np.array(config_hash(args)), device=np.array(str(device)))
    if stage == "targets":
        names = list(res["phi"])
        arrays = dict(methods=np.array(names), phi=np.stack([res["phi"][m] for m in names]),
                      val_T=np.float64(res["val_T"]), max_drop=np.float64(args.max_drop), **common)
    else:
        ids = sorted(res["phi_in"])
        arrays = dict(ids=np.array(ids, np.int64),
                      phi_in=np.stack([res["phi_in"][j] for j in ids]),
                      phi_out=np.stack([res["phi_out"][j] for j in ids]),
                      val_out=np.array([res["val_out"][j] for j in ids], np.float64), **common)
    np.savez(npz_path, **arrays)
    print(f"[seed {st.seed}] wrote {os.path.abspath(npz_path)}", flush=True)


def run_seed(H: Harness, seed: int, rows: List[Dict], csv_path: str, stage: str = "all",
             shadow_ids: Optional[Sequence[int]] = None) -> Dict:
    """Run one seed. stage all: targets, all shadows, and U-LiRA in process (rows get
    the U-LiRA columns). stage targets: targets only. stage shadows: the given ids only.
    Returns the seed setup and the stage outputs for save_stage."""
    a = H.args
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    st = seed_setup(H, seed, t0)
    S = a.shadows
    start = len(rows)

    tg = run_targets(H, st, rows, csv_path, t0) if stage in ("all", "targets") else None
    if stage == "targets":
        return {"st": st, "tg": tg}
    ids = list(shadow_ids) if stage == "shadows" else list(range(S))
    phi_in, phi_out, val_out = run_shadows(H, st, ids, rows, csv_path, t0)
    print(f"[seed {seed}] shadows trained ({time.time() - t0:.1f}s)", flush=True)
    if stage == "shadows":
        return {"st": st, "sh": {"phi_in": phi_in, "phi_out": phi_out, "val_out": val_out}}

    n = len(st.yR)
    PI = np.stack([phi_in[j] for j in range(S)]) if S else np.zeros((0, n))
    PO = np.stack([phi_out[j] for j in range(S)]) if S else np.zeros((0, n))
    by_method = {r["method"]: r for r in rows[start:]}
    for j in range(S):
        gate_row(by_method[f"out_shadow_{j}"], val_out[j], tg["val_T"], a.max_drop)
    thr = apply_ulira(seed, by_method, PI, PO, tg["phi"])
    write_csv(csv_path, rows)
    thr = float("nan") if thr is None else thr
    print(f"[seed {seed}] ULiRA LOO threshold {thr:.4f} over {S} out-shadows; "
          f"seed time {time.time() - t0:.1f}s", flush=True)
    return {"st": st}


def write_reveal(path: str, args, H: Harness, commit: str) -> None:
    payload = {"mode": args.reveal}
    if args.reveal == "salted":
        assert hashlib.sha256(H.reveal_salt).hexdigest() == commit
        payload.update({"commitment_sha256": commit, "salt_hex": H.reveal_salt.hex()})
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"reveal record written to {os.path.abspath(path)}", flush=True)



def resolve_args(args):
    if args.n_clients is None:
        args.n_clients = DATASETS[args.dataset]["clients"]
    if args.out is None:
        args.out = os.path.join("results", f"deep_{args.dataset}.csv")
    if args.smoke:
        args.n_clients = min(args.n_clients, 20)
        args.per_client = min(args.per_client, 30)
        args.wave = min(args.wave, 10)
    if args.folds < 1:
        raise SystemExit("--folds must be >= 1")
    if args.folds > max(args.m, 1):
        raise SystemExit("--folds must not exceed --m (pairs per client)")
    if args.sealed_folds != 0 and not 2 <= args.sealed_folds <= args.m:
        raise SystemExit("--sealed-folds must be 0 (off) or between 2 and --m (pairs per client)")
    if args.sealed_pilot_frac is not None:
        if args.sealed_folds < 2:
            raise SystemExit("--sealed-pilot-frac needs --sealed-folds >= 2")
        if not 0 < args.sealed_pilot_frac < 1:
            raise SystemExit("--sealed-pilot-frac must be in (0, 1)")
        n_pilot = max(1, math.ceil(args.sealed_pilot_frac * args.m))
        if args.m - n_pilot < args.sealed_folds - 1:
            raise SystemExit(f"--sealed-pilot-frac leaves {args.m - n_pilot} pairs of --m "
                             f"{args.m} for {args.sealed_folds - 1} audit folds; each needs one")
    if args.sealed_r_max is None:
        args.sealed_r_max = args.r_max
    if args.shadows == 1:
        raise SystemExit("--shadows must be 0 or >= 2 (leave-one-out threshold needs two)")
    if args.canary_repeat < 1:
        raise SystemExit("--canary-repeat must be >= 1")
    if args.stage == "shadows":
        if not args.shadow_ids:
            raise SystemExit("--stage shadows needs --shadow-ids")
        ids = list(args.shadow_ids)
        if len(set(ids)) != len(ids) or any(not 0 <= i < args.shadows for i in ids):
            raise SystemExit(f"--shadow-ids must be distinct integers in 0..{args.shadows - 1}")
        args.shadow_ids = sorted(ids)
    elif args.shadow_ids:
        raise SystemExit("--shadow-ids is only used with --stage shadows")
    return args


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Federated unlearning with real-record leakage.")
    p.add_argument("--dataset", choices=["cifar10", "femnist"], default="cifar10")
    p.add_argument("--smoke", action="store_true", help="tiny random data, no download")
    p.add_argument("--n-clients", type=int, default=None)
    p.add_argument("--per-client", type=int, default=100)
    p.add_argument("--dirichlet", type=float, default=0.3)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--cifar-source", choices=["hf", "torchvision"], default="hf",
                   help="hf: parquet files of uoft-cs/cifar10 (falls back to torchvision on failure)")
    p.add_argument("--cnn", choices=["small", "large"], default="small",
                   help="CIFAR-10 model. small (default): conv32-conv64-pool-conv128-pool, "
                        "adaptive 2x2 avg pool, fc256, fc10 (227,146 params). large: same conv "
                        "stack with no adaptive pool, 8x8x128 map flattened into fc256, fc10 "
                        "(about 2.2M params). FEMNIST uses its own CNN for both values.")
    p.add_argument("--canary-repeat", type=int, default=1,
                   help="R: each client's in-twin canaries are included R times in its local "
                        "training set (duplicates). Ghosts are never trained on. Real-record "
                        "twins are not repeated. Record counts for weights and cost include "
                        "the repeats.")
    p.add_argument("--m", type=int, default=10, help="canary pairs per client")
    p.add_argument("--folds", type=int, default=1)
    p.add_argument("--sealed-folds", type=int, default=0,
                   help="icr_sealed: total folds F including one pilot fold. 0 disables the "
                        "method; otherwise 2 <= F <= --m")
    p.add_argument("--sealed-block", type=int, default=10,
                   help="icr_sealed: first recovery block in rounds, doubled after each audit")
    p.add_argument("--sealed-r-max", type=int, default=None,
                   help="icr_sealed: total recovery rounds (default: --r-max)")
    p.add_argument("--sealed-pilot-frac", type=float, default=None,
                   help="icr_sealed: pilot fold holds max(1, ceil(frac * --m)) pairs per client, "
                        "the audit folds share the rest. Needs --sealed-folds >= 2. Default: "
                        "the pilot is one labelling of i % F")
    p.add_argument("--sealed-gate", type=int, default=0, choices=[0, 1],
                   help="icr_sealed: 1 reveals a fold only for a candidate that passes the "
                        "validation guard; failing candidates are skipped (gated_skips)")
    p.add_argument("--real-twins", action="store_true")
    p.add_argument("--real-frac", type=float, default=0.2)
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--p", type=float, default=0.2, help="participation probability")
    p.add_argument("--min-participants", type=int, default=5)
    p.add_argument("--local-epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--clip", type=float, default=10.0)
    p.add_argument("--server-lr", type=float, default=1.0)
    p.add_argument("--wave", type=int, default=10)
    p.add_argument("--shadows", type=int, default=16)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--eps", type=float, default=0.2)
    p.add_argument("--early-tol", type=float, default=0.01)
    p.add_argument("--block", type=int, default=5)
    p.add_argument("--r-max", type=int, default=60)
    p.add_argument("--max-drop", type=float, default=0.03,
                   help="ICR and gate: allowed validation-accuracy drop vs the original model")
    p.add_argument("--fr-sigma", type=float, default=0.05)
    p.add_argument("--calib-interval", type=int, default=2, help="federaser: visit every k-th round")
    p.add_argument("--reveal", choices=["salted", "local"], default="salted",
                   help="salted: keyed-hash reveal order under a committed secret salt; "
                        "local: VOUCH draws it from OS entropy")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--amp", action="store_true",
                   help="fp16 autocast with a GradScaler for local training and evaluation on "
                        "CUDA. No-op on CPU. Off by default.")
    p.add_argument("--stage", choices=["all", "targets", "shadows"], default="all",
                   help="all: original, operators, shadows and U-LiRA in one run (default). "
                        "targets: original and operators, saving their U-LiRA phi to "
                        "<out>_s<seed>_targets_phi.npz. shadows: only --shadow-ids, saving "
                        "<out>_s<seed>_shadows_<ids>.npz and .csv. Use combine_ulira.py "
                        "afterwards. --out gives the prefix (its extension is dropped).")
    p.add_argument("--shadow-ids", type=int, nargs="+", default=None,
                   help="with --stage shadows: the shadow indices to train, e.g. 0 1")
    p.add_argument("--out", default=None, help="CSV path (default results/deep_<dataset>.csv)")
    return resolve_args(p.parse_args(argv))


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    _require_vouch()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"device={device} torch={torch.__version__} dataset={args.dataset} "
          f"smoke={args.smoke} seeds={args.seeds} rounds={args.rounds} "
          f"shadows={args.shadows} m={args.m} folds={args.folds} "
          f"real_twins={args.real_twins} reveal={args.reveal} cnn={args.cnn} "
          f"canary_repeat={args.canary_repeat} stage={args.stage} "
          f"shadow_ids={args.shadow_ids} amp={args.amp}", flush=True)
    if args.amp and device.type != "cuda":
        print("--amp has no effect on this device; running in fp32", flush=True)
    t0 = time.time()
    if args.smoke:
        raw = smoke_raw(args)
    elif args.dataset == "cifar10":
        raw = load_cifar(args)
    else:
        raw = load_femnist(args)
    need = args.n_clients * 2 * args.m
    if need > len(raw["pool_y"]) and not args.smoke:
        raise SystemExit(f"canary pool too small: need n_clients*2*m = {need} images, "
                         f"pool has {len(raw['pool_y'])}. Reduce --n-clients or --m.")
    H = Harness(args, raw, device)
    commit = hashlib.sha256(H.reveal_salt).hexdigest()
    if args.reveal == "salted":
        print(f"reveal commitment sha256={commit} (salt withheld until all audits finish)",
              flush=True)
    print(f"model params={H.P} data loaded ({time.time() - t0:.1f}s)", flush=True)

    if args.stage == "all":
        rows: List[Dict] = []
        for seed in args.seeds:
            run_seed(H, seed, rows, args.out)
            write_csv(args.out, rows)
            print(f"[seed {seed}] wrote {len(rows)} rows to {os.path.abspath(args.out)}", flush=True)
        # The salt is revealed only now, after every audit has run.
        write_reveal(os.path.splitext(args.out)[0] + "_reveal.json", args, H, commit)
    else:
        reveal_paths = []
        for seed in args.seeds:
            csv_p, npz_p, rev_p, _ = stage_paths(args, seed, args.stage, args.shadow_ids)
            srows: List[Dict] = []
            res = run_seed(H, seed, srows, csv_p, args.stage, args.shadow_ids)
            write_csv(csv_p, srows)
            save_stage(npz_p, args, device, res["st"],
                       res["tg"] if args.stage == "targets" else res["sh"], args.stage)
            print(f"[seed {seed}] wrote {len(srows)} rows to {os.path.abspath(csv_p)}", flush=True)
            reveal_paths.append(rev_p)
        for rev_p in reveal_paths:
            write_reveal(rev_p, args, H, commit)
    print(f"done in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
