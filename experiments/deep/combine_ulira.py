#!/usr/bin/env python3
"""
Combine the staged outputs of fl_unlearn_torch.py into the full per-seed CSV.

fl_unlearn_torch.py --stage targets writes <prefix>_s<seed>_targets.csv and
<prefix>_s<seed>_targets_phi.npz. --stage shadows --shadow-ids ... writes
<prefix>_s<seed>_shadows_<ids>.csv and .npz. For each seed this script loads the
targets file and every shadows file, checks that they share the wave's record hash,
the configuration hash, the seed and the number of shadows, and that the shadow ids
cover 0..S-1 exactly once. It then computes the U-LiRA columns with the same function
the in-process path uses, fills the utility and gate columns of the shadow rows from
the original model's validation accuracy, and writes <prefix>_s<seed>_combined.csv.
The input files are not changed.

Usage:
    python combine_ulira.py --dir results --prefix deep_cifar10 --seeds 0 1 2

Needs numpy, and torch for the import of fl_unlearn_torch.py (no VOUCH).
"""

import argparse
import csv
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fl_unlearn_torch as fl  # noqa: E402


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def check_same(label, got, ref, path):
    if got != ref:
        raise SystemExit(f"{label} mismatch in {path}: {got!r} vs {ref!r}")


def combine_seed(d, prefix, seed):
    t_csv = os.path.join(d, f"{prefix}_s{seed}_targets.csv")
    t_npz = os.path.join(d, f"{prefix}_s{seed}_targets_phi.npz")
    if not (os.path.exists(t_csv) and os.path.exists(t_npz)):
        raise SystemExit(f"seed {seed}: missing {t_csv} or {t_npz}")
    T = load_npz(t_npz)
    ref_hash = str(T["record_hash"])
    ref_cfg = str(T["config_hash"])
    S = int(T["S"])
    max_drop = float(T["max_drop"])
    val_T = float(T["val_T"])
    methods = [str(m) for m in T["methods"]]
    target_phi = {m: T["phi"][i] for i, m in enumerate(methods)}
    t_rows = read_rows(t_csv)
    check_same("target CSV methods", [r["method"] for r in t_rows], methods, t_csv)
    print(f"[seed {seed}] targets: {len(methods)} models, {int(T['n_records'])} wave records, "
          f"device {T['device']}, S={S}", flush=True)

    shadow_files = sorted(glob.glob(os.path.join(d, f"{prefix}_s{seed}_shadows_*.npz")))
    if not shadow_files:
        raise SystemExit(f"seed {seed}: no {prefix}_s{seed}_shadows_*.npz files in {d}")
    phi_in, phi_out, val_out, shadow_rows = {}, {}, {}, {}
    for f in shadow_files:
        Z = load_npz(f)
        check_same("seed", int(Z["seed"]), seed, f)
        check_same("record hash", str(Z["record_hash"]), ref_hash, f)
        check_same("config hash", str(Z["config_hash"]), ref_cfg, f)
        check_same("S", int(Z["S"]), S, f)
        if str(Z["device"]) != str(T["device"]):
            print(f"warning: {os.path.basename(f)} ran on {Z['device']}, targets on {T['device']}",
                  flush=True)
        for k, j in enumerate(int(i) for i in Z["ids"]):
            if j in phi_in:
                raise SystemExit(f"seed {seed}: shadow {j} appears in more than one file")
            phi_in[j] = Z["phi_in"][k]
            phi_out[j] = Z["phi_out"][k]
            val_out[j] = float(Z["val_out"][k])
        s_rows = read_rows(f[: -len(".npz")] + ".csv")
        for r in s_rows:
            shadow_rows[r["method"]] = r
    if sorted(phi_in) != list(range(S)):
        raise SystemExit(f"seed {seed}: shadow ids {sorted(phi_in)} do not cover 0..{S - 1}")
    s_row_list = []
    for j in range(S):
        name = f"out_shadow_{j}"
        if name not in shadow_rows:
            raise SystemExit(f"seed {seed}: no CSV row for {name}")
        s_row_list.append(shadow_rows[name])
        fl.gate_row(shadow_rows[name], val_out[j], val_T, max_drop)

    PI = np.stack([phi_in[j] for j in range(S)]) if S else np.zeros((0, int(T["n_records"])))
    PO = np.stack([phi_out[j] for j in range(S)]) if S else np.zeros((0, int(T["n_records"])))
    all_rows = t_rows + s_row_list
    by_method = {r["method"]: r for r in all_rows}
    thr = fl.apply_ulira(seed, by_method, PI, PO, target_phi)
    thr = float("nan") if thr is None else thr
    print(f"[seed {seed}] ULiRA LOO threshold {thr:.4f} over {S} out-shadows", flush=True)

    out = os.path.join(d, f"{prefix}_s{seed}_combined.csv")
    fl.write_csv(out, all_rows)
    print(f"[seed {seed}] wrote {len(all_rows)} rows to {os.path.abspath(out)}", flush=True)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="Combine staged U-LiRA outputs per seed.")
    p.add_argument("--dir", default=".", help="directory holding the staged outputs")
    p.add_argument("--prefix", required=True, help="file prefix, e.g. deep_cifar10 (no seed)")
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    a = p.parse_args(argv)
    for seed in a.seeds:
        combine_seed(a.dir, a.prefix, seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
