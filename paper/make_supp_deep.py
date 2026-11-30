#!/usr/bin/env python3
"""Write paper/supp_deep.tex from the per-seed deep-model result files in results/deep/.

Uses <prefix>_s<seed>_combined.csv when it exists (targets and U-LiRA), otherwise
<prefix>_s<seed>_targets.csv (no U-LiRA columns). No number is typed by hand.
"""
import glob
import os
import re

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "deep")
OUT = os.path.join(HERE, "supp_deep.tex")

NAMES = {"none": "None (original)", "retrain": "Exact retrain",
         "retrain_early": "Early-stopped retrain", "icr": "ICR (unsealed)",
         "subtract": "Subtract", "fedrecovery": "FedRecovery-style",
         "federaser": "FedEraser-style"}
ABBR = {"ISSUED": "I", "REVOKED": "R", "UNDETERMINED": "U", "RETRAINED": "Rt", "NA": "--"}


def load(prefix):
    seeds = sorted({int(m.group(1)) for f in glob.glob(os.path.join(RES, f"{prefix}_s*_*.csv"))
                    for m in [re.search(r"_s(\d+)_", os.path.basename(f))] if m})
    frames = []
    for s in seeds:
        comb = os.path.join(RES, f"{prefix}_s{s}_combined.csv")
        tgt = os.path.join(RES, f"{prefix}_s{s}_targets.csv")
        f = comb if os.path.exists(comb) else tgt
        d = pd.read_csv(f)
        d["ulira_run"] = int(f == comb)
        frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else None


def fmt(x, nd=3):
    return "--" if pd.isna(x) or x == "" else f"{float(x):.{nd}f}"


def main():
    d = load("deep_cifar10")
    if d is None:
        raise SystemExit("no deep result files")
    ref = d[d.method == "retrain"].set_index("seed").client_rounds
    lines = [r"\section{Deep model: per-seed results}\label{sec:deepsupp}",
             r"Table~\ref{tab:sdeep} lists every CIFAR-10 seed and method. Status: I issued, "
             r"U undetermined, R revoked, Rt fallback to exact retraining. $\Delta^{+}$ is the "
             r"upper end of the audit's confidence sequence for the advantage $2p-1$ (negative "
             r"values mean the ghosts are fitted better than the in-twins, i.e.\ over-forgetting). "
             r"U-LiRA columns are the mean log-likelihood ratio of the wave's real records and the "
             r"leave-one-out flag; `--' where the shadow stage did not run. Rounds are client rounds "
             r"relative to exact retraining of the same seed. Validation accuracy is on 500 held-out "
             r"test-split images; the guard requires at least the original's minus 0.03.",
             r"\begin{table*}[!ht]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
             r"\caption{CIFAR-10 per-seed results (written by \texttt{paper/make\_supp\_deep.py} "
             r"from \texttt{results/deep/}).}\label{tab:sdeep}",
             r"\begin{tabular}{@{}rlcrcrrcrrcr@{}}\toprule",
             r"Seed & Method & Canary & $\Delta^{+}$ & Twin & $\Delta^{+}$ & U-LiRA LR & Leaky & "
             r"Test acc. & Val. acc. & Guard & Rounds \\\midrule"]
    keep = [m for m in NAMES if m in set(d.method)]
    for s in sorted(d.seed.unique()):
        ds = d[d.seed == s].set_index("method")
        for m in keep:
            r = ds.loc[m]
            lr = fmt(r.ulira_mean_lr, 2) if r.ulira_run else "--"
            leaky = (str(int(r.ulira_leaky)) if r.ulira_run and not pd.isna(r.ulira_leaky) else "--")
            rounds = f"{r.client_rounds / ref[s]:.2f}" if ref.get(s, 0) else "--"
            lines.append(f"{s} & {NAMES[m]} & {ABBR.get(r.status_canary, r.status_canary)} & "
                         f"{fmt(r.delta_upper_canary, 2)} & {ABBR.get(r.status_real, r.status_real)} & "
                         f"{fmt(r.delta_upper_real, 2)} & {lr} & {leaky} & {fmt(r.acc)} & "
                         f"{fmt(r.val_acc)} & {int(r.utility_ok)} & {rounds} \\\\")
        if s != d.seed.max():
            lines.append(r"\midrule")
    lines += [r"\bottomrule\end{tabular}\end{table*}"]
    sh = d[d.method.str.startswith("out_shadow")]
    if len(sh):
        n_leaky = int(sh.ulira_leaky.sum())
        lines.append(
            f"The out-shadow models (trained without the wave, {len(sh)} over "
            f"{sh.seed.nunique()} seeds): the canary audit certified "
            f"{int((sh.status_canary == 'ISSUED').sum())} of them; U-LiRA flagged {n_leaky}, "
            r"at most one per seed by construction, since with four out-shadows the "
            r"95th-percentile leave-one-out threshold lies below the largest score.")
    with open(OUT, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {OUT}: {len(d)} rows, seeds {sorted(d.seed.unique())}")


if __name__ == "__main__":
    main()
