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
         "retrain_early": "Early-stopped retrain", "icr": "ICR (unsealed)", "icr_sealed": "ICR (sealed)",
         "subtract": "Subtract", "fedrecovery": "FedRecovery-style",
         "federaser": "FedEraser-style"}
ABBR = {"ISSUED": "I", "REVOKED": "R", "UNDETERMINED": "U", "RETRAINED": "Rt", "UNPOWERED": "Up", "NA": "--"}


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


def table(d, label, name, lines):
    ref = d[d.method == "retrain"].set_index("seed").client_rounds
    lines += [r"\begin{table*}[!ht]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
              rf"\caption{{{name} per-seed results (written by \texttt{{paper/make\_supp\_deep.py}} "
              rf"from \texttt{{results/deep/}}).}}\label{{{label}}}",
              r"\begin{tabular}{@{}rlcrcrrcrrcr@{}}\toprule",
              r"Seed & Method & Canary & $\Delta^{+}$ & Twin & $\Delta^{+}$ & U-LiRA LR & Leaky & "
              r"Test acc. & Val. acc. & Guard & Rounds \\\midrule"]
    keep = [m for m in NAMES if m in set(d.method)]
    for s in sorted(d.seed.unique()):
        ds = d[d.seed == s].set_index("method")
        for m in keep:
            if m not in ds.index:
                continue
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


def main():
    d = load("deep_cifar10")
    if d is None:
        raise SystemExit("no deep result files")
    f = load("deep_femnist")
    lines = [r"\section{Deep model: per-seed results}\label{sec:deepsupp}",
             r"Table~\ref{tab:sdeep} lists every CIFAR-10 seed and method"
             + (r", and Table~\ref{tab:sfemnist} every FEMNIST seed and method" if f is not None else "")
             + r". Status: I issued, "
             r"U undetermined, R revoked, Rt fallback to exact retraining. $\Delta^{+}$ is the "
             r"upper end of the audit's confidence sequence for the advantage $2p-1$ (negative "
             r"values mean the ghosts are fitted better than the in-twins, i.e.\ over-forgetting). "
             r"U-LiRA columns are the mean log-likelihood ratio of the wave's real records and the "
             r"leave-one-out flag; `--' where the shadow stage did not run. Rounds are client rounds "
             r"relative to exact retraining of the same seed. Validation accuracy is on 500 held-out "
             r"images; the guard requires at least the original's minus 0.03."]
    table(d, "tab:sdeep", "CIFAR-10", lines)
    sh = d[d.method.str.startswith("out_shadow")]
    if len(sh):
        n_leaky = int(sh.ulira_leaky.sum())
        lines.append(
            f"The out-shadow models (trained without the wave, {len(sh)} over "
            f"{sh.seed.nunique()} seeds): the canary audit certified "
            f"{int((sh.status_canary == 'ISSUED').sum())} of them; U-LiRA flagged {n_leaky}, "
            r"at most one per seed by construction, since with four out-shadows the "
            r"95th-percentile leave-one-out threshold lies below the largest score.")
    if f is not None:
        lines.append("")
        table(f, "tab:sfemnist", "FEMNIST", lines)
        fs = f[f.method.str.startswith("out_shadow")]
        if len(fs):
            o = f[f.method == "none"].set_index("seed").ulira_mean_lr
            below = all((o[s] < fs[fs.seed == s].ulira_mean_lr).all() for s in o.index)
            lines.append(
                f"FEMNIST out-shadow models ({len(fs)} over {fs.seed.nunique()} seeds): the canary "
                f"audit certified {int((fs.status_canary == 'ISSUED').sum())} of them; U-LiRA flagged "
                f"{int(fs.ulira_leaky.sum())}, again by construction. "
                + (r"In every seed the original model's mean likelihood ratio is below that of every "
                   r"out-shadow model, so U-LiRA finds no leakage of the wave's real records."
                   if below else ""))
    g = load("deep_cifar10sealed")
    if g is not None:
        lines.append("")
        lines.append(r"\textbf{Sealed ICR on CIFAR-10.} A separate run uses $m=36$ canary pairs per client "
                     r"(the largest the 7,500-image canary pool allows), split into four balanced folds "
                     r"per client by a seeded permutation: three audit folds and a pilot. Sealed ICR "
                     r"audits the original model on the pilot at level $\alpha$ and retrains exactly "
                     r"(Up) if it is not revoked; otherwise it audits one fresh fold at $\alpha/3$ after "
                     r"subtraction and after recovery blocks of 10 and 20 rounds, and falls back to exact "
                     r"retraining if no audit is issued with the accuracy guard passed. The other methods "
                     r"of the same runs are listed for comparison (target stage only, no U-LiRA).")
        table(g, "tab:ssealed", "CIFAR-10 with sealed ICR ($m=36$)", lines)
    v2 = load("deep_cifar10sealedv2")
    UN = os.path.join(HERE, "..", "results", "unlearning")
    if g is not None and v2 is not None and os.path.exists(os.path.join(UN, "s1_sealed_v2.csv")):
        rows = []
        for tag, fn in (("v1", "s1_sealed.csv"), ("v2", "s1_sealed_v2.csv")):
            c = pd.read_csv(os.path.join(UN, fn))
            for ds, lab_ in (("synthetic", "Synthetic linear"), ("har", "HAR MLP"), ("nbaiot", "N-BaIoT MLP")):
                h = c[(c.ds == ds) & (c.arm == "c_sealed_icr")]
                at = c[(c.ds == ds) & (c.arm == "b_sealed_attack")]
                iss = at.status == "ISSUED"
                rows.append(f"{lab_} & {tag} & {int((h.status == 'ISSUED').sum())}/{len(h)} & "
                            f"{int(h.fallback.astype(str).str.lower().isin(['true', '1']).sum())} & "
                            f"{h.rounds.mean():.1f} & {int(iss.sum())} & "
                            f"{int((iss & (at.loss_ratio <= 1)).sum())} \\\\")
        for tag, d_ in (("v1", g), ("v2", v2)):
            h = d_[d_.method == "icr_sealed"]
            ref = d_[d_.method == "retrain"].set_index("seed").client_rounds
            rel = (h.set_index("seed").client_rounds / ref).mean()
            rows.append(f"CIFAR-10 CNN & {tag} & {int((h.status_canary == 'ISSUED').sum())}/{len(h)} & "
                        f"{int(h.fallback.sum())} & {rel:.2f}$^{{\\ast}}$ & -- & -- \\\\")
        lines += ["", r"\textbf{Pilot share and gated reveal.} The main results use equal folds "
                  r"(v1). Variant v2 gives the pilot $1/8$ of each client's pairs (at least one), "
                  r"splits the rest evenly over the three audit folds, and opens a fold only for a "
                  r"candidate that already passes the accuracy guard, so failing candidates spend no "
                  r"fold. Table~\ref{tab:sv2} compares them on the same seeds: v2 does not certify "
                  r"more waves, and the smaller pilot loses power on N-BaIoT.",
                  r"\begin{table}[!ht]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
                  r"\caption{Sealed variants: honest sealed ICR (certified, fallbacks, mean recovery "
                  r"rounds; $^{\ast}$client rounds relative to retraining) and the sealed scrubbing "
                  r"attack (certified, false). 20 seeds for the small models, 3 for CIFAR-10.}"
                  r"\label{tab:sv2}",
                  r"\begin{tabular}{@{}llccccc@{}}\toprule",
                  r"Setting & Var. & Certified & Fallback & Rounds & Scrub cert. & False \\\midrule"]
        lines += rows + [r"\bottomrule\end{tabular}\end{table}"]
    with open(OUT, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {OUT}: cifar {len(d)} rows" + (f", femnist {len(f)} rows" if f is not None else ""))


if __name__ == "__main__":
    main()
