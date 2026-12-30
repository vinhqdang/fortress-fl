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
                     r"of the same runs are listed for comparison."
                     + (r" U-LiRA uses 4 in- and 4 out-shadow models per seed trained in this setting "
                        r"($m=36$), with the threshold defined as for Table~\ref{tab:sdeep}."
                        if g.ulira_run.all() else r" No U-LiRA was run."))
        table(g, "tab:ssealed", "CIFAR-10 with sealed ICR ($m=36$)", lines)
        gs = g[g.method.str.startswith("out_shadow")]
        if len(gs):
            lines.append(
                f"Out-shadow models at $m=36$ ({len(gs)} over {gs.seed.nunique()} seeds): the canary "
                f"audit certified {int((gs.status_canary == 'ISSUED').sum())} of them; U-LiRA flagged "
                f"{int(gs.ulira_leaky.sum())}, at most one per seed by construction. The thresholds are "
                + ", ".join(f"${gs[gs.seed == s_].ulira_mean_lr.quantile(0.95):.2f}$" for s_ in sorted(gs.seed.unique()))
                + " for seeds 0, 1 and 2.")
            t = lambda me: g[g.method == me].ulira_mean_lr
            vs = load("deep_cifar10sealedv2")
            vi = vs[(vs.method == "icr_sealed") & (vs.status_canary == "ISSUED")]
            lines.append(
                "U-LiRA flagged the original model in every seed (mean log-likelihood ratio "
                f"${t('none').min():.2f}$ to ${t('none').max():.2f}$) and no exact retrain, unsealed ICR or sealed "
                "ICR release. Two of the three sealed releases are the exact retrain, so only seed~1 "
                f"tests a certified sealed model (${t('icr_sealed').iloc[1]:.2f}$); the certified model of the "
                f"variant in Table~\\ref{{tab:sv2}} was not flagged either (seed~{int(vi.seed.iloc[0])}, "
                f"${vi.ulira_mean_lr.iloc[0]:.2f}$). U-LiRA also flagged early-stopped retraining in "
                f"{int(g[g.method == 'retrain_early'].ulira_leaky.sum())} seeds and FedEraser-style recovery in "
                f"{int(g[g.method == 'federaser'].ulira_leaky.sum())}, which the canary audit certified. Their ratios "
                f"(${min(t('retrain_early').min(), t('federaser').min()):.2f}$ to "
                f"${max(t('retrain_early').max(), t('federaser').max()):.2f}$) are close to those of the out-shadow "
                f"models (${gs.ulira_mean_lr.min():.2f}$ to ${gs.ulira_mean_lr.max():.2f}$) and far from the original's. "
                "Early-stopped retraining never uses the wave's data, so its flags are false alarms: the "
                "threshold comes from four shadow models trained for all 100 rounds and is not calibrated for "
                "models trained for 10 to 40. FedEraser-style recovery does not train on the wave's data "
                "either, but it rescales its updates to norms stored while the wave took part, so residual "
                "influence cannot be excluded for it.")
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
                  r"\caption{Sealed variants: honest sealed ICR (certified, fallbacks, mean "
                  r"rounds including fallback retraining; $^{\ast}$client rounds relative to retraining) and the sealed scrubbing "
                  r"attack (certified, false). 20 seeds for the small models, 3 for CIFAR-10.}"
                  r"\label{tab:sv2}",
                  r"\begin{tabular}{@{}llccccc@{}}\toprule",
                  r"Setting & Var. & Certified & Fallback & Rounds & Scrub cert. & False \\\midrule"]
        lines += rows + [r"\bottomrule\end{tabular}\end{table}"]
    p5 = os.path.join(UN, "s5_opened.csv")
    if os.path.exists(p5):
        o = pd.read_csv(p5)
        o = o[o.status == "ISSUED"]
        rng_ = lambda x: "--" if x.dropna().empty else (
            f"${x.mean():.2f}$ [${x.min():.2f}$, ${x.max():.2f}$]")
        lines += ["", r"\textbf{Advantage on opened, audited and sealed folds.} Table~\ref{tab:s_opened} "
                  r"evaluates every certified model of arms (b) and (c) of Table~\ref{tab:s_sealed} on "
                  r"the pairs opened before it was committed, on the audited fold, and on all folds that "
                  r"were sealed at the commitment (the set of Theorem~A.3). No certified model reached "
                  r"$|\Delta|=0.2$ on its audited fold. The other columns are "
                  r"not covered at level $\alpha$: on opened folds the advantage moved to strongly "
                  r"negative values, most of all under scrubbing, and the average over the whole wave "
                  rf"reached $|\Delta|\ge0.2$ in {int((o.d_wave.abs() >= 0.2 - 1e-9).sum())} of {len(o)} "
                  r"certified models.",
                  r"\begin{table*}[!ht]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
                  r"\caption{Realised advantage $\Delta$ of the loss score of certified models: mean "
                  r"[min, max] over the certified runs (20 seeds, $m=12$, four folds). Folds opened "
                  r"earlier: pilot and failed audits; the attack does not open the pilot, which then "
                  r"counts as sealed. $|\Delta_{\rm wave}|\ge0.2$: number of certified runs.}"
                  r"\label{tab:s_opened}",
                  r"\begin{adjustbox}{max width=\textwidth,center}\begin{tabular}{@{}llccccccc@{}}\toprule",
                  r"Setting & Arm & Certified & Pairs opened/audited/sealed & Opened earlier & Audited "
                  r"fold & Sealed at commitment & Whole wave & $|\Delta_{\rm wave}|\ge0.2$ "
                  r"\\\midrule"]
        for ds, lab_ in (("synthetic", "Synthetic linear"), ("har", "HAR MLP"), ("nbaiot", "N-BaIoT MLP")):
            for arm, al in (("b_sealed_attack", "(b) scrubbing"), ("c_sealed_icr", "(c) honest ICR")):
                x = o[(o.ds == ds) & (o.arm == arm)]
                if x.empty:
                    lines.append(f"{lab_} & {al} & 0/20 & -- & -- & -- & -- & -- & -- \\\\")
                    continue
                n = "/".join(f"{x[c].mean():.0f}" for c in ("n_opened", "n_audited", "n_sealed"))
                lines.append(f"{lab_} & {al} & {len(x)}/20 & {n} & {rng_(x.d_opened)} & "
                             f"{rng_(x.d_audited)} & {rng_(x.d_sealed)} & {rng_(x.d_wave)} & "
                             f"{int((x.d_wave.abs() >= 0.2 - 1e-9).sum())} \\\\")
        lines += [r"\bottomrule\end{tabular}\end{adjustbox}\end{table*}"]
    p4 = os.path.join(UN, "s4_fold_escrow.csv")
    if os.path.exists(p4):
        e = pd.read_csv(p4)
        ab = e[e.frac > 0]
        lines += ["", r"\textbf{Fold-wise escrow inside sealed ICR.} Sealed ICR (three audit folds and a "
                  r"pilot, $m=12$) was run with 0, 25 and 50\% of the wave absent. For absent clients the "
                  r"witnesses released the sub-seed of one fold per audit, after the commitment of that "
                  r"audit was in the ledger. Table~\ref{tab:s_foldescrow} gives the outcomes. "
                  f"The released model, status and rounds equalled those of the run with everyone "
                  f"present in {int(ab.same_as_present.sum())} of {len(ab)} runs, every rebuilt fold "
                  r"matched its committed digest, and the ledger check (commitment before every "
                  f"opening) passed in all {len(e)} runs. In "
                  f"{int((ab.folds_still_sealed > 0).sum())} of the {len(ab)} runs with absent clients "
                  r"at least one of their folds was still sealed at the end; with whole-seed escrow the "
                  r"holder of the seed would have known all four from the first audit.",
                  r"\begin{table}[!ht]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
                  r"\caption{Sealed ICR with fold-wise escrow (20 seeds, three witnesses, threshold two): "
                  r"waves certified, fallbacks, share bytes for the fleet and time to rebuild one fold "
                  r"of one client. The canaries are drawn from fold sub-seeds, so the counts are not "
                  r"paired with Table~\ref{tab:s_sealed}.}\label{tab:s_foldescrow}",
                  r"\begin{tabular}{@{}lccccc@{}}\toprule",
                  r"Setting & Absent & Certified & Fallback & Shares (kB) & Rebuild (ms) \\\midrule"]
        for ds, lab_ in (("synthetic", "Synthetic linear"), ("har", "HAR MLP")):
            for fr in (0.0, 0.25, 0.5):
                x = e[(e.ds == ds) & (e.frac == fr)]
                ms = "--" if fr == 0 else f"{x.recon_ms_per_fold.mean():.2f}"
                lines.append(f"{lab_} & {100 * fr:.0f}\\% & {int((x.status == 'ISSUED').sum())}/{len(x)} & "
                             f"{int((x.status != 'ISSUED').sum())} & {x.share_bytes.mean() / 1e3:.1f} & {ms} \\\\")
        lines += [r"\bottomrule\end{tabular}\end{table}"]
    with open(OUT, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {OUT}: cifar {len(d)} rows" + (f", femnist {len(f)} rows" if f is not None else ""))


if __name__ == "__main__":
    main()
