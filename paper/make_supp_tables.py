"""Write paper/supp_tables.tex, the tables of supplement.tex, from results/unlearning/*.csv.

Run from the repository root:  python paper/make_supp_tables.py
No number in the output is typed by hand. Status cells are I/U/R[/O]: issued / undetermined
or unpowered / revoked [/ other statuses such as retrained or uncertified].
"""
import re

import pandas as pd
from scipy.stats import beta

OUT = "paper/supp_tables.tex"
R = lambda n: pd.read_csv(f"results/unlearning/{n}.csv")
NAME = {"synthetic": "Synthetic", "har": "HAR", "nbaiot": "N-BaIoT"}
lab = lambda ds, mo: f"{NAME[ds]} {mo}"

# Energy constants. The recorded columns of the result files use the defaults of
# fortress_fl/unlearning/system.py (1 nJ/FLOP, 100 nJ/bit) and exclude the canary reveal.
# Profile values below are recomputed from the recorded FLOPs and bytes.
E_FLOP = 0.6e-9                                     # Wi-Fi/BLE/NB-IoT/LoRa profiles, CPU typical
RADIO = [("Wi-Fi", 30e-9), ("BLE", 0.43e-6), ("NB-IoT", 5.7e-6), ("LoRa SF7", 52e-6)]
WIFI_BIT = 30e-9

out = []


def cp(k, n, a=0.05):
    """Clopper-Pearson interval for k successes out of n, in percent."""
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return 100 * lo, 100 * hi


def pct(k, n):
    lo, hi = cp(k, n)
    return f"{100 * k / n:.1f} [{lo:.1f}, {hi:.1f}]"


def sc(s):
    s = pd.Series(s).fillna("NA")
    i = int((s == "ISSUED").sum())
    r = int((s == "REVOKED").sum())
    u = int(s.isin(["UNDETERMINED", "UNPOWERED"]).sum())
    o = len(s) - i - r - u
    return f"{i}/{u}/{r}" + (f"/{o}" if o else "")


def truthy(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def tab(caption, label, header, rows, colspec, star=False, wide=False):
    spec = re.sub(r"@\{[^}]*\}", "", colspec)
    spec = re.sub(r"\{[^}]*\}", "", spec)
    star = star or sum(spec.count(c) for c in "lrcp") >= 5 or len(header) >= 5
    env = "table*" if star else "table"
    body = [" & ".join(header) + r" \\", r"\midrule"]
    body += [" & ".join(str(c) for c in r) + r" \\" for r in rows]
    tabular = [f"\\begin{{tabular}}{{{colspec}}}", r"\toprule", *body, r"\bottomrule", r"\end{tabular}"]
    width = r"\textwidth" if star else r"\columnwidth"
    tabular = [f"\\begin{{adjustbox}}{{max width={width},center}}"] + tabular + [r"\end{adjustbox}"]
    out.append("\n".join([f"\\begin{{{env}}}[!htbp]", r"\centering",
                          f"\\caption{{{caption}}}\\label{{{label}}}", r"\footnotesize",
                          r"\setlength{\tabcolsep}{3pt}", *tabular, f"\\end{{{env}}}", ""]))


def group(title):
    out.append(f"% ---- {title}")


SETTINGS4 = [("synthetic", "linear"), ("har", "linear"), ("har", "mlp"), ("nbaiot", "linear"), ("nbaiot", "mlp")]
POL = [("retrain", "Retrain (60)"), ("retrain_early", "Early-stopped retrain"), ("ladder", "Verify-then-escalate"),
       ("icr_q1.0", "ICR"), ("icr_q0.5", "ICR $q{=}0.5$"), ("icr_q0.25", "ICR $q{=}0.25$")]

# ------------------------------------------------------------ calibration (seeded / random)
group("calibration")
e7 = R("e7_calibration")
r3 = pd.concat([R(f"r3_{ds}_calibration").assign(ds=ds) for ds in ("har", "nbaiot")])
rv2 = R("rv2_beacon")


def cal_row(order, label, none, retr):
    n, npow = len(retr), len(none)
    kf = int((retr.status == "REVOKED").sum())
    ki = int((retr.status == "ISSUED").sum())
    kp = int((none.status == "REVOKED").sum())
    return [order, label, f"{n}", pct(kf, n), f"{100 * ki / n:.1f}", pct(kp, npow)]


rows = [cal_row("seeded", "Synthetic linear", e7[e7.method == "none"], e7[e7.method == "retrain"])]
for ds in ("har", "nbaiot"):
    for mo in ("linear", "mlp"):
        c = r3[(r3.ds == ds) & (r3.model == mo)]
        rows.append(cal_row("seeded", lab(ds, mo), c[c.method == "none"], c[c.method == "retrain"]))
pool_none = pd.concat([e7[e7.method == "none"], r3[r3.method == "none"]])
pool_retr = pd.concat([e7[e7.method == "retrain"], r3[r3.method == "retrain"]])
rows.append(cal_row("seeded", "\\textbf{Pooled}", pool_none, pool_retr))
for (ds, mo), g in rv2.groupby(["ds", "model"], sort=False):
    rows.append(cal_row("random", lab(ds, mo), g[g.method == "none"], g[g.method == "retrain"]))
rows.append(cal_row("random", "\\textbf{Pooled}", rv2[rv2.method == "none"], rv2[rv2.method == "retrain"]))
tab("Calibration with exactly retrained models (should not be flagged) and un-unlearned models (should be flagged). "
    "Seeded: the reveal order is seeded by the experiment seed. Random: drawn from operating-system entropy "
    "(\\texttt{rv2\\_beacon}, $T{=}30$). Intervals are 95\\% Clopper--Pearson.",
    "tab:s_calib", ["Reveal order", "Setting", "Runs", "Retrained flagged (\\%, 95\\% CI)",
                    "Retrained certified (\\%)", "Un-unlearned flagged (\\%, 95\\% CI)"], rows,
    "@{}llrccc@{}")

# ------------------------------------------------------------ cost (rv1), five settings
group("cost")
d = R("rv1_energy")
d["j_wifi"] = d.flops * E_FLOP + 8 * (d.bytes + d.reveal_bytes) * WIFI_BIT
rows = []
for (ds, mo), g0 in d.groupby(["ds", "model"], sort=False):
    for pk, pl in POL:
        g = g0[g0.policy == pk]
        e = g.j_wifi
        # A wave that needed no recovery round has no worst device: count it as zero.
        wd = "--" if g.worst_dev_mj.isna().all() else f"{g.worst_dev_mj.fillna(0).mean() / 1e3:.3f}"
        rows.append([lab(ds, mo), pl, f"{e.mean():.2f} $\\pm$ {e.std():.2f}", f"{g.rounds.mean():.1f}",
                     f"{int((g.status == 'ISSUED').sum())}/{len(g)}", wd])
tab("Cost per setting and policy (20 seeds): client energy per run in J with the Wi-Fi profile, "
    "$e_{\\rm flop}{=}0.6$~nJ and $e_{\\rm bit}{=}30$~nJ, including the canary reveal (mean $\\pm$ s.d.); "
    "client rounds; waves certified; worst single device in J as recorded (1~nJ/FLOP, 100~nJ/bit, "
    "without the reveal; a wave with no recovery round counts as zero). Certified: ISSUED out of the runs of each policy.",
    "tab:s_cost", ["Setting", "Policy", "Energy J (Wi-Fi)", "Rounds", "Certified", "Worst device J"], rows,
    "@{}llcrcr@{}", star=True)

rows = []
for (ds, mo), g0 in d.groupby(["ds", "model"], sort=False):
    for pk, pl in [x for x in POL if x[0] in ("retrain", "retrain_early", "icr_q1.0", "icr_q0.25")]:
        g = g0[g0.policy == pk]
        vals = [(g.flops * E_FLOP + 8 * (g.bytes + g.reveal_bytes) * eb).mean() for _, eb in RADIO]
        rows.append([lab(ds, mo), pl] + [f"{v:,.0f}" if v >= 100 else f"{v:.2f}" for v in vals])
tab("Mean energy per run in J for the four radio profiles of Table~\\ref{tab:s_radio} "
    "($e_{\\rm flop}{=}0.6$~nJ, canary reveal included, 20 seeds). Energy scales with $e_{\\rm bit}$ "
    "and radio traffic dominates every profile.", "tab:s_radio_energy", ["Setting", "Policy", "Wi-Fi", "BLE", "NB-IoT", "LoRa SF7"],
    rows, "@{}llrrrr@{}")

rows = []
for (ds, mo), g0 in d.groupby(["ds", "model"], sort=False):
    vals = {}
    for ef in (1e-10, 1e-9, 1e-8):
        for eb in (1e-8, 1e-7, 1e-6):
            m = {q: (x.flops * ef + 8 * (x.bytes + x.reveal_bytes) * eb).mean() for q, x in g0.groupby("policy")}
            vals.setdefault("rt", []).append(1 - m["icr_q1.0"] / m["retrain"])
            vals.setdefault("ea", []).append(1 - m["icr_q1.0"] / m["retrain_early"])
            vals.setdefault("ea25", []).append(1 - m["icr_q0.25"] / m["retrain_early"])
    rows.append([lab(ds, mo)] + [f"{min(v) * 100:.0f} to {max(v) * 100:.0f}" for v in
                                 (vals["rt"], vals["ea"], vals["ea25"])])
tab("Sensitivity of the energy savings (percent) to $e_{\\rm flop}\\in[0.1,10]$~nJ and $e_{\\rm bit}\\in[10,1000]$~nJ/bit "
    "(all nine combinations on a log grid, reveal included). Negative: the operator costs more than the reference.",
    "tab:s_sens", ["Setting", "ICR vs retrain (60)", "ICR vs early-stopped", "ICR $q{=}0.25$ vs early-stopped"],
    rows, "@{}lrrr@{}")

rows = []
for (ds, mo), g0 in d.groupby(["ds", "model"], sort=False):
    for pk, pl in POL:
        g = g0[g0.policy == pk]
        rows.append([lab(ds, mo), pl, f"{g.bytes.mean() / 1e6:.2f}", f"{g.flops.mean() / 1e9:.2f}",
                     f"{g.reveal_bytes.mean() / 1e6:.2f}", f"{g.stored_updates_mb.mean():.1f}",
                     f"{g.entangle_flops.mean() / 1e9:.3f}"])
tab("Energy accounting (20 seeds): traffic, computation, canary reveal traffic, server storage of stored updates "
    "and entanglement-score computation.", "tab:s_acct",
    ["Setting", "Policy", "MB", "GFLOP", "Reveal MB", "Stored MB", "Entangle GFLOP"], rows,
    "@{}llrrrrr@{}", star=True, wide=True)

# ------------------------------------------------------------ forgetting criterion (rv3)
group("forgetting")
d = R("rv3_forgetting")
FM = [("none", "Un-unlearned"), ("subtract", "Subtract"), ("subtract+5", "Subtract+5"), ("subtract+10", "Subtract+10"),
      ("subtract+20", "Subtract+20"), ("icr_q1.0", "ICR"), ("icr_q0.25", "ICR $q{=}0.25$"),
      ("retrain_early", "Early-stopped retrain"), ("retrain_seed3", "Retrain, other seed")]
rows = []
for (ds, mo), g0 in d.groupby(["ds", "model"], sort=False):
    for mk, ml in FM:
        g = g0[g0.method == mk]
        rows.append([lab(ds, mo), ml, sc(g.status), f"{g.gap.mean():.2f}", f"{g.disagree.mean():.3f}",
                     f"{g.loss_ratio.mean():.2f}", f"{g.acc.mean():.3f}"])
tab("Independent forgetting criteria (20 seeds): parameter distance to a retrained model in retraining-noise floors (gap), "
    "prediction disagreement with it, loss on the revoked clients' real records relative to it (1 is a retrain), "
    "and test accuracy. Status: certificate I/U/R.", "tab:s_forget",
    ["Setting", "Method", "I/U/R", "Gap", "Disagree", "Loss ratio", "Acc."], rows, "@{}llcrrrr@{}", star=True)

# ------------------------------------------------------------ baselines (b1), Athena (b2)
group("baselines")
b = R("b1_compare")
b["j"] = b.energy_mj / 1e3
BM = [("retrain", "Retrain (60)"), ("retrain_early", "Early-stopped retrain"), ("icr", "ICR"),
      ("icr_q0.25", "ICR $q{=}0.25$, entangled"), ("icr_q0.25_random", "ICR $q{=}0.25$, random"),
      ("federaser", "FedEraser-style"), ("fedrecover", "FedRecover-style"), ("fedrecovery", "FedRecovery-style"),
      ("sifu_lite", "SIFU-style"), ("subtract", "Subtract")]
rows = []
for (ds, mo), g0 in b.groupby(["ds", "model"], sort=False):
    base = g0[g0.method == "retrain"].j.mean()
    for mk, ml in BM:
        g = g0[g0.method == mk]
        n = len(g)
        rows.append([lab(ds, mo), ml, f"{g.acc.mean():.3f}", f"{int(truthy(g.gated).sum())}/{n}",
                     f"{int((g.status_single == 'ISSUED').sum())}/{n}", f"{100 * g.j.mean() / base:.1f}",
                     f"{g.gap_ref2.mean():.2f}", f"{g.rounds.mean():.1f}"])
tab("Baselines under the same audit (20 seeds). Gated: a single audit at $\\alpha$ that is also powered and passes the "
    "accuracy guard; single: the audit alone. Energy is the recorded client energy as a percent of full retraining; "
    "gap is the retraining-noise-floor distance; rounds are client rounds.", "tab:s_base",
    ["Setting", "Method", "Acc.", "Gated cert.", "Single cert.", "Energy \\%", "Gap", "Rounds"], rows,
    "@{}llcccrrr@{}", star=True)

a = R("b2_athena")
AM = [("none", "Un-unlearned"), ("retrain", "Retrain (60)"), ("subtract+10", "Subtract+10"),
      ("federaser", "FedEraser-style"), ("fedrecovery", "FedRecovery-style")]
rows = []
for ds, mo in (("har", "mlp"), ("nbaiot", "mlp")):
    for mk, ml in AM:
        g = a[(a.ds == ds) & (a.method == mk)]
        n = len(g)
        rows.append([lab(ds, mo), ml, f"{int(truthy(g.deleted).sum())}/{n}", f"{int(truthy(g.deleted_pooled).sum())}/{n}",
                     f"{g.frac_implanted.mean():.2f}", f"{g.acc.mean():.3f}"])
tab("Athena-style verification (20 seeds). Deleted: every implanted client's trigger passes the paired test "
    "(per client) or the pooled one-sample test (pooled). Implanted: mean share of wave clients whose trigger is implanted "
    "before unlearning.", "tab:s_athena", ["Setting", "Method", "Deleted (per client)", "Deleted (pooled)",
                                          "Implanted share", "Acc."], rows, "@{}llcccr@{}")

# ------------------------------------------------------------ sealed attacks (s1), partial waves (s2), escrow (s3)
group("attacks")
s1 = R("s1_sealed")
ARM = [("a_unsealed_attack", "(a) Scrub, unsealed"), ("b_sealed_attack", "(b) Scrub, sealed"),
       ("c_sealed_icr", "(c) Honest ICR, sealed"), ("d_unsealed_icr", "(d) Honest ICR, unsealed"),
       ("e_sealed_attack_twins", "(e) Scrub on twins, sealed"), ("f_unsealed_attack_twins", "(f) Scrub on twins, unsealed")]
rows = []
for ds, mo in (("synthetic", "linear"), ("har", "mlp"), ("nbaiot", "mlp")):
    for ak, al in ARM:
        g = s1[(s1.ds == ds) & (s1.model == mo) & (s1.arm == ak)]
        bef = g.delta_unrevealed_before.dropna()
        aft = g.delta_unrevealed.dropna()
        dd = "--" if bef.empty else f"{bef.median():.2f} / {aft.median():.2f}"
        rows.append([lab(ds, mo), al, sc(g.status), f"{g.loss_ratio.median():.2f}", f"{g.acc.mean():.3f}", dd,
                     f"{g.rounds.mean():.1f}", f"{int(truthy(g.fallback).sum())}/{len(g)}"])
tab("Sealed audits under attack (20 seeds, 12 pairs per client). Status: final audit I/U/R/O. Loss ratio: loss on the "
    "revoked clients' real records relative to a retrain (median; 1 is a retrain). $\\Delta_{\\rm unrev}$: advantage on pairs "
    "the attacker never saw, before/after the attack (median). Fallback: exact retrain used.", "tab:s_sealed",
    ["Setting", "Arm", "I/U/R/O", "Loss ratio", "Acc.", "$\\Delta_{\\rm unrev}$ before/after", "Rounds", "Fallback"],
    rows, "@{}llcrrcrc@{}", star=True, wide=True)

s2 = R("s2_partial")
rows = []
for ds, mo in (("har", "mlp"), ("synthetic", "linear")):
    for kept in (0, 1, 2, 5):
        cells = []
        for m in (6, 12, 24, 48):
            g = s2[(s2.ds == ds) & (s2.model == mo) & (s2.m == m) & (s2.kept == kept)]
            if g.empty:
                cells.append("--")
                continue
            cells.append(f"{100 * (g.pooled_status == 'ISSUED').mean():.0f} / {100 * truthy(g.alarm_any).mean():.0f}")
        rows.append([lab(ds, mo), f"{kept}"] + cells)
tab("Partial waves (20 seeds, one wave per seed and cell). "
    "The operator honours all but the kept clients of a wave of 10. Cells: \\% of waves whose pooled certificate is issued / "
    "\\% in which the per-client alarm (level $\\alpha/10$) is raised for any client. $m$ is the pairs per client.",
    "tab:s_partial", ["Setting", "Kept", "$m{=}6$", "$m{=}12$", "$m{=}24$", "$m{=}48$"], rows,
    "@{}llcccc@{}", star=False)

s3 = R("s3_escrow")
rows = []
for ds, mo in (("synthetic", "linear"), ("har", "mlp")):
    for frac in (0.0, 0.25, 0.5):
        g = s3[(s3.ds == ds) & (s3.model == mo) & (s3.frac == frac)]
        n = len(g)
        rows.append([lab(ds, mo), f"{int(round(frac * 100))}\\%", f"{int((g.strict_status == 'ISSUED').sum())}/{n}",
                     f"{int((g.escrow_status == 'ISSUED').sum())}/{n}", f"{g.share_bytes.mean() / 1e3:.1f}",
                     f"{g.recon_ms_per_client.mean():.1f}"])
tab("Wave clients that refuse or are offline (20 seeds). Strict rule: a fold with an unopened pair counts as extreme. "
    "Escrow: the pairs are rebuilt from $u$ Shamir shares. Share bytes per wave (kB) and reconstruction time per "
    "client (ms, mean over runs).", "tab:s_escrow",
    ["Setting", "Absent", "Strict I", "Escrow I", "Shares kB", "Recon. ms"], rows, "@{}llccrr@{}")

# ------------------------------------------------------------ attacks on the audit, ledger
group("ledger")
r7 = R("rv7_attacks")
rows = []
for (ds, ck), g in r7.groupby(["ds", "ckind"], sort=False):
    rows.append([NAME[ds], ck, f"{g.detect_auc.mean():.2f}", f"{g.filter_recall.mean():.2f}",
                 f"{(g.none_honest == 'REVOKED').sum()}/{len(g)}", f"{(g.status_after_filter == 'ISSUED').sum()}/{len(g)}",
                 f"{(g.none_cherry_drop == 'ISSUED').sum()}/{len(g)}", f"{(g.none_cherry_worst == 'ISSUED').sum()}/{len(g)}"])
tab("Attacks on the audit (MLP, 20 seeds): detector AUC, share of canaries filtered, un-unlearned model flagged honestly, "
    "certified after filtering, and certified after a sign-balanced selective reveal under the accept-partial rule and "
    "under the strict rule.", "tab:s_att", ["Setting", "Canary", "AUC", "Recall", "Flagged", "Filter cert.",
                                          "Cherry (accept)", "Cherry (strict)"], rows, "@{}llcccccc@{}", star=True, wide=True)

rv4 = R("rv4_anchor")
rows = []
for r_ in rv4[rv4.interval > 0].itertuples():
    rows.append([f"Every {int(r_.interval)}", f"{r_.chain_only_detect:.2f}", f"{r_.witness_detect:.2f}",
                 f"{int(r_.anchors)}", f"{int(r_.receipt_bytes)}"])
sig_v = rv4.sig_valid.dropna().mean()
sig_t = rv4.sig_tamper_detect.dropna().mean()
tab("Rewrite-and-relink attack on the ledger (rates over 300 trials per interval, 3 witnesses). Chain only: the operator's "
    f"own chain. Ed25519 certificates: valid rate {sig_v:.2f}, tampered-status rejection rate {sig_t:.2f}.",
    "tab:s_anchor", ["Anchor every (records)", "Chain only", "With witnesses", "Anchors", "Receipt bytes"], rows,
    "@{}lcccc@{}")

e6 = R("e6_provenance").mean(numeric_only=True)
rows = [["records (60 rounds)", f"{e6.records:.0f}"], ["ledger size (kB)", f"{e6.ledger_kb:.0f}"],
        ["bytes per round", f"{e6.ledger_bytes_per_round:.0f}"],
        ["ledger / update traffic", f"{e6.ledger_over_update_traffic:.3f}"],
        ["chain verification (ms)", f"{e6.chain_verify_ms:.1f}"], ["Merkle proof check ($\\mu$s)", f"{e6.proof_us:.1f}"],
        ["proof length (hashes)", f"{e6.proof_len:.1f}"], ["tampering detected (rate)", f"{e6.tamper_detected:.2f}"],
        ["checkpoints (kB)", f"{e6.checkpoint_kb:.0f}"], ["stored updates (kB)", f"{e6.stored_updates_kb:.0f}"]]
tab("Provenance ledger on the synthetic fleet (3 seeds, 200 tamper trials each).", "tab:s_ledger",
    ["Quantity", "Value"], rows, "@{}lr@{}")

# ------------------------------------------------------------ real twins (n2), canary power (n3)
group("twins and power")
n2 = R("n2_real_twins")
MM = ["none", "retrain", "subtract", "subtract+5", "subtract+20"]
rows = []
for ds, mo in (("synthetic", "linear"), ("synthetic", "mlp"), ("har", "linear"), ("har", "mlp"),
               ("nbaiot", "linear"), ("nbaiot", "mlp")):
    for can, cl in (("noise", "Gaussian canaries"), ("real", "Real-record twins")):
        g0 = n2[(n2.ds == ds) & (n2.model == mo) & (n2.canary == can)]
        if g0.empty:
            continue
        rows.append([lab(ds, mo), cl] + [sc(g0[g0.method == m].status) for m in MM])
tab("Canary audits with Gaussian canaries and with real-record twins (20 seeds). Cells: I/U/R status of one audit "
    "per method (un-unlearned, retrained, subtraction, subtraction with $R{=}5$ and $R{=}20$ fresh rounds).",
    "tab:s_twins", ["Setting", "Canaries", "Un-unlearned", "Retrain", "Subtract", "Subtract+5", "Subtract+20"], rows,
    "@{}llccccc@{}", star=True, wide=True)

n2c = R("n2_real_twins_calibration")
rows = []
for ds in ("har", "nbaiot"):
    g0 = n2c[n2c.ds == ds]
    n = int((g0.method == "retrain").sum())
    kf = int(((g0.method == "retrain") & (g0.status == "REVOKED")).sum())
    kp = int(((g0.method == "none") & (g0.status == "REVOKED")).sum())
    ki = int(((g0.method == "retrain") & (g0.status == "ISSUED")).sum())
    rows.append([lab(ds, "mlp"), f"{n}", pct(kp, int((g0.method == "none").sum())), pct(kf, n), f"{100 * ki / n:.1f}"])
tab("Real-record twins, calibration (50 seeds, $T{=}30$). Flags: \\% of runs REVOKED.",
    "tab:s_twins_cal", ["Setting", "Runs", "Un-unlearned flagged (\\%, 95\\% CI)", "Retrained flagged (\\%, 95\\% CI)",
                       "Retrained certified (\\%)"], rows, "@{}lrccc@{}")

n3 = R("n3_canary_power")
rows = []
for (ds, mo, m, sc_), g in n3.groupby(["ds", "model", "m", "scale"], sort=False):
    k = int((g.status == "REVOKED").sum())
    rows.append([lab(ds, mo), f"{m}", f"{sc_:g}", f"{k}/{len(g)}", pct(k, len(g)), f"{g.delta_upper.mean():.2f}",
                 f"{g.acc.mean():.3f}"])
tab("Canary design grid (20 seeds): share of runs in which the audit flags the un-unlearned model, with 95\\% "
    "Clopper--Pearson intervals; $m$ pairs per client; scale multiplies the canary magnitude.", "tab:s_power",
    ["Setting", "$m$", "Scale", "Flagged", "Flagged \\% [CI]", "$\\Delta_{\\rm up}$", "Acc."], rows,
    "@{}llrrrrr@{}", star=True)

# ------------------------------------------------------------ dynamics, sharding, granularity, scheduler
group("dynamics")
d = R("rv5_dynamics")
rows = []
for (ds, mo, v), g0 in d.groupby(["ds", "model", "variant"], sort=False):
    rt = g0[g0.policy == "retrain"].energy_mj.mean()
    ic = g0[g0.policy == "icr"]
    rb = g0[g0.policy == "rollback"]
    rows.append([lab(ds, mo), v.replace("_", "\\_"), sc(g0[g0.policy == "retrain"].status), sc(ic.status),
                 f"{ic.rounds.mean():.0f}", f"{100 * ic.energy_mj.mean() / rt:.0f}",
                 f"{rb.ckpt.mean():.0f}", f"{rb.rounds.mean():.0f}"])
tab("Dropout, asynchrony and staggered enrolment (20 seeds): certificate outcomes, ICR rounds, ICR energy as a percent of "
    "retraining, rollback checkpoint and rollback rounds.", "tab:s_dyn",
    ["Setting", "Variant", "Retrain I/U/R", "ICR I/U/R", "ICR rounds", "ICR \\%", "Ckpt", "Rollback rounds"], rows,
    "@{}llccccrr@{}", star=True, wide=True)

d = R("rv6_sharded")
rows = []
for (ds, mo, w), g in d.groupby(["ds", "model", "wave"], sort=False):
    rows.append([lab(ds, mo), w.replace("_", "\\_"), f"{g.n_wave.mean():.0f}", f"{g.shards_touched.mean():.0f}",
                 f"{g.energy_sharded_mj.mean() / 1e3:.2f}", f"{g.energy_mono_retrain_mj.mean() / 1e3:.2f}",
                 f"{g.acc_sharded.mean():.3f}", f"{g.acc_mono_retrain.mean():.3f}",
                 sc(g.status_sharded)])
tab("Cohort-sharded training (4 cohorts, 20 seeds): wave inside one cohort or spread over all. Energy in J. "
    "Note: the synthetic test labels are clean, so the sharded and monolithic models both reach 1.0 there.",
    "tab:s_shard", ["Setting", "Wave", "Clients", "Cohorts", "Sharded J", "Mono J", "Acc. sharded", "Acc. mono", "I/U/R"],
    rows, "@{}llrrrrrrc@{}", star=True, wide=True)

d = R("rv6b_granular")
rows = []
for (ds, mo, k, m), g in d.groupby(["ds", "model", "kind", "method"], sort=False):
    if k == "class":
        res = f"forget acc {g.forget_acc.mean():.3f}, retain acc {g.retain_acc.mean():.3f}"
    else:
        res = f"gap {g.gap.mean():.2f}, acc {g.acc.mean():.3f}"
    rows.append([lab(ds, mo), k, m, res, f"{g.rounds.mean():.0f}", f"{g.ckpt.mean():.0f}"])
tab("Class-level (mirai\\_udp on N-BaIoT) and sample-level (25\\% of the largest client) requests (20 seeds).",
    "tab:s_gran", ["Setting", "Kind", "Method", "Result", "Rounds", "Ckpt"], rows, "@{}llllrr@{}", star=True, wide=True)

d = R("n4_scheduler")
rows = []
for (r, p), g in d.groupby(["rate_per_day", "policy"], sort=False):
    rows.append([f"{r:g}", p, f"{g.requests.mean():.0f}", f"{g.waves.mean():.1f}", f"{g.mean_latency.mean():.1f}",
                 f"{g.max_latency.mean():.1f}", f"{g.energy_per_request_j.mean():.2f}",
                 f"{g.underpowered_waves.sum() / g.waves.sum():.2f}"])
tab("Wave scheduler simulation, one year, 20 runs, deadline 30 days, power target 120 pairs. Latency in days.",
    "tab:s_sched", ["Req./day", "Policy", "Requests", "Waves", "Mean lat.", "Max lat.", "J/request", "Underpowered"],
    rows, "@{}llccccrc@{}", star=True)

# ------------------------------------------------------------ per-client (r5), poison (r4)
group("per client and poison")
rows = []
for ds in ("har", "nbaiot"):
    r = R(f"r5_{ds}_per_client")
    for mo in ("linear", "mlp"):
        for share in sorted(r.canary_share.unique()):
            g0 = r[(r.model == mo) & (r.canary_share == share)]
            rows.append([lab(ds, mo), f"{share:.2f}"] + [sc(g0[g0.method == m].status) for m in ("none", "retrain", "subtract+20")])
tab("One revoked client (20 seeds): I/U/R status per method. Canary share: $m/(m+n_{\\rm real})$, the fraction of the "
    "client's training pairs that are canaries.", "tab:s_perclient",
    ["Setting", "Canary share", "Un-unlearned", "Retrain", "Subtract+20"], rows, "@{}llccc@{}", star=True)

rows = []
for ds in ("har", "nbaiot"):
    r = R(f"r4_{ds}_poison")
    for mo in ("linear", "mlp"):
        for npz in (2, 5):
            cells = []
            for mk in ("never_poisoned", "none", "retrain", "subtract+10", "subtract+20"):
                g = r[(r.model == mo) & (r.n_poison == npz) & (r.method == mk)]
                cells.append(f"{g.asr.mean():.2f} / {g.acc.mean():.3f}" if len(g) else "--")
            rows.append([lab(ds, mo), f"{npz}"] + cells)
tab("Poisoned clients (20 seeds): backdoor success rate / test accuracy at four stages. Never poisoned: control; "
    "un-unlearned: after training with the poisoned clients; then four unlearning operators on the same wave.",
    "tab:s_poison", ["Setting", "Poisoned", "Never poisoned", "Un-unlearned", "Retrain", "Subtract+10", "Subtract+20"],
    rows, "@{}llccccc@{}", star=True, wide=True)

# ------------------------------------------------------------ operators on the synthetic fleet (e1..e7)
group("synthetic operators")
e1 = R("e1_methods")
order = ["none", "subtract", "replay", "subtract+5", "subtract+10", "subtract+20", "rollback", "retrain"]
names1 = {"none": "Un-unlearned", "subtract": "Subtract", "replay": "Replay", "subtract+5": "Subtract+5",
          "subtract+10": "Subtract+10", "subtract+20": "Subtract+20", "rollback": "Rollback", "retrain": "Retrain (60)"}
rows = []
for m in order:
    g = e1[e1.method == m]
    rows.append([names1[m], sc(g.status), f"{g.acc.mean():.3f}", f"{g.delta_upper.mean():.3f}",
                 f"{g.rounds.mean():.0f}", f"{g.comm_mb.mean():.2f}", f"{g.energy_mj.mean() / 1e3:.2f}"])
n1 = int(e1.groupby("method").seed.count().min())
tab(f"Synthetic fleet, one wave of 20 of 60 clients ({n1} seeds). I/U/R: certificate outcome. "
    "$\\Delta_{\\rm up}$: mean upper bound on the residual advantage.", "tab:s_methods",
    ["Operator", "I/U/R", "Acc.", "$\\Delta_{\\rm up}$", "Rounds", "MB", "Energy (J)"], rows, "@{}lcccccc@{}")

e2 = R("e2_wave_size")
rows = []
for (W, m), g in e2.groupby(["W", "method"], sort=False):
    rows.append([f"{W}", m.replace("_", "\\_"), sc(g.status), f"{g.energy_per_client_mj.mean():.2f}",
                 f"{g.audit_mb.mean():.2f}"])
tab("Wave size (synthetic fleet, 20 seeds): certificate outcome, client energy per revoked client in mJ, and audit "
    "traffic in MB. Retrain one by one: each request retrained separately.", "tab:s_wave",
    ["Wave $W$", "Operator", "I/U/R", "mJ/client", "Audit MB"], rows, "@{}rlcrr@{}")

e3 = R("e3_sweeps")
VAL = {"alpha": "alpha", "p": "p", "sigma": "sigma", "dim": "d"}
LAB = {"alpha": "Dirichlet $\\beta$", "p": "Participation $p$", "sigma": "DP noise $\\sigma$", "dim": "Dimension $d$"}
rows = []
for sw in ("alpha", "p", "sigma", "dim"):
    g0 = e3[e3.sweep == sw]
    for v in sorted(g0[VAL[sw]].unique()):
        cells = []
        for m in ("none", "rollback", "subtract+10", "subtract+20"):
            g = g0[(g0[VAL[sw]] == v) & (g0.method == m)]
            cells.append(f"{g.delta_upper.mean():.3f}; {sc(g.status)}" if len(g) else "--")
        rows.append([LAB[sw], f"{v:g}"] + cells)
tab("Synthetic fleet sweeps (20 seeds): upper bound on the residual advantage and certificate I/U/R for four operators. "
    "", "tab:s_sweeps",
    ["Swept", "Value", "Un-unlearned", "Rollback", "Subtract+10", "Subtract+20"], rows, "@{}llcccc@{}", star=True, wide=True)

e4 = R("e4_escalation")
rows = []
for pk, g in e4.groupby("policy", sort=False):
    rows.append(["Synthetic linear", pk.replace("_", "\\_"), sc(g.status), f"{g.acc.mean():.3f}",
                 f"{g.energy_mj.mean() / 1e3:.2f}", f"{g.rounds.mean():.1f}", f"{g.n_attempts.mean():.2f}"])
for ds in ("har", "nbaiot"):
    r2 = R(f"r2_{ds}_escalation")
    for mo in ("linear", "mlp"):
        for pk, g in r2[r2.model == mo].groupby("policy", sort=False):
            rows.append([lab(ds, mo), pk.replace("_", "\\_"), sc(g.status), f"{g.acc.mean():.3f}",
                         f"{g.energy_mj.mean() / 1e3:.2f}", f"{g.rounds.mean():.1f}", f"{g.n_attempts.mean():.2f}"])
tab("Verify-then-escalate ladder against fixed policies (20 seeds). Attempts: audits run before release. "
    "Energy in J (recorded constants, reveal excluded).", "tab:s_ladder",
    ["Setting", "Policy", "I/U/R/O", "Acc.", "Energy J", "Rounds", "Attempts"], rows, "@{}llcrrrr@{}", star=True)

e5 = R("e5_poison")
rows = []
for npz in (3, 8):
    for byz in (0, 12):
        cells = []
        for m in ("never_poisoned", "none", "retrain", "subtract+10", "subtract+20"):
            g = e5[(e5.n_poison == npz) & (e5.byz == byz) & (e5.method == m)]
            cells.append(f"{g.asr.mean():.2f} / {g.acc.mean():.3f}" if len(g) else "--")
        rows.append([f"{npz}", f"{byz}"] + cells)
tab("Synthetic fleet, poisoned clients and Byzantine sign-flipping clients (20 seeds): backdoor success rate / test accuracy.",
    "tab:s_poison_syn", ["Poisoned", "Byzantine", "Never poisoned", "Un-unlearned", "Retrain", "Subtract+10", "Subtract+20"],
    rows, "@{}llccccc@{}", star=True, wide=True)

# ------------------------------------------------------------ real-data operators (r1), confidence intervals
group("real data and intervals")
d = R("r1_har_methods")
d2 = R("r1_nbaiot_methods")
rows = []
for name, dd in (("HAR", d), ("N-BaIoT", d2)):
    for mo in ("linear", "mlp"):
        for mk in ["none", "subtract", "replay", "subtract+5", "subtract+10", "subtract+20", "retrain"]:
            g = dd[(dd.model == mo) & (dd.method == mk)]
            if g.empty:
                continue
            rows.append([f"{name} {mo}", mk.replace("+", "{+}").replace("_", "\\_"), sc(g.status), f"{g.acc.mean():.3f}",
                         f"{g.rounds.mean():.0f}", f"{g.energy_mj.mean() / 1e3:.2f}"])
tab("Real data, a wave of one third of the clients (\\texttt{r1}, 20 seeds). Energy in J, recorded constants.",
    "tab:s_real", ["Setting", "Operator", "I/U/R", "Acc.", "Rounds", "Energy J"], rows, "@{}llcccc@{}", star=True)

items = []
rv2 = R("rv2_beacon")
seeded_none = pd.concat([e7[e7.method == "none"], r3[r3.method == "none"]])
seeded_retr = pd.concat([e7[e7.method == "retrain"], r3[r3.method == "retrain"]])
items.append(("Exact retrains flagged, seeded order", int((seeded_retr.status == "REVOKED").sum()), len(seeded_retr)))
items.append(("Exact retrains flagged, random order", int(((rv2.method == "retrain") & (rv2.status == "REVOKED")).sum()),
              int((rv2.method == "retrain").sum())))
d_ = R("rv1_energy")
items.append(("Early-stopped retrains flagged", int(((d_.policy == "retrain_early") & (d_.status == "REVOKED")).sum()),
              int((d_.policy == "retrain_early").sum())))
items.append(("Un-unlearned flagged, seeded", int((seeded_none.status == "REVOKED").sum()), len(seeded_none)))
items.append(("Un-unlearned flagged, random", int(((rv2.method == "none") & (rv2.status == "REVOKED")).sum()),
              int((rv2.method == "none").sum())))
items.append(("Selective reveal certified, accept-partial", int((r7.none_cherry_drop == "ISSUED").sum()), len(r7)))
items.append(("Selective reveal certified, strict", int((r7.none_cherry_worst == "ISSUED").sum()), len(r7)))
for pol in ("retrain", "retrain_early", "icr_q1.0", "icr_q0.25"):
    for (ds, mo), g in d_.groupby(["ds", "model"], sort=False):
        x = g[g.policy == pol]
        items.append((f"{pol} certified, {lab(ds, mo)}", int((x.status == "ISSUED").sum()), len(x)))
rows = []
for a_, k, n in items:
    rows.append([a_.replace("_", "\\_"), f"{k}/{n}", f"{100 * k / n:.1f}", f"{cp(k, n)[0]:.1f}--{cp(k, n)[1]:.1f}"])
tab("Clopper--Pearson 95\\% intervals for headline rates.", "tab:s_ci", ["Quantity", "k/n", "\\%", "95\\% CI"], rows,
    "@{}lrrr@{}", star=True)

with open(OUT, "w") as f:
    f.write("\n".join(out))
print("ok", sum(1 for x in out if x.startswith("\\begin{table")), "tables")
