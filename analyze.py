"""Aggregate results/*.json across seeds -> figures/ and summary.md"""
import json, glob, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
os.makedirs("figures", exist_ok=True)
runs = {}
for f in sorted(glob.glob("results/*_s*.json")):
    r = json.load(open(f))
    if len(r.get("methods", {})) < 6: print("skip incomplete", f); continue
    runs.setdefault(r["dataset"], []).append(r)
METHODS = ["uniform", "down_high", "down_low", "down_rand", "ushape", "down_numpeak", "down_catpeak"]
LABEL = {"uniform": "Uniform (baseline)", "down_high": "Down-weight high-leak (ours)", "down_low": "Down-weight low-leak",
         "down_rand": "Down-weight random", "ushape": "U-shaped sampling", "down_numpeak": "Down-weight num-peak", "down_catpeak": "Down-weight cat-peak"}
def get(r, m): return r["uniform"] if m == "uniform" else r["methods"][m]
def ms(v): v = np.array(v); return f"{v.mean():.3f} ± {v.std():.3f}"
md = ["# Results summary\n"]
for ds, rs in runs.items():
    TS = rs[0]["uniform"]["curve"]["t"]; snr = np.array(rs[0]["log_snr"])[np.array(TS) - 1]
    n = len(rs); md.append(f"\n## {ds} ({n} seeds, {rs[0]['n_mem']} members, {rs[0]['steps']} steps)\n")
    # Fig 1: decomposed leakage curves (uniform)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for key, lab in [("num", "numerical"), ("cat", "categorical"), ("joint", "joint")]:
        A = np.array([r["uniform"]["curve"][key] for r in rs]); ax[0].errorbar(TS, A.mean(0), A.std(0), label=lab, marker="o", ms=3, capsize=2)
    ax[0].axhline(0.5, c="gray", ls="--"); ax[0].set_xscale("log"); ax[0].set_xlabel("timestep t"); ax[0].set_ylabel("single-step attack AUC"); ax[0].legend(); ax[0].set_title(f"{ds}: leakage by column type")
    A = np.array([r["uniform"]["curve"]["num"] for r in rs]); ax[1].errorbar(snr, A.mean(0), A.std(0), marker="o", ms=3, capsize=2, label="numerical")
    A = np.array([r["uniform"]["curve"]["cat"] for r in rs]); ax[1].errorbar(snr, A.mean(0), A.std(0), marker="s", ms=3, capsize=2, label="categorical")
    ax[1].axhline(0.5, c="gray", ls="--"); ax[1].set_xlabel("log-SNR (numerical axis)"); ax[1].invert_xaxis(); ax[1].legend(); ax[1].set_title("same curves on log-SNR axis")
    fig.tight_layout(); fig.savefig(f"figures/{ds}_fig1_leakage_curves.png", dpi=150); plt.close(fig)
    # Fig 2: mean loss gap member vs non-member per t
    fig, ax = plt.subplots(figsize=(6, 4))
    for j, lab in enumerate(["numerical", "categorical"]):
        gm = np.array([[x[j] for x in r["uniform"]["curve"]["mean_loss_mem"]] for r in rs]).mean(0)
        gn = np.array([[x[j] for x in r["uniform"]["curve"]["mean_loss_non"]] for r in rs]).mean(0)
        ax.plot(TS, (gn - gm) / (gn + 1e-8), marker="o", ms=3, label=f"{lab}: relative loss gap")
    ax.set_xscale("log"); ax.axhline(0, c="gray", ls="--"); ax.set_xlabel("timestep t"); ax.set_ylabel("(non-member − member) / non-member loss"); ax.legend(); ax.set_title(f"{ds}: where members are fit better")
    fig.tight_layout(); fig.savefig(f"figures/{ds}_fig2_loss_gap.png", dpi=150); plt.close(fig)
    # Fig 3: curves before/after interventions
    fig, ax = plt.subplots(figsize=(7, 4))
    for m in ["uniform", "down_high", "down_low", "down_rand", "ushape"]:
        A = np.array([get(r, m)["curve"]["joint"] for r in rs]); ax.plot(TS, A.mean(0), marker="o", ms=3, label=LABEL[m])
    hi = rs[0]["intervals"]["high"]; ax.axvspan(hi[0], hi[1], alpha=0.12, color="red", label="high-leak interval (seed 0)")
    ax.axhline(0.5, c="gray", ls="--"); ax.set_xscale("log"); ax.set_xlabel("timestep t"); ax.set_ylabel("single-step joint AUC"); ax.legend(fontsize=8); ax.set_title(f"{ds}: full-range re-audit after intervention")
    fig.tight_layout(); fig.savefig(f"figures/{ds}_fig3_reaudit.png", dpi=150); plt.close(fig)
    # Fig 4: privacy-utility trade-off
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for m in METHODS:
        x = [get(r, m)["quality"]["tstr"] for r in rs]; y = [get(r, m)["joint_attack"]["auc"] for r in rs]
        ax.errorbar(np.mean(x), np.mean(y), xerr=np.std(x), yerr=np.std(y), fmt="o", capsize=3, label=LABEL[m])
    es = sorted(rs[0]["early_stop"].keys(), key=int)
    ex = [np.mean([r["early_stop"][s]["quality"]["tstr"] for r in rs]) for s in es] + [np.mean([r["uniform"]["quality"]["tstr"] for r in rs])]
    ey = [np.mean([r["early_stop"][s]["joint_attack"]["auc"] for r in rs]) for s in es] + [np.mean([r["uniform"]["joint_attack"]["auc"] for r in rs])]
    ax.plot(ex, ey, "k--", alpha=0.6, label="early stopping (checkpoints)")
    for s, x, y in zip(es + ["full"], ex, ey): ax.annotate(s, (x, y), fontsize=7, alpha=0.7)
    ax.set_xlabel("utility: TSTR AUC (higher better)"); ax.set_ylabel("privacy leak: joint-attack AUC (lower better)"); ax.legend(fontsize=7); ax.set_title(f"{ds}: privacy–utility trade-off")
    fig.tight_layout(); fig.savefig(f"figures/{ds}_fig4_tradeoff.png", dpi=150); plt.close(fig)
    # tables
    md.append("Peaks (per seed): " + "; ".join(f"joint t={r['intervals']['peak_joint']}, num t={r['intervals']['peak_num']}, cat t={r['intervals']['peak_cat']}" for r in rs) + "\n")
    md.append("\n| method | joint-attack AUC | TPR@1%FPR | best single-step AUC | TSTR | WD(num) | TV(cat) |\n|---|---|---|---|---|---|---|")
    for m in METHODS:
        g = [get(r, m) for r in rs]
        md.append(f"| {LABEL[m]} | {ms([x['joint_attack']['auc'] for x in g])} | {ms([x['joint_attack']['tpr1'] for x in g])} | {ms([max(x['curve']['joint']) for x in g])} | "
                  f"{ms([x['quality']['tstr'] for x in g])} | {ms([x['quality']['wd_num'] for x in g])} | {ms([x['quality']['tv_cat'] for x in g])} |")
    for s in es:
        g = [r["early_stop"][s] for r in rs]
        md.append(f"| early stop @{s} | {ms([x['joint_attack']['auc'] for x in g])} | {ms([x['joint_attack']['tpr1'] for x in g])} | {ms([max(x['curve']['joint']) for x in g])} | "
                  f"{ms([x['quality']['tstr'] for x in g])} | {ms([x['quality']['wd_num'] for x in g])} | {ms([x['quality']['tv_cat'] for x in g])} |")
    md.append("\nUniform single-step AUC by t (mean over seeds):\n\n| t | log-SNR | num | cat | joint | TPR@1% |\n|---|---|---|---|---|---|")
    for i, t in enumerate(TS):
        md.append(f"| {t} | {snr[i]:.2f} | {np.mean([r['uniform']['curve']['num'][i] for r in rs]):.3f} | {np.mean([r['uniform']['curve']['cat'][i] for r in rs]):.3f} | "
                  f"{np.mean([r['uniform']['curve']['joint'][i] for r in rs]):.3f} | {np.mean([r['uniform']['curve']['tpr1_joint'][i] for r in rs]):.3f} |")
open("summary.md", "w", encoding="utf-8").write("\n".join(md)); print("\n".join(md))
