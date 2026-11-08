"""Aggregate results6/*.json (unified pipeline) -> summaries/summary6.md and figures/<ds>_fig*.png.
Main grid: n=2000, 15k steps, mode full. Robustness: the other (n, steps) settings, mode robust."""
import json, glob, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
os.makedirs("figures", exist_ok=True); os.makedirs("summaries", exist_ok=True)
G = {}
for f in sorted(glob.glob("results6/*_s*.json")):
    r = json.load(open(f))
    if not r.get("complete"): print("skip incomplete", f); continue
    G.setdefault((r["dataset"], r["n_mem"], r["steps"]), []).append(r)
def ck(r, name, s=None): c = r["runs"][name]["ckpt"]; return c[str(s if s is not None else r["steps"])]
def ms(v, d=3): return f"{np.mean(v):.{d}f} ± {np.std(v):.{d}f}"
def m(v, d=3): return f"{np.mean(v):.{d}f}"
def row(label, qs, dcr=True):
    s = (f"| {label} | {ms([q['joint_attack']['auc'] for q in qs])} | {m([q['joint_attack']['tpr1'] for q in qs])} | "
         f"{ms([q['quality']['tstr'] for q in qs])} | {m([q['quality']['wd_num'] for q in qs])} | {m([q['quality']['tv_cat'] for q in qs])} | "
         f"{m([q['quality']['wd_test'] for q in qs])} | {m([q['quality']['tv_test'] for q in qs])} |")
    return s + (f" {ms([q['dcr']['attack_auc'] for q in qs])} |" if dcr else "")
HDR = "| config | joint AUC | TPR@1% | TSTR | WD | TV | WD test | TV test | DCR AUC |\n|---|---|---|---|---|---|---|---|---|"
md = ["# Unified pipeline results (g from separate dev rows, exact categorical posterior, audit members excluded from attack test)\n"]
LAB = {"uniform": "Uniform", "down_high": "High-leak x0.1", "down_low": "Low-leak x0.1", "down_rand": "Random x0.1", "ushape": "U-shaped",
       "down_numpeak": "Num-peak x0.1", "down_catpeak": "Cat-peak x0.1", "tilt_l1": "tilt l=1", "tilt_l2": "tilt l=2", "tilt_l4": "tilt l=4", "tilt_l8": "tilt l=8",
       "online_l4": "online l=4", "online_l8": "online l=8", "comp_l4": "per-comp l=4", "comp_l8": "per-comp l=8", "hard_high": "High-leak x0.1"}

for (ds, n, k), rs in sorted(G.items()):
    S = k; CK = sorted({int(x) for r in rs for x in r["runs"]["uniform"]["ckpt"]})
    md.append(f"\n## {ds} n={n} steps={k} ({len(rs)} seeds, mode {rs[0]['mode']})\n")
    # curve statistics
    T = np.array(rs[0]["runs"]["uniform"]["ckpt"][str(S)]["curve"]["t"])
    cur = [r["runs"]["uniform"]["ckpt"][str(S)]["curve"] for r in rs]
    md.append("Uniform model single-step curve (evaluation rows): " + "; ".join(
        f"{key} peak t={[int(T[np.argmax(c[key])]) for c in cur]} max AUC {ms([max(c[key]) for c in cur])}" for key in ("joint", "num", "cat")))
    md.append("Dev model (g source) joint peak t: " + str([int(T[np.argmax(r['dev_curve']['joint'])]) for r in rs]) + "; high interval " + str([r["intervals"]["high"] for r in rs]))
    i400 = int(np.where(T == 400)[0][0]); md.append(f"Mean joint AUC at t>=400: {m([np.mean(c['joint'][i400:]) for c in cur])}; max single-step TPR@1% over t: {m([max(c['tpr1_joint']) for c in cur])}")
    md.append("Correlation of dev g and evaluation-row g (joint): " + str([round(float(np.corrcoef(np.interp(np.arange(1000), T, np.clip(np.array(c['joint']) - .5, 0, None)), r['g']['joint'])[0, 1]), 3) for c, r in zip(cur, rs)]))
    md.append("\n" + HDR)
    for s in CK: md.append(row(f"uniform@{s}", [ck(r, "uniform", s) for r in rs]))
    for name in [x for x in LAB if x != "uniform" and x in rs[0]["runs"]]:
        for s in sorted({int(x) for r in rs for x in r["runs"][name]["ckpt"]}):
            md.append(row(f"{LAB[name]}@{s}" if s != S else LAB[name], [ck(r, name, s) for r in rs]))
    if "online_l4" in rs[0]["runs"]:
        md.append("\nBest single-step categorical AUC at final step: " + ", ".join(
            f"{LAB[nm]} {m([max(ck(r, nm)['curve']['cat']) for r in rs])}" for nm in ("tilt_l4", "online_l4", "comp_l4", "tilt_l8", "online_l8", "comp_l8")))
    # early stop matched to tilt_l8 TSTR
    t8 = np.mean([ck(r, "tilt_l8")["quality"]["tstr"] for r in rs])
    cand = [(np.mean([ck(r, "uniform", s)["joint_attack"]["auc"] for r in rs]), s) for s in CK if np.mean([ck(r, "uniform", s)["quality"]["tstr"] for r in rs]) >= t8 - 0.005]
    md.append(f"\nEarly stop matched to tilt l=8 TSTR ({t8:.3f}): " + (f"step {min(cand)[1]} AUC {min(cand)[0]:.3f}" if cand else "none"))

    # ---- figures for the main grid ----
    if rs[0]["mode"] == "full":
        snr = np.array(json.load(open(glob.glob("results/*_s0.json")[0]))["log_snr"])[T] if glob.glob("results/*_s0.json") else None
        fig, ax = plt.subplots(1, 2 if snr is not None else 1, figsize=(8, 3), squeeze=False); ax = ax[0]
        for key, c in (("num", "C0"), ("cat", "C1"), ("joint", "k")):
            y = np.mean([cc[key] for cc in cur], 0); ax[0].plot(T, y, "-o", ms=3, color=c, label=key)
            if snr is not None: ax[1].plot(snr, y, "-o", ms=3, color=c, label=key)
        ax[0].set_xscale("log"); ax[0].set_xlabel("t"); ax[0].set_ylabel("single-step attack AUC"); ax[0].axhline(.5, color="gray", ls=":"); ax[0].legend()
        if snr is not None: ax[1].set_xlabel("log-SNR"); ax[1].axhline(.5, color="gray", ls=":"); ax[1].invert_xaxis()
        fig.suptitle(f"{ds}: uniform model, mean of {len(rs)} seeds"); fig.tight_layout(); fig.savefig(f"figures/{ds}_fig1_leakage_curves.png", dpi=150); plt.close(fig)
        r0 = rs[0]; fig, ax = plt.subplots(figsize=(6, 3.5)); hi = r0["intervals"]["high"]; ax.axvspan(hi[0], hi[1], color="C3", alpha=.12)
        for name in ("uniform", "down_high", "down_low", "down_rand", "ushape"): ax.plot(T, ck(r0, name)["curve"]["joint"], "-o", ms=3, label=LAB[name])
        ax.set_xscale("log"); ax.set_xlabel("t"); ax.set_ylabel("single-step joint AUC"); ax.axhline(.5, color="gray", ls=":"); ax.legend(fontsize=8); ax.set_title(f"{ds}: re-audit after each intervention (seed {r0['seed']})")
        fig.tight_layout(); fig.savefig(f"figures/{ds}_fig3_reaudit.png", dpi=150); plt.close(fig)
        fig, ax = plt.subplots(figsize=(7, 5))
        ux = [np.mean([ck(r, "uniform", s)["quality"]["tstr"] for r in rs]) for s in CK]; uy = [np.mean([ck(r, "uniform", s)["joint_attack"]["auc"] for r in rs]) for s in CK]
        ax.plot(ux, uy, "k--o", ms=4, label="uniform, early-stop path")
        for l in (1, 2, 4, 8):
            cks = sorted({int(x) for x in rs[0]["runs"][f"tilt_l{l}"]["ckpt"]})
            ax.plot([np.mean([ck(r, f"tilt_l{l}", s)["quality"]["tstr"] for r in rs]) for s in cks], [np.mean([ck(r, f"tilt_l{l}", s)["joint_attack"]["auc"] for r in rs]) for s in cks], "-o", ms=4, label=f"tilt λ={l}")
        ax.set_xlabel("utility: TSTR AUC (higher better)"); ax.set_ylabel("privacy leak: joint-attack AUC (lower better)"); ax.legend(fontsize=8); ax.set_title(f"{ds}: exponential tilt × early stopping")
        fig.tight_layout(); fig.savefig(f"figures/{ds}_fig5_tilt.png", dpi=150); plt.close(fig)
        fig, ax = plt.subplots(figsize=(6, 3.5)); tt = np.arange(1000)
        ax.plot(tt, r0["g"]["joint"], "k-", label="offline g (dev model)")
        for l in (4, 8): ax.plot(tt, r0["g_online"][f"online_l{l}"], "--", label=f"online g, λ={l}")
        ax.set_xscale("log"); ax.set_xlabel("t"); ax.set_ylabel("g(t)"); ax.legend(fontsize=8); ax.set_title(f"{ds}: offline vs final online estimate (seed {r0['seed']})")
        fig.tight_layout(); fig.savefig(f"figures/{ds}_fig8_online_g.png", dpi=150); plt.close(fig)

# ---- robustness figure and table ----
for ds in sorted({d for d, _, _ in G}):
    sets = [(n, k) for (d, n, k) in sorted(G) if d == ds and G[(d, n, k)][0]["mode"] == "robust"]
    if not sets: continue
    md.append(f"\n## {ds} robustness summary (joint AUC / TSTR, mean over seeds)\n\n| setting | uniform | early stop (matched) | hard | tilt l=4 | tilt l=8 |\n|---|---|---|---|---|---|")
    fig, axes = plt.subplots(1, len(sets), figsize=(4 * len(sets), 3.4), squeeze=False)
    for ax, (n, k) in zip(axes[0], sets):
        rs = G[(ds, n, k)]; CK = sorted({int(x) for r in rs for x in r["runs"]["uniform"]["ckpt"]})
        f = lambda nm, s=None: (np.mean([ck(r, nm, s)["joint_attack"]["auc"] for r in rs]), np.mean([ck(r, nm, s)["quality"]["tstr"] for r in rs]))
        t8 = f("tilt_l8")[1]; cand = [(f("uniform", s)[0], s) for s in CK if f("uniform", s)[1] >= t8 - 0.005]
        es = f"{min(cand)[0]:.3f} / {f('uniform', min(cand)[1])[1]:.3f} ({min(cand)[1]})" if cand else "none"
        md.append(f"| n={n} steps={k} | {f('uniform')[0]:.3f} / {f('uniform')[1]:.3f} | {es} | {f('hard_high')[0]:.3f} / {f('hard_high')[1]:.3f} | {f('tilt_l4')[0]:.3f} / {f('tilt_l4')[1]:.3f} | {f('tilt_l8')[0]:.3f} / {f('tilt_l8')[1]:.3f} |")
        ax.plot([f("uniform", s)[1] for s in CK], [f("uniform", s)[0] for s in CK], "k--o", ms=4, label="uniform early-stop path")
        for nm, mk in (("hard_high", "s"), ("tilt_l4", "^"), ("tilt_l8", "D")): a, t = f(nm); ax.plot(t, a, mk, ms=7, label=LAB[nm] if nm != "hard_high" else "hard interval x0.1")
        ax.set_title(f"{ds}: n={n}, {k // 1000}k steps"); ax.set_xlabel("TSTR"); ax.set_ylabel("joint AUC"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"figures/{ds}_fig10_robustness.png", dpi=150); plt.close(fig)
open("summaries/summary6.md", "w", encoding="utf-8").write("\n".join(md)); print("\n".join(md).encode("ascii", "replace").decode())
