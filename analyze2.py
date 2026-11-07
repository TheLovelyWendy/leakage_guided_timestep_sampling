"""Aggregate results2/*.json -> figures/<ds>_fig5_tilt.png and summary2.md"""
import json, glob, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
runs, base = {}, {}
for f in sorted(glob.glob("results2/*_s*.json")):
    r = json.load(open(f))
    if len(r["runs"]) < 5: print("skip incomplete", f); continue
    runs.setdefault(r["dataset"], []).append(r)
    base.setdefault(r["dataset"], []).append(json.load(open(f"results/{r['dataset']}_s{r['seed']}.json")))
NAMES = ["tilt_l1", "tilt_l2", "tilt_l4", "tilt_l8", "hard_high"]
LAB = {"tilt_l1": "tilt λ=1", "tilt_l2": "tilt λ=2", "tilt_l4": "tilt λ=4", "tilt_l8": "tilt λ=8", "hard_high": "hard interval ×0.1"}
md = ["# Tilt sweep + early stopping\n"]
for ds, rs in runs.items():
    bs = base[ds]; CK = sorted(rs[0]["runs"]["tilt_l1"]["ckpt"].keys(), key=int)
    md.append(f"\n## {ds} ({len(rs)} seeds)\n\n| config | ckpt | joint-attack AUC | TPR@1% | TSTR | WD | TV |\n|---|---|---|---|---|---|---|")
    fig, ax = plt.subplots(figsize=(7, 5))
    # uniform early-stop path from base results
    es = sorted(bs[0]["early_stop"].keys(), key=int)
    ux = [np.mean([b["early_stop"][s]["quality"]["tstr"] for b in bs]) for s in es] + [np.mean([b["uniform"]["quality"]["tstr"] for b in bs])]
    uy = [np.mean([b["early_stop"][s]["joint_attack"]["auc"] for b in bs]) for s in es] + [np.mean([b["uniform"]["joint_attack"]["auc"] for b in bs])]
    ax.plot(ux, uy, "k--o", ms=4, label="uniform (λ=0), early-stop path")
    for s, x, y in zip(es + ["15000"], ux, uy):
        md.append(f"| uniform | {s} | {y:.3f} | - | {x:.3f} | - | - |")
    for n in NAMES:
        xs = [np.mean([r["runs"][n]["ckpt"][s]["quality"]["tstr"] for r in rs]) for s in CK]
        ys = [np.mean([r["runs"][n]["ckpt"][s]["joint_attack"]["auc"] for r in rs]) for s in CK]
        ax.plot(xs, ys, "-o", ms=4, label=LAB[n])
        for s, x, y in zip(CK, xs, ys):
            g = [r["runs"][n]["ckpt"][s] for r in rs]
            md.append(f"| {LAB[n]} | {s} | {y:.3f} ± {np.std([q['joint_attack']['auc'] for q in g]):.3f} | {np.mean([q['joint_attack']['tpr1'] for q in g]):.3f} | "
                      f"{x:.3f} ± {np.std([q['quality']['tstr'] for q in g]):.3f} | {np.mean([q['quality']['wd_num'] for q in g]):.3f} | {np.mean([q['quality']['tv_cat'] for q in g]):.3f} |")
    ax.set_xlabel("utility: TSTR AUC (higher better)"); ax.set_ylabel("privacy leak: joint-attack AUC (lower better)")
    ax.set_title(f"{ds}: exponential tilt p(t)∝exp(−λg(t)) × early stopping"); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(f"figures/{ds}_fig5_tilt.png", dpi=150); plt.close(fig)
    # sampling distributions figure
    fig, ax = plt.subplots(figsize=(6, 3.5)); g = np.array(rs[0]["g"]); t = np.arange(1, 1001)
    for l in (1, 2, 4, 8): w = np.exp(-l * g); ax.plot(t, w / w.sum() * 1000, label=f"λ={l}")
    ax.plot(t, g / max(g.max(), 1e-8), "k:", label="g(t) (scaled)"); ax.set_xscale("log"); ax.set_xlabel("t"); ax.set_ylabel("p(t) × T"); ax.legend(fontsize=8)
    ax.set_title(f"{ds}: tilted timestep distributions (seed {rs[0]['seed']})"); fig.tight_layout(); fig.savefig(f"figures/{ds}_fig6_tilt_dist.png", dpi=150); plt.close(fig)
open("summary2.md", "w", encoding="utf-8").write("\n".join(md)); print("written summary2.md")
