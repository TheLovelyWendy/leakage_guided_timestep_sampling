"""Aggregate results7/*.json (supplementary experiments) -> summaries/summary7.md."""
import json, glob, os, numpy as np
os.makedirs("summaries", exist_ok=True)
G = {}
for f in sorted(glob.glob("results7/*_s*.json")):
    r = json.load(open(f))
    if r.get("complete") and r["steps"] == 15000: G.setdefault(r["dataset"], []).append(r)
def q(r, nm, s=None): return r["runs"][nm]["ckpt"][str(s or r["steps"])]
def ms(v, d=3): return f"{np.mean(v):.{d}f} ± {np.std(v):.{d}f}"
md = ["# Supplementary experiments (experiment7, n=2000, 15k steps, g and intervals from results6)\n"]
ROWS = [("Uniform", "uniform", None), ("Early stop 3k", "uniform", 3000), ("Early stop 6k", "uniform", 6000), ("tilt l=4", "tilt_l4", None), ("tilt l=8", "tilt_l8", None),
        ("Narrow cat x0.1", "narrow_cat", None), ("Narrow joint x0.1", "narrow_joint", None), ("Narrow random x0.1", "narrow_rand", None),
        ("Mask cat", "mask_cat", None), ("Mask joint", "mask_joint", None), ("tilt l=8, independent dev preprocessing", "tilt_l8_indep", None)]
for ds, rs in sorted(G.items()):
    md.append(f"\n## {ds} ({len(rs)} seeds)\n")
    md.append("Windows: " + "; ".join(str(r["windows"]) for r in rs))
    md.append("Real-data reference TRTR (GB / LR): " + ms([r["real_ref"]["trtr_gb"] for r in rs]) + " / " + ms([r["real_ref"]["trtr_lr"] for r in rs]))
    md.append("g correlations: " + "; ".join(f"{k} {ms([r['g_corr'][k] for r in rs])}" for k in rs[0]["g_corr"]))
    md.append("Per-component loss scale (weighted / unweighted mean loss on the uniform model): " + ", ".join(f"{k} {ms([r['comp_scale'][k] for r in rs], 2)}" for k in rs[0]["comp_scale"]))
    tr = np.mean([r["runs"]["uniform"]["train_seconds"] for r in rs])
    md.append(f"Time (s): train 15k steps {tr:.0f}, dev train {np.mean([r['time']['dev_train'] for r in rs]):.0f}, offline audit {np.mean([r['time']['offline_audit'] for r in rs]):.1f}, "
              f"one online audit {np.mean([r['time']['online_audit_once'] for r in rs]):.2f} (x30 per run = {30 * np.mean([r['time']['online_audit_once'] for r in rs]):.1f}), "
              f"sample 2000 rows {np.mean([r['time']['sample_2000'] for r in rs]):.1f}, evaluate {np.mean([q(r, 'uniform')['eval_seconds'] for r in rs]):.0f}")
    md.append("\n| config | joint AUC | TPR@1% | TSTR GB | TSTR LR | WD test | TV test | num corr err | cat assoc err | mixed assoc err |\n|---|---|---|---|---|---|---|---|---|---|")
    for lab, nm, s in ROWS:
        e = [q(r, nm, s) for r in rs]
        md.append(f"| {lab} | {ms([x['joint_attack']['auc'] for x in e])} | {np.mean([x['joint_attack']['tpr1'] for x in e]):.3f} | {ms([x['quality']['tstr'] for x in e])} | "
                  f"{ms([x['util2']['tstr_lr'] for x in e])} | {np.mean([x['quality']['wd_test'] for x in e]):.3f} | {np.mean([x['quality']['tv_test'] for x in e]):.3f} | "
                  f"{ms([x['util2']['num_corr_err'] for x in e])} | {ms([x['util2']['cat_assoc_err'] for x in e])} | {ms([x['util2']['mixed_assoc_err'] for x in e])} |")
open("summaries/summary7.md", "w", encoding="utf-8").write("\n".join(md)); print("\n".join(md))
