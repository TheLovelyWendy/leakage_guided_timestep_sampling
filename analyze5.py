"""Aggregate results5/*.json -> summary5.md. Compares independent g, same-data g, and the stored results2 runs."""
import json, glob, os, numpy as np
runs = {}
for f in sorted(glob.glob("results5/*_s*.json")):
    r = json.load(open(f))
    if not r.get("complete"): print("skip incomplete", f); continue
    runs.setdefault(r["dataset"], []).append(r)

def row(label, qs):
    def ms(v): return f"{np.mean(v):.3f} ± {np.std(v):.3f}"
    return (f"| {label} | {ms([q['joint_attack']['auc'] for q in qs])} | {ms([q['dcr']['attack_auc'] for q in qs])} | "
            f"{np.mean([q['dcr']['closer_to_member'] for q in qs]):.3f} | {ms([q['quality']['tstr'] for q in qs])} | "
            f"{np.mean([q['quality']['wd_num'] for q in qs]):.3f} | {np.mean([q['quality']['tv_cat'] for q in qs]):.3f} |")

md = ["# Independent-split validation with DCR audit\n"]
for ds, rs in runs.items():
    STEPS = str(rs[0]["steps"]); CK = sorted(rs[0]["runs"]["uniform"]["ckpt"], key=int)
    md.append(f"\n## {ds} ({len(rs)} seeds)\n\n| config | joint AUC | DCR AUC | closer to member | TSTR | WD | TV |\n|---|---|---|---|---|---|---|")
    for s in CK: md.append(row(f"uniform@{s}", [r["runs"]["uniform"]["ckpt"][s] for r in rs]))
    for n in ("tilt_l4", "tilt_l8", "tilt_l8_same"): md.append(row(n, [r["runs"][n]["ckpt"][STEPS] for r in rs]))
    old = [f"results2/{ds}_s{r['seed']}.json" for r in rs]
    if all(os.path.exists(f) for f in old):
        o = [json.load(open(f)) for f in old]
        md.append(f"\nStored results2 tilt_l8 (old index, same-data g): joint AUC {np.mean([x['runs']['tilt_l8']['ckpt'][STEPS]['joint_attack']['auc'] for x in o]):.3f}, "
                  f"TSTR {np.mean([x['runs']['tilt_l8']['ckpt'][STEPS]['quality']['tstr'] for x in o]):.3f}")
    corr = [np.corrcoef(r["g_dev"], r["g_same"])[0, 1] for r in rs]
    md.append(f"\nCorrelation of g_dev and g_same per seed: {np.round(corr, 3).tolist()}")
    md.append("\nPer-seed joint AUC / DCR AUC / TSTR:\n")
    for r in rs:
        parts = []
        for n in ("uniform", "tilt_l8", "tilt_l8_same"):
            q = r["runs"][n]["ckpt"][STEPS]; parts.append(f"{n} {q['joint_attack']['auc']:.3f}/{q['dcr']['attack_auc']:.3f}/{q['quality']['tstr']:.3f}")
        md.append(f"- seed {r['seed']}: " + ", ".join(parts))
open("summary5.md", "w", encoding="utf-8").write("\n".join(md)); print("written summary5.md")
print("\n".join(md).encode("ascii", "replace").decode())
