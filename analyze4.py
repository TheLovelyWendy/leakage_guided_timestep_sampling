"""Aggregate results4/*.json -> figures/<ds>_fig10_robustness.png and summary4.md"""
import json, glob, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
os.makedirs("figures", exist_ok=True)
NEED = ["uniform", "tilt_l4", "tilt_l8", "hard_high"]
groups = {}
for f in sorted(glob.glob("results4/*_s*.json")):
    try:
        r = json.load(open(f)); S = str(r["steps"])
        ok = all(n in r["runs"] and S in r["runs"][n]["ckpt"] for n in NEED) and len(r["runs"]["uniform"]["ckpt"]) >= 2 \
             and all(len(r["runs"][n]["ckpt"]) >= 3 for n in NEED[1:])
    except Exception: ok = False
    if not ok: print("skip incomplete", f); continue
    groups.setdefault((r["dataset"], r["n_mem"], r["steps"]), []).append(r)
if not groups: print("no complete runs"); raise SystemExit(0)

def m(e): return dict(auc=e["joint_attack"]["auc"], tpr=e["joint_attack"]["tpr1"], tstr=e["quality"]["tstr"], wd=e["quality"]["wd_num"], tv=e["quality"]["tv_cat"])
COLS = [("auc", "joint-attack AUC"), ("tpr", "TPR@1%"), ("tstr", "TSTR"), ("wd", "WD"), ("tv", "TV")]
def agg(evs):
    ms = [m(e) for e in evs]; return {k: (np.mean([x[k] for x in ms]), np.std([x[k] for x in ms])) for k, _ in COLS}
def line(lab, a, n): return f"| {lab} | {n} | " + " | ".join(f"{a[k][0]:.3f} ± {a[k][1]:.3f}" for k, _ in COLS) + " |"

md = ["# Robustness to training-set size and training length\n"]; per_ds = {}
for (ds, n_mem, steps), rs in sorted(groups.items()):
    S = str(steps)
    md.append(f"\n## {ds}, n_mem={n_mem}, steps={steps} ({len(rs)} seeds: {sorted(r['seed'] for r in rs)})\n\n| config | n | " + " | ".join(h for _, h in COLS) + " |\n|---|---|" + "---|" * len(COLS))
    cks = sorted(rs[0]["runs"]["uniform"]["ckpt"].keys(), key=int)
    path = []
    for c in cks:
        evs = [r["runs"]["uniform"]["ckpt"][c] for r in rs if c in r["runs"]["uniform"]["ckpt"]]
        a = agg(evs); path.append((int(c), a)); md.append(line(f"uniform @{c}" + (" (final)" if c == S else ""), a, len(evs)))
    iv = {}
    for n in NEED[1:]:
        evs = [r["runs"][n]["ckpt"][S] for r in rs]; iv[n] = agg(evs); md.append(line(f"{n} @{S} (final)", iv[n], len(evs)))
    per_ds.setdefault(ds, []).append((n_mem, steps, path, iv))
for ds, items in per_ds.items():
    items.sort(key=lambda x: (x[0], x[1])); k = len(items); nc = min(k, 3); nr = (k + nc - 1) // nc
    fig, axs = plt.subplots(nr, nc, figsize=(5 * nc, 4.2 * nr), squeeze=False)
    for ax in axs.ravel()[k:]: ax.axis("off")
    for ax, (n_mem, steps, path, iv) in zip(axs.ravel(), items):
        ax.plot([a["tstr"][0] for _, a in path], [a["auc"][0] for _, a in path], "k--o", ms=4, label="uniform early-stop path")
        for s, a in path: ax.annotate(str(s), (a["tstr"][0], a["auc"][0]), fontsize=6, xytext=(2, 3), textcoords="offset points")
        for (n, a), col in zip(iv.items(), ("tab:blue", "tab:orange", "tab:red")):
            ax.scatter(a["tstr"][0], a["auc"][0], c=col, s=50, label=n, zorder=3)
        ax.set_title(f"n_mem={n_mem}, steps={steps}", fontsize=10); ax.set_xlabel("TSTR AUC"); ax.set_ylabel("joint-attack AUC"); ax.legend(fontsize=7)
    fig.suptitle(f"{ds}: robustness of tilt to training-set size / length"); fig.tight_layout(); fig.savefig(f"figures/{ds}_fig10_robustness.png", dpi=150); plt.close(fig)
    print(f"{ds}: {k} settings")
open("summary4.md", "w", encoding="utf-8").write("\n".join(md)); print("written summary4.md")
