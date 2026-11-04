"""Aggregate results3/*.json -> figures/<ds>_fig7_online.png, _fig8_online_g.png, _fig9_component.png and summary3.md"""
import json, glob, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
os.makedirs("figures", exist_ok=True)
NEED = ["online_l4", "online_l8", "comp_l4", "comp_l8"]; CKS = ["9000", "15000"]

def load(path):
    try: return json.load(open(path))
    except Exception: return None

def complete3(r):
    try:
        return all(n in r["runs"] and all(c in r["runs"][n]["ckpt"] for c in CKS) for n in NEED) and \
               all("g_final" in r["runs"][n] for n in NEED[:2])
    except Exception: return False

runs = {}
for f in sorted(glob.glob("results3/*_s*.json")):
    r = load(f)
    if r is None or not complete3(r): print("skip incomplete", f); continue
    runs.setdefault(r["dataset"], []).append(r)
if not runs: print("no complete runs"); raise SystemExit(0)

def metrics(e):
    c = e["curve"]
    return dict(auc=e["joint_attack"]["auc"], tpr=e["joint_attack"]["tpr1"], bj=max(c["joint"]), bn=max(c["num"]), bc=max(c["cat"]),
                tstr=e["quality"]["tstr"], wd=e["quality"]["wd_num"], tv=e["quality"]["tv_cat"])
COLS = [("auc", "joint-attack AUC"), ("tpr", "TPR@1%"), ("bj", "best-step joint AUC"), ("bn", "best-step num AUC"),
        ("bc", "best-step cat AUC"), ("tstr", "TSTR"), ("wd", "WD"), ("tv", "TV")]
def row(label, evals):
    ms = [metrics(e) for e in evals]
    if not ms: return None
    return f"| {label} | {len(ms)} | " + " | ".join(f"{np.mean([m[k] for m in ms]):.3f} ± {np.std([m[k] for m in ms]):.3f}" for k, _ in COLS) + " |"
def getp(d, *ks):
    try:
        for k in ks: d = d[k]
        return d
    except Exception: return None

md = ["# Online adaptive tilt and per-component weighting\n"]
for ds, rs in runs.items():
    seeds = [r["seed"] for r in rs]
    base = [load(f"results/{ds}_s{s}.json") for s in seeds]; r2 = [load(f"results2/{ds}_s{s}.json") for s in seeds]
    base = [b for b in base if b]; r2 = [r for r in r2 if r]
    groups = []  # (label, list of eval dicts)
    groups.append(("uniform @15000", [b["uniform"] for b in base]))
    groups.append(("uniform early-stop @9000", [x for x in (getp(b, "early_stop", "9000") for b in base) if x]))
    groups.append(("down_high (hard interval)", [x for x in (getp(b, "methods", "down_high") for b in base) if x]))
    for n in ("tilt_l4", "tilt_l8"):
        groups.append((f"offline {n} @15000", [x for x in (getp(r, "runs", n, "ckpt", "15000") for r in r2) if x]))
    for n in NEED:
        for c in CKS: groups.append((f"{n} @{c}", [r["runs"][n]["ckpt"][c] for r in rs]))
    md.append(f"\n## {ds} ({len(rs)} seeds: {sorted(seeds)})\n\n| config | n | " + " | ".join(h for _, h in COLS) + " |\n|---|---|" + "---|" * len(COLS))
    pts = []
    for lab, ev in groups:
        l = row(lab, ev)
        if l:
            md.append(l); m = [metrics(e) for e in ev]
            pts.append((lab, np.mean([x["tstr"] for x in m]), np.mean([x["auc"] for x in m])))
    # fig7
    fig, ax = plt.subplots(figsize=(8, 6))
    for lab, x, y in pts:
        col = "k" if lab.startswith("uniform") else ("tab:green" if lab.startswith("offline") else ("tab:blue" if lab.startswith("online") else ("tab:red" if lab.startswith("comp") else "tab:gray")))
        ax.scatter(x, y, c=col, s=40); ax.annotate(lab, (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("utility: TSTR AUC (higher better)"); ax.set_ylabel("privacy leak: joint-attack AUC (lower better)")
    ax.set_title(f"{ds}: offline tilt vs online tilt vs per-component"); fig.tight_layout(); fig.savefig(f"figures/{ds}_fig7_online.png", dpi=150); plt.close(fig)
    # fig8
    r0 = sorted(rs, key=lambda r: r["seed"])[0]; r2_0 = load(f"results2/{ds}_s{r0['seed']}.json"); t = np.arange(1, 1001)
    fig, ax = plt.subplots(figsize=(7, 4))
    for n, col in (("online_l4", "tab:blue"), ("online_l8", "tab:orange")):
        ax.plot(t, r0["runs"][n]["g_final"], color=col, label=f"online g ({n})")
    if r2_0 and "g" in r2_0: ax.plot(t, r2_0["g"], "k--", label="offline g (results2)")
    ax.set_xscale("log"); ax.set_xlabel("t"); ax.set_ylabel("g(t) (normalised)"); ax.legend(fontsize=8)
    ax.set_title(f"{ds}: online vs offline leakage estimate (seed {r0['seed']})"); fig.tight_layout()
    fig.savefig(f"figures/{ds}_fig8_online_g.png", dpi=150); plt.close(fig)
    # fig9
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    cu = [b["uniform"]["curve"] for b in base]
    series = [("uniform", cu, "k")] + [(n, [r["runs"][n]["ckpt"]["15000"]["curve"] for r in rs], col) for n, col in (("comp_l4", "tab:blue"), ("comp_l8", "tab:red"))]
    for ax, key in zip(axs, ("num", "cat")):
        for lab, cs, col in series:
            if not cs: continue
            ts = cs[0]["t"]; ax.plot(ts, np.mean([c[key] for c in cs], axis=0), "-o", ms=3, color=col, label=lab)
        ax.axhline(0.5, color="gray", lw=0.5); ax.set_xscale("log"); ax.set_xlabel("t"); ax.set_ylabel(f"single-step {key} AUC"); ax.set_title(f"{key} columns"); ax.legend(fontsize=8)
    fig.suptitle(f"{ds}: per-component weighting @15000 (mean over seeds)"); fig.tight_layout(); fig.savefig(f"figures/{ds}_fig9_component.png", dpi=150); plt.close(fig)
    print(f"{ds}: {len(rs)} complete seeds")
open("summary3.md", "w", encoding="utf-8").write("\n".join(md)); print("written summary3.md")
