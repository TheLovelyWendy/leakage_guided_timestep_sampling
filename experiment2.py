"""Follow-up: exponential-tilt timestep sampling p(t) ∝ exp(-λ g(t)) and its combination with early stopping.
g(t) = measured per-t joint leakage (AUC-0.5, clipped at 0) from the uniform run of the SAME dataset/seed in results/.
Usage: python experiment2.py <dataset> <seed>
Writes results2/<dataset>_s<seed>.json
"""
import sys, json, os, numpy as np, torch
sys.argv = sys.argv[:3] + ["2000", "15000"]
from experiment import *  # noqa  (reads DATASET, SEED from argv; defines train/evaluate/MLP/T/TS)

os.makedirs("results2", exist_ok=True)
OUT2 = f"results2/{DATASET}_s{SEED}.json"
check_config(f"results/{DATASET}_s{SEED}.json")
base = json.load(open(f"results/{DATASET}_s{SEED}.json"))
c = base["uniform"]["curve"]
g_grid = np.clip(np.array(c["joint"]) - 0.5, 0, None)
g = np.interp(np.arange(T), np.array(TS), g_grid); g = g / g.max() if g.max() > 0 else g  # scale-free in [0,1], all zero means uniform
R2 = {"dataset": DATASET, "seed": SEED, "g": g.tolist(), "runs": {}}
CK = (6000, 9000, 12000, 15000)
hi = base["intervals"]["high"]
def w_hard(): a = np.ones(T); a[hi[0]:hi[1]] = DOWN; return a
configs = {f"tilt_l{l}": np.exp(-l * g) for l in (1, 2, 4, 8)}
configs["hard_high"] = w_hard()
print(f"== {DATASET} seed {SEED}: tilt sweep; effective mass in high interval per config:", flush=True)
for n, wt in configs.items(): print(f"   {n}: {wt[hi[0]:hi[1]].sum()/wt.sum():.3f} (uniform {(hi[1]-hi[0])/T:.3f})", flush=True)
for name, wt in configs.items():
    model, ck = train(wt, tag=name, ckpts=CK[:-1])
    ck[CK[-1]] = model.state_dict()
    R2["runs"][name] = {"weights_sum_high": float(wt[hi[0]:hi[1]].sum() / wt.sum()), "ckpt": {}}
    for s in CK:
        m = MLP().to(dev); m.load_state_dict(ck[s]); R2["runs"][name]["ckpt"][s] = evaluate(m, f"{name}@{s}")
    json.dump(R2, open(OUT2, "w"))
print("saved", OUT2, flush=True)
