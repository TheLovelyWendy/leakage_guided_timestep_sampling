"""Robustness: does the tilt rule still help with a different training-set size or training length?
Each run trains its own uniform baseline (with checkpoints), measures g(t), then trains tilt λ=4, tilt λ=8 and the hard interval.
Usage: python experiment4.py <dataset> <seed> <n_members> <steps>   -> results4/<dataset>_n<n>_k<steps>_s<seed>.json
"""
import sys, json, os, numpy as np, torch
from experiment import *  # noqa  (argv: dataset seed n_members steps)

os.makedirs("results4", exist_ok=True)
OUT4 = f"results4/{DATASET}_n{N_MEM}_k{STEPS}_s{SEED}.json"
R4 = {"dataset": DATASET, "seed": SEED, "n_mem": N_MEM, "steps": STEPS, "runs": {}}
CK = tuple(sorted({STEPS // 5, STEPS * 2 // 5, STEPS * 3 // 5, STEPS * 4 // 5}))
print(f"== {DATASET} seed {SEED}: n_mem={N_MEM} steps={STEPS}", flush=True)

base, ck = train(np.ones(T), tag="uniform", ckpts=CK)
R4["runs"]["uniform"] = {"ckpt": {STEPS: evaluate(base, "uniform")}}
for s, sd in ck.items():
    m = MLP().to(dev); m.load_state_dict(sd); R4["runs"]["uniform"]["ckpt"][s] = evaluate(m, f"uniform@{s}")
json.dump(R4, open(OUT4, "w"))

c = R4["runs"]["uniform"]["ckpt"][STEPS]["curve"]
g = np.clip(np.array(c["joint"]) - 0.5, 0, None); g = np.interp(np.arange(1, T + 1), np.array(TS), g); g = g / (g.max() + 1e-8)
pj = TS[int(np.argmax(c["joint"]))]; hi = (max(1, pj // 2), min(T - 1, pj * 2 + 20))
R4["g"] = g.tolist(); R4["high"] = hi
def w_hard(): a = np.ones(T); a[hi[0]:hi[1]] = DOWN; return a
configs = {"tilt_l4": np.exp(-4 * g), "tilt_l8": np.exp(-8 * g), "hard_high": w_hard()}
for name, wt in configs.items():
    m, ck = train(wt, tag=name, ckpts=(CK[1], CK[3]))
    R4["runs"][name] = {"ckpt": {STEPS: evaluate(m, name)}}
    for s, sd in ck.items():
        mm = MLP().to(dev); mm.load_state_dict(sd); R4["runs"][name]["ckpt"][s] = evaluate(mm, f"{name}@{s}")
    json.dump(R4, open(OUT4, "w"))
print("saved", OUT4, flush=True)
