"""Validation with an independent split and a non-loss audit.
g(t) comes from a separate model trained on disjoint dev rows, with its own seed, and is never computed on evaluation rows.
tilt_l8_same uses g(t) from the evaluation rows, which measures the optimism of selecting and evaluating on the same data.
All runs use the corrected timestep index. Every evaluation adds a distance-based audit on generated rows.
Usage: python experiment5.py <dataset> <seed> [n_members] [steps] -> results5/<dataset>_s<seed>.json
"""
import sys, json, os, ctypes, numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(2)
if os.name == "nt":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # below normal
import experiment as E
from sklearn.metrics import roc_auc_score

T, TS, N, STEPS, SEED, dev = E.T, E.TS, E.N_MEM, E.STEPS, E.SEED, E.dev
os.makedirs("results5", exist_ok=True); OUT = f"results5/{E.DATASET}_s{SEED}.json"
E.check_config(OUT)
R = {"dataset": E.DATASET, "seed": SEED, "n_mem": N, "steps": STEPS, "runs": {}}

def curve_to_g(c):
    g = np.clip(np.array(c["joint"]) - 0.5, 0, None)
    g = np.interp(np.arange(T), np.array(TS), g)  # weights[j] = g(j), matching abar[j] in training
    return g / (g.max() + 1e-8)

def encode(xn, xc):
    return torch.cat([xn, E.onehot(xc) / np.sqrt(2)], 1)

M_enc, N_enc = encode(E.Xn_m, E.Xc_m), encode(E.Xn_n, E.Xc_n)

@torch.no_grad()
def dcr_audit(model):
    """Black-box audit from generated rows only. Attack score: negative distance to the nearest generated row."""
    sn, sc = E.sample(model, N)
    xn = torch.tensor(E.qt.transform(E.pd.DataFrame(sn, columns=E.num_cols)), dtype=torch.float32, device=dev)
    S = encode(xn, torch.tensor(sc, device=dev).long())
    to_mem = torch.cdist(S, M_enc).min(1).values; to_non = torch.cdist(S, N_enc).min(1).values
    m = torch.cdist(M_enc, S).min(1).values.cpu().numpy(); n = torch.cdist(N_enc, S).min(1).values.cpu().numpy()
    return {"closer_to_member": float((to_mem < to_non).float().mean()),  # 0.5 means no preference
            "median_dcr_member": float(to_mem.median()), "median_dcr_non": float(to_non.median()),
            "attack_auc": float(roc_auc_score(np.r_[np.ones(N), np.zeros(N)], -np.r_[m, n]))}

def evaluate(model, tag):
    out = E.evaluate(model, tag); out["dcr"] = dcr_audit(model)
    print(f"    {tag} dcr: {out['dcr']}", flush=True)
    json.dump(R, open(OUT, "w"))
    return out

print(f"== {E.DATASET} seed {SEED}", flush=True)
# dev model on disjoint rows and its own seed
split = {k: getattr(E, k) for k in ("Xn_m", "Xc_m", "Xn_n", "Xc_n")}
d = E.df[2 * N + 5000:4 * N + 5000]
E.Xn_m, E.Xc_m = E.enc(d[:N]); E.Xn_n, E.Xc_n = E.enc(d[N:]); E.SEED = SEED + 1000
dev_model, _ = E.train(np.ones(T), tag="dev")
c_dev, _, _ = E.leakage_curve(dev_model); g_dev = curve_to_g(c_dev)
for k, v in split.items(): setattr(E, k, v)
E.SEED = SEED
R["g_dev"] = g_dev.tolist(); del dev_model

CK = (STEPS // 5, STEPS * 3 // 5)
base, ck = E.train(np.ones(T), tag="uniform", ckpts=CK)
R["runs"]["uniform"] = {"ckpt": {}}
R["runs"]["uniform"]["ckpt"][STEPS] = evaluate(base, "uniform")
for s, sd in ck.items():
    m = E.MLP().to(dev); m.load_state_dict(sd); R["runs"]["uniform"]["ckpt"][s] = evaluate(m, f"uniform@{s}")
g_same = curve_to_g(R["runs"]["uniform"]["ckpt"][STEPS]["curve"]); R["g_same"] = g_same.tolist()

for name, wt in {"tilt_l4": np.exp(-4 * g_dev), "tilt_l8": np.exp(-8 * g_dev), "tilt_l8_same": np.exp(-8 * g_same)}.items():
    m, _ = E.train(wt, tag=name)
    R["runs"][name] = {"ckpt": {}}; R["runs"][name]["ckpt"][STEPS] = evaluate(m, name)
    json.dump(R, open(OUT, "w"))
R["complete"] = True; json.dump(R, open(OUT, "w")); print("saved", OUT, flush=True)
