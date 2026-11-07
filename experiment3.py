"""Two principled variants of leakage-guided reweighting.
 (A) online adaptive tilt: g(t) is re-estimated every K steps on a small AUDIT split (members vs held-out rows that are
     NOT the evaluation non-members), p(t) ∝ exp(-λ g(t)) updated with EMA.  No offline curve needed.
 (B) per-component weighting: uniform t, loss = w_num(t) ℓ_num + w_cat(t) ℓ_cat with w_c(t) ∝ exp(-λ g_c(t)),
     g_c from the offline uniform curve of that column type (each normalised to mean 1 over t).
Usage: python experiment3.py <dataset> <seed>   -> results3/<dataset>_s<seed>.json
"""
import sys, json, os, time, numpy as np, torch
sys.argv = sys.argv[:3] + ["2000", "15000"]
from experiment import *  # noqa
import experiment as E
E.ATTACK_EXCLUDE = np.arange(500)  # audit members steer training, so they stay out of the attack test half

os.makedirs("results3", exist_ok=True); OUT3 = f"results3/{DATASET}_s{SEED}.json"
check_config(f"results/{DATASET}_s{SEED}.json")
base = json.load(open(f"results/{DATASET}_s{SEED}.json")); c = base["uniform"]["curve"]
def interp_g(key):
    g = np.clip(np.array(c[key]) - 0.5, 0, None); g = np.interp(np.arange(T), np.array(TS), g); return g / (g.max() + 1e-8)
R3 = {"dataset": DATASET, "seed": SEED, "runs": {}}
CK = (9000, 15000)

# audit split: 500 members + 500 fresh rows beyond the test split (disjoint from eval non-members and test)
aud_rows = df[2 * N_MEM + 5000: 2 * N_MEM + 5500]
Xn_a, Xc_a = enc(aud_rows); am = torch.arange(500, device=dev)
BINS = np.array([1, 3, 6, 10, 15, 22, 32, 45, 62, 85, 115, 155, 205, 270, 350, 450, 570, 700, 850, 999])

@torch.no_grad()
def estimate_g(model, reps=2):
    """per-bin relative loss gap (non-member - member)/non-member on the audit split, joint loss; clipped >= 0"""
    model.eval(); g = []
    for t in BINS:
        tt = torch.full((500,), int(t), device=dev, dtype=torch.long)
        lm = np.mean([sum(x.mean().item() for x in losses(model, Xn_m[am], Xc_m[am], tt)) for _ in range(reps)])
        la = np.mean([sum(x.mean().item() for x in losses(model, Xn_a, Xc_a, tt)) for _ in range(reps)])
        g.append(max(0.0, (la - lm) / (la + 1e-8)))
    model.train(); g = np.interp(np.arange(T), BINS, np.array(g)); return g / (g.max() + 1e-8)

def train_online(lam, K=500, ema=0.7, steps=STEPS, bs=256, tag=""):
    torch.manual_seed(SEED); model = MLP().to(dev); opt = torch.optim.Adam(model.parameters(), 1e-3)
    g = np.zeros(T); p = torch.ones(T, device=dev) / T; saved, hist, t0 = {}, [], time.time()
    for s in range(1, steps + 1):
        if s % K == 0:
            g = ema * g + (1 - ema) * estimate_g(model); w = np.exp(-lam * g)
            p = torch.tensor(w / w.sum(), device=dev, dtype=torch.float); hist.append((s, g[[0, 49, 99, 199, 399, 799]].round(3).tolist()))
        idx = torch.randint(0, N_MEM, (bs,), device=dev); t = torch.multinomial(p, bs, replacement=True)
        ln, lc = losses(model, Xn_m[idx], Xc_m[idx], t); loss = (ln + lc).mean(); opt.zero_grad(); loss.backward(); opt.step()
        if s in CK: saved[s] = {k: v.clone() for k, v in model.state_dict().items()}
    print(f"  [{tag}] {steps} steps, {time.time()-t0:.0f}s; final g at t=1,50,100,200,400,800: {hist[-1][1]}", flush=True)
    return saved, hist, g.tolist()

def train_component(lam, steps=STEPS, bs=256, tag=""):
    torch.manual_seed(SEED); model = MLP().to(dev); opt = torch.optim.Adam(model.parameters(), 1e-3)
    wn = np.exp(-lam * interp_g("num")); wc = np.exp(-lam * interp_g("cat")); wn, wc = wn / wn.mean(), wc / wc.mean()
    wn = torch.tensor(wn, device=dev, dtype=torch.float); wc = torch.tensor(wc, device=dev, dtype=torch.float)
    saved, t0 = {}, time.time()
    for s in range(1, steps + 1):
        idx = torch.randint(0, N_MEM, (bs,), device=dev); t = torch.randint(0, T, (bs,), device=dev)
        ln, lc = losses(model, Xn_m[idx], Xc_m[idx], t); loss = (wn[t] * ln + wc[t] * lc).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if s in CK: saved[s] = {k: v.clone() for k, v in model.state_dict().items()}
    print(f"  [{tag}] {steps} steps, {time.time()-t0:.0f}s", flush=True)
    return saved

print(f"== {DATASET} seed {SEED}: online-adaptive + per-component", flush=True)
for lam in (4, 8):
    saved, hist, gfin = train_online(lam, tag=f"online_l{lam}")
    R3["runs"][f"online_l{lam}"] = {"g_final": gfin, "g_hist": hist, "ckpt": {}}
    for s in CK:
        m = MLP().to(dev); m.load_state_dict(saved[s]); R3["runs"][f"online_l{lam}"]["ckpt"][s] = evaluate(m, f"online_l{lam}@{s}")
    json.dump(R3, open(OUT3, "w"))
for lam in (4, 8):
    saved = train_component(lam, tag=f"comp_l{lam}")
    R3["runs"][f"comp_l{lam}"] = {"ckpt": {}}
    for s in CK:
        m = MLP().to(dev); m.load_state_dict(saved[s]); R3["runs"][f"comp_l{lam}"]["ckpt"][s] = evaluate(m, f"comp_l{lam}@{s}")
    json.dump(R3, open(OUT3, "w"))
print("saved", OUT3, flush=True)
