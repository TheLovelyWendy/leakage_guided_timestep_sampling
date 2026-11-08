"""Unified pipeline. g(t) and intervals come from a separate dev model trained on disjoint rows with its own seed.
Audit members of the online variant stay out of the attack test half for every run. Categorical sampling uses the exact posterior.
Usage: python experiment6.py <dataset> <seed> <n_mem> <steps> <full|robust>  -> results6/<dataset>_n<n>_k<steps>_s<seed>.json
Restarting resumes from the runs already stored.
"""
import sys, json, os, time, numpy as np, torch
import experiment as E
from experiment import MLP, T, TS, dev, DOWN, losses
from sklearn.metrics import roc_auc_score
MODE = sys.argv[5] if len(sys.argv) > 5 else "full"
N, STEPS, SEED, DS = E.N_MEM, E.STEPS, E.SEED, E.DATASET
os.makedirs("results6", exist_ok=True); OUT = f"results6/{DS}_n{N}_k{STEPS}_s{SEED}.json"
R = json.load(open(OUT)) if os.path.exists(OUT) else {"dataset": DS, "seed": SEED, "n_mem": N, "steps": STEPS, "mode": MODE, "runs": {}}
def save(): json.dump(R, open(OUT, "w"))
AUD = min(500, N // 2); E.ATTACK_EXCLUDE = np.arange(AUD)
aud = E.df[4 * N + 5000: 4 * N + 5000 + AUD]; assert len(aud) == AUD, "not enough rows for the audit split"
Xn_a, Xc_a = E.enc(aud); am = torch.arange(AUD, device=dev)
print(f"== {DS} seed {SEED}: n_mem={N} steps={STEPS} mode={MODE}", flush=True)

def g_of(curve):
    g = np.clip(np.array(curve) - 0.5, 0, None); g = np.interp(np.arange(T), np.array(TS), g)
    return g / g.max() if g.max() > 0 else g

def encode(xn, xc): return torch.cat([xn, E.onehot(xc) / np.sqrt(2)], 1)
M_enc, N_enc = encode(E.Xn_m, E.Xc_m), encode(E.Xn_n, E.Xc_n)
@torch.no_grad()
def dcr_audit(model):
    sn, sc = E.sample(model, N)
    xn = torch.tensor(E.qt.transform(E.pd.DataFrame(sn, columns=E.num_cols)), dtype=torch.float32, device=dev)
    S = encode(xn, torch.tensor(sc, device=dev).long())
    m = torch.cdist(M_enc, S).min(1).values.cpu().numpy(); n = torch.cdist(N_enc, S).min(1).values.cpu().numpy()
    return {"attack_auc": float(roc_auc_score(np.r_[np.ones(N), np.zeros(N)], -np.r_[m, n])),
            "median_dcr_member": float(np.median(m)), "median_dcr_non": float(np.median(n))}

def evaluate(m, tag):
    out = E.evaluate(m, tag); out["dcr"] = dcr_audit(m); return out
def run(name, wt=None, ckpts=(), trainer=None):
    if name in R["runs"]: print("  skip", name, flush=True); return
    m, ck = E.train(wt, tag=name, ckpts=ckpts) if trainer is None else trainer()
    R["runs"][name] = {"ckpt": {STEPS: evaluate(m, name)}}; save()
    for s, sd in ck.items():
        mm = MLP().to(dev); mm.load_state_dict(sd); R["runs"][name]["ckpt"][s] = evaluate(mm, f"{name}@{s}"); save()

# ---------- dev model on disjoint rows: leakage curve, g(t) and intervals ----------
if "g" not in R:
    split = {k: getattr(E, k) for k in ("Xn_m", "Xc_m", "Xn_n", "Xc_n")}
    d = E.df[2 * N + 5000: 4 * N + 5000]; assert len(d) == 2 * N, "not enough rows for the dev split"
    E.Xn_m, E.Xc_m = E.enc(d[:N]); E.Xn_n, E.Xc_n = E.enc(d[N:]); E.SEED = SEED + 1000
    dm, _ = E.train(np.ones(T), tag="dev"); c, _, _ = E.leakage_curve(dm); del dm
    for k, v in split.items(): setattr(E, k, v)
    E.SEED = SEED
    R["dev_curve"] = c; R["g"] = {k: g_of(c[k]).tolist() for k in ("joint", "num", "cat")}
    pj, pn, pc = (TS[int(np.argmax(c[k]))] for k in ("joint", "num", "cat"))
    def around(p): return max(1, p // 2), min(T - 1, p * 2 + 20)
    hi = around(pj); width = hi[1] - hi[0]; lo = (T - 50 - width, T - 50)
    cands = [r for r in range(1, T - width) if r + width <= hi[0] or r >= hi[1]]
    if not cands: sys.exit(f"no random interval of width {width} avoids {hi}")
    r0 = int(np.random.RandomState(SEED + 100).choice(cands)); rnd = (r0, r0 + width)
    R["intervals"] = {"peak_joint": pj, "peak_num": pn, "peak_cat": pc, "high": hi, "low": lo, "random": rnd, "num_peak": around(pn), "cat_peak": around(pc)}
    print("  dev intervals:", R["intervals"], flush=True); save()
g = {k: np.array(v) for k, v in R["g"].items()}; I = R["intervals"]
def w(lo_, hi_): a = np.ones(T); a[lo_:hi_] = DOWN; return a
CK = tuple(STEPS // 5 * i for i in range(1, 5))

# ---------- online and per-component trainers ----------
BINS = np.array([1, 3, 6, 10, 15, 22, 32, 45, 62, 85, 115, 155, 205, 270, 350, 450, 570, 700, 850, 999])
@torch.no_grad()
def estimate_g(model, reps=2):
    model.eval(); out = []
    for t in BINS:
        tt = torch.full((AUD,), int(t), device=dev, dtype=torch.long)
        lm = np.mean([sum(x.mean().item() for x in losses(model, E.Xn_m[am], E.Xc_m[am], tt)) for _ in range(reps)])
        la = np.mean([sum(x.mean().item() for x in losses(model, Xn_a, Xc_a, tt)) for _ in range(reps)])
        out.append(max(0.0, (la - lm) / (la + 1e-8)))
    model.train(); gg = np.interp(np.arange(T), BINS, np.array(out)); return gg / (gg.max() + 1e-8)
def train_online(lam, ckpts, K=500, ema=0.7, bs=256):
    torch.manual_seed(SEED); model = MLP().to(dev); opt = torch.optim.Adam(model.parameters(), 1e-3)
    gg = np.zeros(T); p = torch.ones(T, device=dev) / T; saved, t0 = {}, time.time()
    for s in range(1, STEPS + 1):
        if s % K == 0:
            gg = ema * gg + (1 - ema) * estimate_g(model); ww = np.exp(-lam * gg); p = torch.tensor(ww / ww.sum(), device=dev, dtype=torch.float)
        idx = torch.randint(0, N, (bs,), device=dev); t = torch.multinomial(p, bs, replacement=True)
        ln, lc = losses(model, E.Xn_m[idx], E.Xc_m[idx], t); loss = (ln + lc).mean(); opt.zero_grad(); loss.backward(); opt.step()
        if s in ckpts: saved[s] = {k: v.clone() for k, v in model.state_dict().items()}
    R.setdefault("g_online", {})[f"online_l{lam}"] = gg.tolist()
    print(f"  [online_l{lam}] {STEPS} steps, {time.time()-t0:.0f}s", flush=True); return model, saved
def train_component(lam, ckpts, bs=256):
    torch.manual_seed(SEED); model = MLP().to(dev); opt = torch.optim.Adam(model.parameters(), 1e-3)
    wn, wc = np.exp(-lam * g["num"]), np.exp(-lam * g["cat"]); wn, wc = wn / wn.mean(), wc / wc.mean()
    wn = torch.tensor(wn, device=dev, dtype=torch.float); wc = torch.tensor(wc, device=dev, dtype=torch.float); saved, t0 = {}, time.time()
    for s in range(1, STEPS + 1):
        idx = torch.randint(0, N, (bs,), device=dev); t = torch.randint(0, T, (bs,), device=dev)
        ln, lc = losses(model, E.Xn_m[idx], E.Xc_m[idx], t); loss = (wn[t] * ln + wc[t] * lc).mean(); opt.zero_grad(); loss.backward(); opt.step()
        if s in ckpts: saved[s] = {k: v.clone() for k, v in model.state_dict().items()}
    print(f"  [comp_l{lam}] {STEPS} steps, {time.time()-t0:.0f}s", flush=True); return model, saved

# ---------- grid ----------
run("uniform", np.ones(T), CK)
if MODE == "full":
    for n, iv in (("down_high", I["high"]), ("down_low", I["low"]), ("down_rand", I["random"]), ("down_numpeak", I["num_peak"]), ("down_catpeak", I["cat_peak"])): run(n, w(*iv))
    run("ushape", np.exp(3.0 * np.abs(np.arange(T) / T - 0.5) * 2))
    for l in (1, 2, 4, 8): run(f"tilt_l{l}", np.exp(-l * g["joint"]), CK[1:])
    for l in (4, 8): run(f"online_l{l}", trainer=lambda l=l: train_online(l, (CK[2],)))
    for l in (4, 8): run(f"comp_l{l}", trainer=lambda l=l: train_component(l, (CK[2],)))
else:
    run("hard_high", w(*I["high"]))
    for l in (4, 8): run(f"tilt_l{l}", np.exp(-l * g["joint"]), (CK[1], CK[3]))
R["complete"] = True; save(); print("saved", OUT, flush=True)
