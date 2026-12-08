"""Supplementary experiments on top of the unified pipeline (experiment6.py). Nothing here replaces results6.
For n_mem = 2000 and 15k steps, reusing g(t) and intervals stored from results6 (nrp/data/g6.json):
  A. Narrow windows of equal width (21 timesteps) at the categorical peak, the joint peak and a random place,
     down-weighted by 0.1 or masked, to separate the effect of location from the effect of strength.
  B. A dev model with its own quantile transform, to test curve transfer with independent preprocessing.
  C. Utility beyond TSTR (pairwise dependence errors, TSTR with logistic regression, real-data reference),
     loss scale of the per-component weights, and wall-clock cost of training, auditing and sampling.
Usage: python experiment7.py <dataset> <seed> [steps]  -> results7/<dataset>_s<seed>.json (resumable)
"""
import sys, json, os, time, numpy as np, torch
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], "2000", sys.argv[3] if len(sys.argv) > 3 else "15000"]
import experiment as E
from experiment import T, TS, dev, DOWN, losses
from scipy.stats import spearmanr
from sklearn.preprocessing import QuantileTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
N, STEPS, SEED, DS = E.N_MEM, E.STEPS, E.SEED, E.DATASET
os.makedirs("results7", exist_ok=True); OUT = f"results7/{DS}_s{SEED}.json"
R = json.load(open(OUT)) if os.path.exists(OUT) else {"dataset": DS, "seed": SEED, "n_mem": N, "steps": STEPS, "runs": {}, "time": {}}
def save(): json.dump(R, open(OUT, "w"))
_here = os.path.dirname(os.path.abspath(__file__)); _gp = [q for q in (os.path.join(_here, "g6.json"), os.path.join(_here, "nrp", "data", "g6.json")) if os.path.exists(q)][0]
G6 = json.load(open(_gp))[f"{DS}_s{SEED}"]
g = {k: np.array(v) for k, v in G6["g"].items()}; I = G6["intervals"]
AUD = 500; E.ATTACK_EXCLUDE = np.arange(AUD)  # same attack test rows as results6
print(f"== exp7 {DS} seed {SEED}: steps={STEPS}", flush=True)

# ---------- utility beyond TSTR ----------
LAST = [None]; _sample = E.sample
def _cap(model, n):
    out = _sample(model, n); LAST[0] = out; return out
E.sample = _cap  # quality() calls sample() through the module, so the samples it scores are captured here
rn_t = E.test[E.num_cols].values.astype(float); rc_t = E.Xc_t.cpu().numpy(); NN, K = E.NN, E.K
def cramer_v(x, y):
    tab = np.zeros((x.max() + 1, y.max() + 1)); np.add.at(tab, (x, y), 1)
    tab = tab[tab.sum(1) > 0][:, tab.sum(0) > 0]; n = tab.sum()
    if min(tab.shape) < 2: return 0.0
    ex = tab.sum(1, keepdims=True) * tab.sum(0, keepdims=True) / n
    return float(np.sqrt(((tab - ex) ** 2 / ex).sum() / (n * (min(tab.shape) - 1))))
def eta(xn, c):
    m = xn.mean(); tot = ((xn - m) ** 2).sum()
    if tot == 0: return 0.0
    return float(np.sqrt(sum((c == k).sum() * (xn[c == k].mean() - m) ** 2 for k in np.unique(c)) / tot))
def dep(xn, xc):
    s = np.nan_to_num(spearmanr(xn).correlation)
    cv = [cramer_v(xc[:, i], xc[:, j]) for i in range(len(K)) for j in range(i + 1, len(K))]
    et = [eta(xn[:, i], xc[:, j]) for i in range(NN) for j in range(len(K))]
    return s[np.triu_indices(NN, 1)], np.array(cv), np.array(et)
REAL_DEP = dep(rn_t, rc_t)
def onehot_np(xc): return np.concatenate([np.eye(k)[xc[:, i]] for i, k in enumerate(K[:-1])], 1)
def lr_auc(xn, xc, y):
    mu, sd = xn.mean(0), xn.std(0) + 1e-8
    X = np.c_[(xn - mu) / sd, onehot_np(xc)]; Xt = np.c_[(rn_t - mu) / sd, onehot_np(rc_t)]
    if len(np.unique(y)) < 2: return 0.5
    return float(roc_auc_score(rc_t[:, -1], LogisticRegression(max_iter=2000).fit(X, y).predict_proba(Xt)[:, 1]))
def extra_util(sn, sc):
    d = dep(sn, sc)
    return {"num_corr_err": float(np.mean(np.abs(d[0] - REAL_DEP[0]))), "cat_assoc_err": float(np.mean(np.abs(d[1] - REAL_DEP[1]))),
            "mixed_assoc_err": float(np.mean(np.abs(d[2] - REAL_DEP[2]))), "tstr_lr": lr_auc(sn, sc[:, :-1], sc[:, -1])}
if "real_ref" not in R:  # utility of the real members themselves, an upper reference for TSTR
    rn_m = E.mem[E.num_cols].values.astype(float); rc_m = E.Xc_m.cpu().numpy()
    gb = roc_auc_score(rc_t[:, -1], GradientBoostingClassifier(random_state=0).fit(np.c_[rn_m, rc_m[:, :-1]], rc_m[:, -1]).predict_proba(np.c_[rn_t, rc_t[:, :-1]])[:, 1])
    R["real_ref"] = {"trtr_gb": float(gb), "trtr_lr": lr_auc(rn_m, rc_m[:, :-1], rc_m[:, -1])}; save()

def evaluate(m, tag):
    t0 = time.time(); out = E.evaluate(m, tag); out["util2"] = extra_util(*LAST[0]); out["eval_seconds"] = time.time() - t0
    print(f"      util2 {out['util2']}", flush=True); return out
def run(name, wt, ckpts=()):
    if name in R["runs"]: print("  skip", name, flush=True); return None
    t0 = time.time(); m, ck = E.train(wt, tag=name, ckpts=ckpts); tt = time.time() - t0
    R["runs"][name] = {"ckpt": {STEPS: evaluate(m, name)}, "train_seconds": tt}; save()
    for s, sd in ck.items():
        mm = E.MLP().to(dev); mm.load_state_dict(sd); R["runs"][name]["ckpt"][s] = evaluate(mm, f"{name}@{s}"); save()
    return m
def w(lo, hi, f=DOWN): a = np.ones(T); a[lo:hi] = f; return a

# ---------- C. baselines with extra utility, loss scale of per-component weights, cost ----------
um = run("uniform", np.ones(T), (STEPS // 5, 2 * STEPS // 5))
if "comp_scale" not in R:
    if um is None:  # resumed after the uniform run was stored: retrain it, the seed is fixed
        um, _ = E.train(np.ones(T), tag="uniform-again")
    um.eval(); Ln, Lc = [], []
    with torch.no_grad():
        for t in range(0, T, 5):
            tt = torch.full((N,), t, device=dev, dtype=torch.long)
            ln, lc = losses(um, E.Xn_m, E.Xc_m, tt); Ln.append(ln.mean().item()); Lc.append(lc.mean().item())
    Ln, Lc = np.array(Ln), np.array(Lc); tg = np.arange(0, T, 5); cs = {}
    for lam in (4, 8):
        for c, L in (("num", Ln), ("cat", Lc)):
            wc = np.exp(-lam * g[c]); wc = wc / wc.mean(); cs[f"{c}_l{lam}"] = float(np.mean(wc[tg] * L) / np.mean(L))
    R["comp_scale"] = cs; save(); print("  comp loss scale (weighted / unweighted mean loss):", cs, flush=True)
    # cost of one offline audit (single-step curve over 24 t) and of one online audit step (20 bins, 500 + 500 rows)
    t0 = time.time(); E.leakage_curve(um); R["time"]["offline_audit"] = time.time() - t0
    BINS = [1, 3, 6, 10, 15, 22, 32, 45, 62, 85, 115, 155, 205, 270, 350, 450, 570, 700, 850, 999]
    aud = E.df[4 * N + 5000: 4 * N + 5000 + AUD]; Xn_a, Xc_a = E.enc(aud); am = torch.arange(AUD, device=dev)
    torch.cuda.synchronize(); t0 = time.time()
    with torch.no_grad():
        for t in BINS:
            tt = torch.full((AUD,), t, device=dev, dtype=torch.long)
            for _ in range(2): losses(um, E.Xn_m[am], E.Xc_m[am], tt); losses(um, Xn_a, Xc_a, tt)
    torch.cuda.synchronize(); R["time"]["online_audit_once"] = time.time() - t0
    t0 = time.time(); E.sample(um, N); R["time"]["sample_2000"] = time.time() - t0; save()
    um.train()
for l in (4, 8): run(f"tilt_l{l}", np.exp(-l * g["joint"]))

# ---------- A. equal-width narrow windows ----------
pj, hi = I["peak_joint"], I["high"]; W = 21
win_cat = (1, 1 + W); win_joint = (max(1, pj - W // 2), max(1, pj - W // 2) + W)
cands = [r for r in range(win_cat[1], 950 - W) if r + W <= hi[0] or r >= hi[1]]
r0 = int(np.random.RandomState(SEED + 200).choice(cands)); win_rand = (r0, r0 + W)
R["windows"] = {"cat": win_cat, "joint": win_joint, "random": win_rand}; save()
for nm, iv in (("narrow_cat", win_cat), ("narrow_joint", win_joint), ("narrow_rand", win_rand)): run(nm, w(*iv))
for nm, iv in (("mask_cat", win_cat), ("mask_joint", win_joint)): run(nm, w(*iv, f=0.0))

# ---------- B. dev model with its own quantile transform ----------
if "g_indep" not in R:
    keep = {k: getattr(E, k) for k in ("Xn_m", "Xc_m", "Xn_n", "Xc_n", "qt")}
    d = E.df[2 * N + 5000: 4 * N + 5000]
    E.qt = QuantileTransformer(output_distribution="normal", n_quantiles=min(1000, N), random_state=SEED + 1000).fit(d[:N][E.num_cols])
    E.Xn_m, E.Xc_m = E.enc(d[:N]); E.Xn_n, E.Xc_n = E.enc(d[N:]); E.SEED = SEED + 1000
    t0 = time.time(); dm, _ = E.train(np.ones(T), tag="dev-indep"); R["time"]["dev_train"] = time.time() - t0
    c, _, _ = E.leakage_curve(dm); del dm
    for k, v in keep.items(): setattr(E, k, v)
    E.SEED = SEED
    gi = np.clip(np.array(c["joint"]) - 0.5, 0, None); gi = np.interp(np.arange(T), np.array(TS), gi); gi = gi / gi.max() if gi.max() > 0 else gi
    R["dev_indep_curve"] = c; R["g_indep"] = gi.tolist()
    R["g_corr"] = {"indep_vs_shared": float(np.corrcoef(gi, g["joint"])[0, 1]),
                   "indep_vs_eval": float(np.corrcoef(np.array(c["joint"]), np.array(G6["eval_curve_joint"]))[0, 1]),
                   "shared_vs_eval": float(np.corrcoef(np.array(G6["dev_curve_joint"]), np.array(G6["eval_curve_joint"]))[0, 1])}
    print("  g correlations:", R["g_corr"], flush=True); save()
run("tilt_l8_indep", np.exp(-8 * np.array(R["g_indep"])))
R["complete"] = True; save(); print("saved", OUT, flush=True)
