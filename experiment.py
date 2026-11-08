"""Full experiment: timestep-wise privacy analysis of TabDDPM.
Usage: python experiment.py <dataset: adult|default> <seed> [n_members] [train_steps]
Writes results/<dataset>_s<seed>.json
"""
import pandas as pd
import sys, json, time, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from scipy.stats import wasserstein_distance

DATASET = sys.argv[1]; SEED = int(sys.argv[2])
N_MEM = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
STEPS = int(sys.argv[4]) if len(sys.argv) > 4 else 15000
if DATASET not in ("adult", "default"): sys.exit(f"unknown dataset: {DATASET}")
T = 1000; dev = "cuda"; DOWN = 0.1
torch.manual_seed(SEED); np.random.seed(SEED)
os.makedirs("results", exist_ok=True)
OUT = f"results/{DATASET}_s{SEED}.json"
R = {"dataset": DATASET, "seed": SEED, "n_mem": N_MEM, "steps": STEPS}

# ---------- data ----------
if DATASET == "adult":
    df = fetch_openml("adult", version=2, as_frame=True).frame.dropna()
    num_cols = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
    cat_cols = ["workclass", "education", "marital-status", "occupation", "relationship", "race", "sex", "native-country", "class"]
else:
    try: df = fetch_openml(data_id=42477, as_frame=True).frame.dropna()
    except TypeError:  # some pandas/sklearn versions fail in the pandas ARFF parser on this file
        df = fetch_openml(data_id=42477, as_frame=True, parser="liac-arff").frame.dropna()
        for c in df.columns[:-1]: df[c] = df[c].astype("int64")  # match the pandas-parser dtypes
    cat_cols = ["x2", "x3", "x4"] + [f"x{i}" for i in range(6, 12)] + ["y"]
    num_cols = [c for c in df.columns if c not in cat_cols]
    for c in cat_cols: df[c] = df[c].astype(str)
LABEL = cat_cols[-1]
df = df.drop_duplicates().sample(frac=1, random_state=SEED).reset_index(drop=True)
mem, non, test = df[:N_MEM], df[N_MEM:2 * N_MEM], df[2 * N_MEM:2 * N_MEM + 5000]
qt = QuantileTransformer(output_distribution="normal", n_quantiles=min(1000, N_MEM), random_state=SEED).fit(mem[num_cols])
cats = [sorted(df[c].unique()) for c in cat_cols]; K = [len(c) for c in cats]
def enc(d):
    xn = torch.tensor(qt.transform(d[num_cols]), dtype=torch.float32)
    xc = torch.stack([torch.tensor(d[c].map({v: i for i, v in enumerate(cs)}).values) for c, cs in zip(cat_cols, cats)], 1).long()
    return xn.to(dev), xc.to(dev)
Xn_m, Xc_m = enc(mem); Xn_n, Xc_n = enc(non); Xn_t, Xc_t = enc(test)
NN = len(num_cols); D_in = NN + sum(K)
R["n_num"], R["n_cat"], R["K"] = NN, len(K), K

# ---------- diffusion ----------
betas = torch.linspace(1e-4, 0.02, T, device=dev); alphas = 1 - betas; abar = torch.cumprod(alphas, 0)
R["log_snr"] = torch.log(abar / (1 - abar)).cpu().tolist()

class MLP(nn.Module):
    def __init__(s):
        super().__init__()
        s.temb = nn.Sequential(nn.Linear(128, 256), nn.SiLU(), nn.Linear(256, 256))
        s.net = nn.Sequential(nn.Linear(D_in + 256, 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, D_in))
    def forward(s, x, t):
        f = torch.exp(-np.log(10000) * torch.arange(64, device=dev) / 64)
        e = torch.cat([torch.sin(t[:, None] * f), torch.cos(t[:, None] * f)], 1)
        return s.net(torch.cat([x, s.temb(e)], 1))

def onehot(xc): return torch.cat([F.one_hot(xc[:, i], k).float() for i, k in enumerate(K)], 1)

def losses(model, xn, xc, t):
    ab = abar[t][:, None]; eps = torch.randn_like(xn)
    xn_t = ab.sqrt() * xn + (1 - ab).sqrt() * eps
    oh = onehot(xc); xc_t, o = [], 0
    for k in K:
        p = ab * oh[:, o:o + k] + (1 - ab) / k
        xc_t.append(F.one_hot(torch.multinomial(p, 1).squeeze(1), k).float()); o += k
    out = model(torch.cat([xn_t, torch.cat(xc_t, 1)], 1), t.float())
    l_num = ((out[:, :NN] - eps) ** 2).mean(1)
    l_cat, o = 0, 0
    for i, k in enumerate(K):
        l_cat = l_cat + F.cross_entropy(out[:, NN + o:NN + o + k], xc[:, i], reduction="none"); o += k
    return l_num, l_cat / len(K)

def train(weights, steps=STEPS, bs=256, tag="", ckpts=()):
    torch.manual_seed(SEED)
    model = MLP().to(dev); opt = torch.optim.Adam(model.parameters(), 1e-3)
    p = torch.tensor(weights, device=dev, dtype=torch.float); p = p / p.sum()
    saved, t0 = {}, time.time()
    for s in range(1, steps + 1):
        idx = torch.randint(0, N_MEM, (bs,), device=dev); t = torch.multinomial(p, bs, replacement=True)
        ln, lc = losses(model, Xn_m[idx], Xc_m[idx], t)
        loss = (ln + lc).mean(); opt.zero_grad(); loss.backward(); opt.step()
        if s in ckpts: saved[s] = {k: v.clone() for k, v in model.state_dict().items()}
    print(f"  [{tag}] {steps} steps, {time.time()-t0:.0f}s, loss {loss.item():.3f}", flush=True)
    return model, saved

TS = [1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 50, 60, 75, 100, 125, 150, 200, 250, 300, 400, 500, 650, 800, 999]
Y = np.r_[np.ones(N_MEM), np.zeros(N_MEM)]
def auc(a, b): return roc_auc_score(Y, -np.r_[a, b])
def tpr_at(a, b, fpr_t=0.01):
    fpr, tpr, _ = roc_curve(Y, -np.r_[a, b]); return float(tpr[fpr <= fpr_t].max()) if (fpr <= fpr_t).any() else 0.0
def boot_ci(a, b, n=200):
    rng = np.random.RandomState(0); v = []
    for _ in range(n):
        i = rng.randint(0, N_MEM, N_MEM); j = rng.randint(0, N_MEM, N_MEM); v.append(auc(a[i], b[j]))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

@torch.no_grad()
def leakage_curve(model, reps=8, ci=False):
    model.eval(); res = {"t": TS, "num": [], "cat": [], "joint": [], "tpr1_joint": [], "ci_joint": [],
                         "mean_loss_mem": [], "mean_loss_non": []}
    fm, fn = [], []
    for t in TS:
        tt = torch.full((N_MEM,), t, device=dev, dtype=torch.long)
        def avg(xn, xc):
            r = [losses(model, xn, xc, tt) for _ in range(reps)]
            return torch.stack([a for a, _ in r]).mean(0).cpu().numpy(), torch.stack([b for _, b in r]).mean(0).cpu().numpy()
        mn, mc = avg(Xn_m, Xc_m); nn_, nc = avg(Xn_n, Xc_n)
        res["num"].append(auc(mn, nn_)); res["cat"].append(auc(mc, nc)); res["joint"].append(auc(mn + mc, nn_ + nc))
        res["tpr1_joint"].append(tpr_at(mn + mc, nn_ + nc))
        res["ci_joint"].append(boot_ci(mn + mc, nn_ + nc) if ci else None)
        res["mean_loss_mem"].append([float(mn.mean()), float(mc.mean())]); res["mean_loss_non"].append([float(nn_.mean()), float(nc.mean())])
        fm.append(np.c_[mn, mc]); fn.append(np.c_[nn_, nc])
    model.train()
    return res, np.concatenate(fm, 1), np.concatenate(fn, 1)

ATTACK_EXCLUDE = None  # member indices kept out of the attack test half (rows that steered training)

def joint_attack(fm, fn):
    """Multi-timestep attack (after [39]): logistic regression on log per-t losses; attacker gets half of members/non-members."""
    X = np.log(np.r_[fm, fn] + 1e-8); rng = np.random.RandomState(1)
    im = rng.permutation(N_MEM); h = N_MEM // 2
    tr = np.r_[im[:h], N_MEM + im[:h]]; te = np.r_[im[h:], N_MEM + im[h:]]
    if ATTACK_EXCLUDE is not None: te = te[~np.isin(te, ATTACK_EXCLUDE)]
    clf = LogisticRegression(max_iter=3000, C=1.0).fit(X[tr], Y[tr]); s = clf.predict_proba(X[te])[:, 1]
    fpr, tpr, _ = roc_curve(Y[te], s)
    return {"auc": float(roc_auc_score(Y[te], s)), "tpr1": float(tpr[fpr <= 0.01].max())}

@torch.no_grad()
def sample(model, n):
    model.eval(); xn = torch.randn(n, NN, device=dev)
    xc = torch.cat([F.one_hot(torch.randint(0, k, (n,), device=dev), k).float() for k in K], 1)
    for t in reversed(range(T)):
        tt = torch.full((n,), t, device=dev, dtype=torch.long); out = model(torch.cat([xn, xc], 1), tt.float())
        a, ab = alphas[t], abar[t]
        xn = (xn - (1 - a) / (1 - ab).sqrt() * out[:, :NN]) / a.sqrt() + (betas[t].sqrt() * torch.randn_like(xn) if t > 0 else 0)
        o, new = 0, []
        for k in K:
            p0 = F.softmax(out[:, NN + o:NN + o + k], 1)
            if t > 0:  # exact multinomial posterior q(x_{t-1} | x_t, x0 = p0), as in TabDDPM
                post = (a * xc[:, o:o + k] + (1 - a) / k) * (abar[t - 1] * p0 + (1 - abar[t - 1]) / k)
                new.append(F.one_hot(torch.multinomial(post / post.sum(1, keepdim=True), 1).squeeze(1), k).float())
            else: new.append(F.one_hot(p0.argmax(1), k).float())
            o += k
        xc = torch.cat(new, 1)
    model.train(); idx, o = [], 0
    for k in K: idx.append(xc[:, o:o + k].argmax(1)); o += k
    return qt.inverse_transform(xn.cpu().numpy()), torch.stack(idx, 1).cpu().numpy()

def quality(model):
    sn, sc = sample(model, N_MEM)
    Xs = np.c_[sn, sc[:, :-1]]; ys = sc[:, -1]
    Xt = np.c_[test[num_cols].values.astype(float), Xc_t[:, :-1].cpu().numpy()]; yt = Xc_t[:, -1].cpu().numpy()
    tstr = roc_auc_score(yt, GradientBoostingClassifier(random_state=0).fit(Xs, ys).predict_proba(Xt)[:, 1]) if len(np.unique(ys)) > 1 else 0.5
    rn = mem[num_cols].values.astype(float); rc = Xc_m.cpu().numpy()
    wd = np.mean([wasserstein_distance(sn[:, i], rn[:, i]) / (rn[:, i].std() + 1e-8) for i in range(NN)])
    tv = np.mean([0.5 * np.abs(np.bincount(sc[:, i], minlength=k) / N_MEM - np.bincount(rc[:, i], minlength=k) / N_MEM).sum() for i, k in enumerate(K)])
    rn_t = test[num_cols].values.astype(float); rc_t = Xc_t.cpu().numpy()  # same errors against independent test rows
    wd_t = np.mean([wasserstein_distance(sn[:, i], rn_t[:, i]) / (rn_t[:, i].std() + 1e-8) for i in range(NN)])
    tv_t = np.mean([0.5 * np.abs(np.bincount(sc[:, i], minlength=k) / N_MEM - np.bincount(rc_t[:, i], minlength=k) / len(rc_t)).sum() for i, k in enumerate(K)])
    return {"tstr": float(tstr), "wd_num": float(wd), "tv_cat": float(tv), "wd_test": float(wd_t), "tv_test": float(tv_t)}

def evaluate(model, tag, ci=False):
    c, fm, fn = leakage_curve(model, ci=ci); ja = joint_attack(fm, fn); q = quality(model)
    print(f"  {tag:>12}: joint-attack {ja['auc']:.3f} tpr1 {ja['tpr1']:.3f} | best single {max(c['joint']):.3f} @t={TS[int(np.argmax(c['joint']))]} "
          f"num {max(c['num']):.3f} cat {max(c['cat']):.3f} | TSTR {q['tstr']:.3f} WD {q['wd_num']:.3f} TV {q['tv_cat']:.3f}", flush=True)
    return {"curve": c, "joint_attack": ja, "quality": q}

def check_config(path, n_mem=None, steps=None):
    """Stop if a stored result at path was made with another training-set size or length."""
    if os.path.exists(path):
        r = json.load(open(path)); want = (n_mem or N_MEM, steps or STEPS)
        if (r.get("n_mem"), r.get("steps")) != want: sys.exit(f"{path} has config {(r.get('n_mem'), r.get('steps'))}, expected {want}")

if __name__ == "__main__":
    check_config(OUT)
    # ---------- Phase 1: baseline + early-stopping checkpoints ----------

    print(f"== {DATASET} seed {SEED}: members={N_MEM}, steps={STEPS}", flush=True)
    CK = [STEPS // 5 * i for i in range(1, 5)]
    base, ckpts = train(np.ones(T), tag="uniform", ckpts=CK)
    R["uniform"] = evaluate(base, "uniform", ci=True)
    R["early_stop"] = {}
    for s, sd in ckpts.items():
        m = MLP().to(dev); m.load_state_dict(sd); R["early_stop"][s] = evaluate(m, f"early@{s}")

    # ---------- Phase 2: interval interventions (dev rule: peak from the uniform curve of THIS seed) ----------
    c = R["uniform"]["curve"]
    pj, pn, pc = TS[int(np.argmax(c["joint"]))], TS[int(np.argmax(c["num"]))], TS[int(np.argmax(c["cat"]))]
    def around(p): return max(1, p // 2), min(T - 1, p * 2 + 20)
    hi = around(pj); width = hi[1] - hi[0]
    lo = (T - 50 - width, T - 50)
    rng = np.random.RandomState(SEED + 100)
    if not any(r + width <= hi[0] or r >= hi[1] for r in range(1, T - width)): sys.exit(f"no random interval of width {width} avoids {hi}")
    while True:  # random interval of same width, disjoint from the high-leak interval
        r0 = rng.randint(1, T - width); rnd = (r0, r0 + width)
        if rnd[1] <= hi[0] or rnd[0] >= hi[1]: break
    numI, catI = around(pn), around(pc)
    R["intervals"] = {"peak_joint": pj, "peak_num": pn, "peak_cat": pc, "high": hi, "low": lo, "random": rnd, "num_peak": numI, "cat_peak": catI}
    print(f"  intervals: high {hi} low {lo} random {rnd} num-peak {numI} cat-peak {catI}", flush=True)
    def w(lo_, hi_): a = np.ones(T); a[lo_:hi_] = DOWN; return a
    ushape = np.exp(3.0 * np.abs(np.arange(T) / T - 0.5) * 2)  # symmetric exponential, more mass at both ends [11]
    configs = {"down_high": w(*hi), "down_low": w(*lo), "down_rand": w(*rnd), "ushape": ushape,
               "down_numpeak": w(*numI), "down_catpeak": w(*catI)}
    R["methods"] = {}
    for name, wt in configs.items():
        m, _ = train(wt, tag=name); R["methods"][name] = evaluate(m, name)
        json.dump(R, open(OUT, "w"))
    json.dump(R, open(OUT, "w")); print("saved", OUT, flush=True)
