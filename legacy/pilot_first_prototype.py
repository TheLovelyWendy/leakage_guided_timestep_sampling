"""Minimal TabDDPM pilot: per-timestep membership leakage + interval intervention.
Usage: python pilot.py [n_members] [train_steps]
"""
import sys, json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

torch.manual_seed(0); np.random.seed(0)
dev = "cuda"
N_MEM = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 15000
T = 1000

# ---------- data ----------
df = fetch_openml("adult", version=2, as_frame=True).frame.dropna()
num_cols = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
cat_cols = ["workclass", "education", "marital-status", "occupation", "relationship", "race", "sex", "native-country", "class"]
df = df.drop_duplicates().sample(frac=1, random_state=0).reset_index(drop=True)
mem, non, test = df[:N_MEM], df[N_MEM:2 * N_MEM], df[2 * N_MEM:2 * N_MEM + 5000]
qt = QuantileTransformer(output_distribution="normal", n_quantiles=min(1000, N_MEM), random_state=0).fit(mem[num_cols])
cats = [sorted(df[c].unique()) for c in cat_cols]
K = [len(c) for c in cats]
def enc(d):
    xn = torch.tensor(qt.transform(d[num_cols]), dtype=torch.float32)
    xc = torch.stack([torch.tensor(d[c].map({v: i for i, v in enumerate(cs)}).values) for c, cs in zip(cat_cols, cats)], 1).long()
    return xn.to(dev), xc.to(dev)
Xn_m, Xc_m = enc(mem); Xn_n, Xc_n = enc(non)
D_in = len(num_cols) + sum(K)

# ---------- diffusion ----------
betas = torch.linspace(1e-4, 0.02, T, device=dev)
alphas = 1 - betas; abar = torch.cumprod(alphas, 0)
log_snr = torch.log(abar / (1 - abar)).cpu().numpy()

class MLP(nn.Module):
    def __init__(s):
        super().__init__()
        s.temb = nn.Sequential(nn.Linear(128, 256), nn.SiLU(), nn.Linear(256, 256))
        s.net = nn.Sequential(nn.Linear(D_in + 256, 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, D_in))
    def forward(s, x, t):
        half = 64; f = torch.exp(-np.log(10000) * torch.arange(half, device=dev) / half)
        e = torch.cat([torch.sin(t[:, None] * f), torch.cos(t[:, None] * f)], 1)
        return s.net(torch.cat([x, s.temb(e)], 1))

def cat_logits_to_onehot(xc):
    return torch.cat([F.one_hot(xc[:, i], k).float() for i, k in enumerate(K)], 1)

def q_cat_probs(x0_onehot, t):
    """multinomial forward: alpha_bar*onehot + (1-alpha_bar)/K per column"""
    out, o = [], 0
    for k in K:
        ab = abar[t][:, None]
        out.append(ab * x0_onehot[:, o:o + k] + (1 - ab) / k); o += k
    return torch.cat(out, 1)

def losses(model, xn, xc, t):
    """returns per-sample numerical MSE and categorical CE at timestep t"""
    ab = abar[t][:, None]
    eps = torch.randn_like(xn)
    xn_t = ab.sqrt() * xn + (1 - ab).sqrt() * eps
    oh = cat_logits_to_onehot(xc)
    probs = q_cat_probs(oh, t)
    # sample x_t for categoricals
    xc_t, o = [], 0
    for k in K:
        xc_t.append(F.one_hot(torch.multinomial(probs[:, o:o + k], 1).squeeze(1), k).float()); o += k
    xc_t = torch.cat(xc_t, 1)
    out = model(torch.cat([xn_t, xc_t], 1), t.float())
    l_num = ((out[:, :len(num_cols)] - eps) ** 2).mean(1)
    l_cat, o = 0, 0
    for i, k in enumerate(K):
        l_cat = l_cat + F.cross_entropy(out[:, len(num_cols) + o:len(num_cols) + o + k], xc[:, i], reduction="none"); o += k
    return l_num, l_cat / len(K)

def train(weights, steps=STEPS, bs=256, tag=""):
    model = MLP().to(dev); opt = torch.optim.Adam(model.parameters(), 1e-3)
    p = torch.tensor(weights, device=dev, dtype=torch.float); p = p / p.sum()
    t0 = time.time()
    for s in range(steps):
        idx = torch.randint(0, N_MEM, (bs,), device=dev)
        t = torch.multinomial(p, bs, replacement=True)
        ln, lc = losses(model, Xn_m[idx], Xc_m[idx], t)
        loss = (ln + lc).mean(); opt.zero_grad(); loss.backward(); opt.step()
    print(f"  [{tag}] trained {steps} steps in {time.time()-t0:.0f}s, final loss {loss.item():.3f}")
    return model

@torch.no_grad()
def leakage_curve(model, ts, reps=8):
    """per-t AUC for numerical, categorical, joint signals; returns dict and raw feature mats"""
    model.eval(); res = {"t": [], "auc_num": [], "auc_cat": [], "auc_joint": []}
    feats_m, feats_n = [], []
    for t in ts:
        tt = torch.full((N_MEM,), t, device=dev, dtype=torch.long)
        lm_n = torch.stack([losses(model, Xn_m, Xc_m, tt)[0] for _ in range(reps)]).mean(0)
        lm_c = torch.stack([losses(model, Xn_m, Xc_m, tt)[1] for _ in range(reps)]).mean(0)
        ln_n = torch.stack([losses(model, Xn_n, Xc_n, tt)[0] for _ in range(reps)]).mean(0)
        ln_c = torch.stack([losses(model, Xn_n, Xc_n, tt)[1] for _ in range(reps)]).mean(0)
        y = np.r_[np.ones(N_MEM), np.zeros(N_MEM)]
        auc = lambda a, b: roc_auc_score(y, -np.r_[a.cpu(), b.cpu()])  # lower loss => member
        res["t"].append(t); res["auc_num"].append(auc(lm_n, ln_n)); res["auc_cat"].append(auc(lm_c, ln_c))
        res["auc_joint"].append(auc(lm_n + lm_c, ln_n + ln_c))
        feats_m.append(torch.stack([lm_n, lm_c], 1)); feats_n.append(torch.stack([ln_n, ln_c], 1))
    model.train()
    return res, torch.cat(feats_m, 1).cpu().numpy(), torch.cat(feats_n, 1).cpu().numpy()

def joint_attack_auc(fm, fn):
    """multi-timestep attack: logistic regression on per-t loss features, half for attacker training"""
    X = np.r_[fm, fn]; y = np.r_[np.ones(len(fm)), np.zeros(len(fn))]
    rng = np.random.RandomState(1); idx = rng.permutation(len(X)); h = len(X) // 2
    clf = LogisticRegression(max_iter=2000).fit(np.log(X[idx[:h]] + 1e-8), y[idx[:h]])
    return roc_auc_score(y[idx[h:]], clf.predict_proba(np.log(X[idx[h:]] + 1e-8))[:, 1])

@torch.no_grad()
def sample(model, n):
    model.eval()
    xn = torch.randn(n, len(num_cols), device=dev)
    xc = torch.cat([F.one_hot(torch.randint(0, k, (n,), device=dev), k).float() for k in K], 1)
    for t in reversed(range(T)):
        tt = torch.full((n,), t, device=dev, dtype=torch.long)
        out = model(torch.cat([xn, xc], 1), tt.float())
        eps = out[:, :len(num_cols)]
        a, ab = alphas[t], abar[t]
        mean = (xn - (1 - a) / (1 - ab).sqrt() * eps) / a.sqrt()
        xn = mean + (betas[t].sqrt() * torch.randn_like(xn) if t > 0 else 0)
        # categorical: predict x0 probs, sample x_{t-1} from posterior (simplified: resample x0-hat then re-noise)
        o, new = 0, []
        for i, k in enumerate(K):
            p0 = F.softmax(out[:, len(num_cols) + o:len(num_cols) + o + k], 1)
            if t > 0:
                abp = abar[t - 1]; p = abp * p0 + (1 - abp) / k
                new.append(F.one_hot(torch.multinomial(p, 1).squeeze(1), k).float())
            else:
                new.append(F.one_hot(p0.argmax(1), k).float())
            o += k
        xc = torch.cat(new, 1)
    model.train()
    xc_idx = []; o = 0
    for k in K: xc_idx.append(xc[:, o:o + k].argmax(1)); o += k
    return qt.inverse_transform(xn.cpu().numpy()), torch.stack(xc_idx, 1).cpu().numpy()

def tstr(model):
    """train GBDT on synthetic, test on real held-out; label = 'class' (last cat col)"""
    sn, sc = sample(model, N_MEM)
    Xs = np.c_[sn, sc[:, :-1]]; ys = sc[:, -1]
    tn, tc = enc(test); Xt = np.c_[qt.inverse_transform(tn.cpu().numpy()), tc[:, :-1].cpu().numpy()]; yt = tc[:, -1].cpu().numpy()
    if len(np.unique(ys)) < 2: return 0.5
    return roc_auc_score(yt, GradientBoostingClassifier().fit(Xs, ys).predict_proba(Xt)[:, 1])

# ---------- Phase 1 ----------
print(f"Adult: members={N_MEM}, non-members={N_MEM}, steps={STEPS}")
ts = [1, 5, 10, 20, 35, 50, 75, 100, 150, 200, 300, 400, 500, 650, 800, 999]
base = train(np.ones(T), tag="uniform")
curve, fm, fn = leakage_curve(base, ts)
print("\nPhase 1: per-timestep single-step attack AUC (0.5 = random)")
print(f"{'t':>5} {'logSNR':>7} {'num':>6} {'cat':>6} {'joint':>6}")
for i, t in enumerate(ts):
    print(f"{t:>5} {log_snr[t-1]:>7.2f} {curve['auc_num'][i]:>6.3f} {curve['auc_cat'][i]:>6.3f} {curve['auc_joint'][i]:>6.3f}")
print(f"multi-timestep joint attack AUC: {joint_attack_auc(fm, fn):.3f}")
print(f"TSTR (real test AUC, GBDT on synthetic): {tstr(base):.3f}")

# ---------- Phase 2 ----------
peak = ts[int(np.argmax(curve["auc_joint"]))]
hi_lo, hi_hi = max(1, peak // 2), min(T, peak * 2 + 20)
width = hi_hi - hi_lo
lo_lo = max(1, T - width - 50); lo_hi = T - 50
rng = np.random.RandomState(2); r0 = rng.randint(1, T - width); rand_rng = (r0, r0 + width)
print(f"\nPhase 2: peak t={peak}; high-leak interval [{hi_lo},{hi_hi}), low-leak [{lo_lo},{lo_hi}), random [{rand_rng[0]},{rand_rng[1]}); weight 0.1 inside")
def w(lo, hi):
    a = np.ones(T); a[lo:hi] = 0.1; return a
configs = {"uniform": np.ones(T), "down_high": w(hi_lo, hi_hi), "down_low": w(lo_lo, lo_hi), "down_rand": w(*rand_rng)}
print(f"{'method':>10} {'joint-attack':>12} {'best-single':>11} {'TSTR':>6}")
for name, wt in configs.items():
    m = base if name == "uniform" else train(wt, tag=name)
    c, fm2, fn2 = leakage_curve(m, ts)
    print(f"{name:>10} {joint_attack_auc(fm2, fn2):>12.3f} {max(c['auc_joint']):>11.3f} {tstr(m):>6.3f}  (single-step peak at t={ts[int(np.argmax(c['auc_joint']))]})")
