"""Publication figures for the report (vector PDF), drawn from results6/*.json.
Style follows a pgfplots look: gray frame, light dashed grid, Times text,
the proposed method in orange with filled circles, baselines in gray/blue/purple.
Usage: python plot_figs.py [outdir]   (default figures/pub)"""
import json, glob, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

OUT = sys.argv[1] if len(sys.argv) > 1 else "figures/pub"
os.makedirs(OUT, exist_ok=True)

def rgb(*c): return tuple(v / 255 for v in c)
ORANGE = rgb(204, 128, 82)
GRAY = rgb(128, 128, 128)
NAVY = rgb(64, 86, 124)
STEEL = rgb(88, 126, 168)
PURPLE = rgb(118, 88, 138)
PINK = rgb(186, 104, 138)
FRAME = rgb(128, 128, 128)
GRID = rgb(224, 224, 224)
INK = rgb(38, 38, 38)
SHADE = rgb(242, 222, 208)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 6.8, "axes.edgecolor": FRAME, "axes.linewidth": 0.5, "axes.labelcolor": INK,
    "xtick.color": FRAME, "ytick.color": FRAME, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 0, "ytick.minor.size": 0,
    "axes.grid": True, "grid.color": GRID, "grid.linestyle": (0, (3, 3)), "grid.linewidth": 0.4,
    "legend.frameon": True, "legend.fancybox": False, "legend.edgecolor": rgb(153, 153, 153),
    "legend.framealpha": 1.0, "legend.borderpad": 0.4, "legend.handlelength": 2.2, "legend.labelspacing": 0.25,
    "lines.linewidth": 1.0, "lines.markersize": 3.6, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
})
if hasattr(plt.rcParams, "keys") and "legend.linewidth" in plt.rcParams: plt.rcParams["legend.linewidth"] = 0.4

# line styles: (color, linestyle, marker, filled, width)
ST = {
    "prop": dict(color=ORANGE, ls="-", marker="o", mfc=ORANGE, lw=1.5, ms=4.0),
    "gray": dict(color=GRAY, ls="-", marker="s", mfc=GRAY, lw=1.0),
    "navy": dict(color=NAVY, ls=(0, (1, 1.2)), marker="D", mfc=NAVY, lw=1.0, ms=3.2),
    "steel": dict(color=STEEL, ls=(0, (4, 2)), marker="s", mfc="white", lw=1.0),
    "purple": dict(color=PURPLE, ls=(0, (5, 1.5, 1, 1.5)), marker="p", mfc="white", lw=1.0, ms=4.0),
    "pink": dict(color=PINK, ls=(0, (5, 1.5, 1, 1.5)), marker="^", mfc="white", lw=1.0),
}
def line(ax, x, y, st, label=None, **kw):
    s = dict(ST[st]); s.update(kw)
    return ax.plot(x, y, color=s["color"], ls=s["ls"], lw=s["lw"], marker=s["marker"], ms=s.get("ms", 3.6),
                   mfc=s["mfc"], mec=s["color"], mew=0.7, label=label)[0]
def legend(ax, **kw):
    lg = ax.legend(**kw); lg.get_frame().set_linewidth(0.4); return lg
def tlog(ax):
    ax.set_xscale("log"); ax.set_xlim(0.8, 1250)
    ax.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000])); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["$1$", "$10$", "$100$", "$1000$"])
def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); plt.close(fig); print("wrote", name)

G = {}
for f in sorted(glob.glob("results6/*_s*.json")):
    r = json.load(open(f))
    if r.get("complete"): G.setdefault((r["dataset"], r["n_mem"], r["steps"]), []).append(r)
def ck(r, name, s=None): return r["runs"][name]["ckpt"][str(s if s is not None else r["steps"])]

beta = np.linspace(1e-4, 0.02, 1000); abar = np.cumprod(1 - beta)
def logsnr(t): return np.log(abar[t - 1] / (1 - abar[t - 1]))

W1, H1 = 2.64, 1.5  # one subfigure (about half the text width)

for ds in ("adult", "default"):
    rs = G[(ds, 2000, 15000)]
    T = np.array(rs[0]["runs"]["uniform"]["ckpt"]["15000"]["curve"]["t"])
    cur = [ck(r, "uniform")["curve"] for r in rs]

    # Fig 1: single-step leakage of each column type
    fig, ax = plt.subplots(figsize=(W1, H1))
    for key, st, lab in (("num", "steel", "numerical"), ("cat", "purple", "categorical"), ("joint", "prop", "joint")):
        Y = np.array([c[key] for c in cur]); y, e = Y.mean(0), Y.std(0)
        s = ST[st]; ax.fill_between(T, y - e, y + e, color=s["color"], alpha=0.15, lw=0)
        line(ax, T, y, st, lab, ms=3.0 if st != "prop" else 3.4)
    ax.axhline(0.5, color=GRAY, lw=0.6, ls=(0, (1, 1.5)))
    tlog(ax); ax.set_xlabel("timestep $t$"); ax.set_ylabel("single-step attack AUC")
    ax.set_ylim(0.47, 0.82 if ds == "default" else 0.77)
    legend(ax, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, borderaxespad=0)
    save(fig, f"{ds}_fig1_leakage_curves.pdf")

    # Fig 2: re-audit after each intervention (seed 0)
    r0 = rs[0]; hi = r0["intervals"]["high"]
    fig, ax = plt.subplots(figsize=(W1, H1))
    ax.axvspan(hi[0], hi[1], color=SHADE, lw=0, zorder=0)
    for nm, st, lab in (("uniform", "gray", "uniform"), ("down_low", "steel", r"low-leak $\times0.1$"),
                        ("down_rand", "navy", r"random $\times0.1$"), ("ushape", "pink", "U-shaped"),
                        ("down_high", "prop", r"high-leak $\times0.1$")):
        line(ax, T, ck(r0, nm)["curve"]["joint"], st, lab, ms=3.0 if st != "prop" else 3.4)
    ax.axhline(0.5, color=GRAY, lw=0.6, ls=(0, (1, 1.5)))
    tlog(ax); ax.set_xlabel("timestep $t$"); ax.set_ylabel("single-step joint AUC")
    h, l = ax.get_legend_handles_labels(); o = [4, 0, 1, 2, 3]
    legend(ax, handles=[h[i] for i in o], labels=[l[i] for i in o], loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, borderaxespad=0, columnspacing=1.0)
    save(fig, f"{ds}_fig3_reaudit.pdf")

    # Fig 3: exponential tilt vs early stopping, AUC against TSTR
    fig, ax = plt.subplots(figsize=(W1, H1))
    CK = [3000, 6000, 9000, 12000, 15000]
    ux = [np.mean([ck(r, "uniform", s)["quality"]["tstr"] for r in rs]) for s in CK]
    uy = [np.mean([ck(r, "uniform", s)["joint_attack"]["auc"] for r in rs]) for s in CK]
    line(ax, ux, uy, "gray", "uniform, early stop", ls=(0, (4, 2)))
    for s, x, y in zip(CK, ux, uy):
        ax.annotate(f"{s // 1000}k", (x, y), textcoords="offset points", xytext=(3, 2), fontsize=6, color=GRAY)
    px = [ux[-1]] + [np.mean([ck(r, f"tilt_l{l}")["quality"]["tstr"] for r in rs]) for l in (1, 2, 4, 8)]
    py = [uy[-1]] + [np.mean([ck(r, f"tilt_l{l}")["joint_attack"]["auc"] for r in rs]) for l in (1, 2, 4, 8)]
    line(ax, px, py, "prop", r"tilt, $\lambda=0$ to $8$")
    for l, x, y in zip((0, 1, 2, 4, 8), px, py):
        if l: ax.annotate(fr"$\lambda={l}$", (x, y), textcoords="offset points", xytext=(-26, -3) if (ds == "adult" and l == 2) else (4, -3), fontsize=6.5, color=ORANGE)
    ax.set_xlabel(r"TSTR AUC $\uparrow$"); ax.set_ylabel(r"joint attack AUC $\downarrow$")
    ax.margins(x=0.14, y=0.10)
    legend(ax, loc="upper left" if ds == "adult" else "lower left")
    save(fig, f"{ds}_fig5_tilt.pdf")

    # Fig 4: offline vs final online leakage curve (seed 0)
    fig, ax = plt.subplots(figsize=(W1, H1)); t = np.arange(1, 1001)
    ax.plot(t, r0["g"]["joint"], color=ORANGE, lw=1.6, label="offline")
    ax.plot(t, r0["g_online"]["online_l4"], color=STEEL, lw=1.1, ls=(0, (4, 2)), label=r"online, $\lambda=4$")
    ax.plot(t, r0["g_online"]["online_l8"], color=PURPLE, lw=1.1, ls=(0, (5, 1.5, 1, 1.5)), label=r"online, $\lambda=8$")
    tlog(ax); ax.set_xlabel("timestep $t$"); ax.set_ylabel("leakage curve $g(t)$"); ax.set_ylim(-0.03, 1.08)
    legend(ax, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, borderaxespad=0)
    save(fig, f"{ds}_fig8_online_g.pdf")

    # Fig 5: robustness, one panel per setting
    sets = [(1000, 15000), (2000, 30000), (4000, 15000)]
    fig, axes = plt.subplots(1, 3, figsize=(5.6, 1.85))
    for i, (ax, (n, k)) in enumerate(zip(axes, sets)):
        rr = G[(ds, n, k)]; CKr = sorted(int(x) for x in rr[0]["runs"]["uniform"]["ckpt"])
        f = lambda nm, s=None: (np.mean([ck(r, nm, s)["quality"]["tstr"] for r in rr]), np.mean([ck(r, nm, s)["joint_attack"]["auc"] for r in rr]))
        P = [f("uniform", s) for s in CKr]
        line(ax, [p[0] for p in P], [p[1] for p in P], "gray", "uniform, early stop", ls=(0, (4, 2)), ms=3.0)
        for nm, st, lab in (("hard_high", "steel", r"interval $\times0.1$"), ("tilt_l4", "purple", r"tilt $\lambda=4$"), ("tilt_l8", "prop", r"tilt $\lambda=8$")):
            x, y = f(nm); s = ST[st]
            ax.plot(x, y, marker=s["marker"], ms=5.0, color=s["color"], mfc=s["mfc"], mec=s["color"], mew=0.9, ls="none", label=lab)
        ax.set_title(f"$n={n}$" if k == 15000 else "30k steps", fontsize=8, color=INK, pad=3)
        ax.set_xlabel("TSTR AUC"); ax.locator_params(axis="x", nbins=4); ax.margins(0.12)
        if i == 0: ax.set_ylabel("joint attack AUC")
    h, l = axes[0].get_legend_handles_labels()
    lg = fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0)); lg.get_frame().set_linewidth(0.4)
    fig.tight_layout(w_pad=0.8)
    save(fig, f"{ds}_fig10_robustness.pdf")
