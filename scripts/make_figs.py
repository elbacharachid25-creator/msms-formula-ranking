import glob, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
GREY, BLUE, DARK = "#9a9a9a", "#1f63c6", "#222222"
GREY_L, BLUE_L = "#d4d4d4", "#a9c1e8"

# ---------- Figure 2: top-1 by heteroatom (from results_elements_ranking_*.csv, seeds 0-4)
rows = []
for f in glob.glob("results/results_elements_ranking_*_seed[0-4].csv"):
    sp = "molecule" if "molecule" in f else "scaffold"
    t = pd.read_csv(f); t["split"] = sp; rows.append(t)
d = pd.concat(rows)
m = d.groupby(["split", "element"])[["top1_R_chem", "top1_R_full", "n_spectra"]].mean().reset_index()
mol = m[m.split == "molecule"].copy(); mol["gain"] = mol.top1_R_full - mol.top1_R_chem
order = list(mol.sort_values("gain", ascending=False).element)
rare = {"Br", "I"}
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
for ax, sp, title in zip(axes, ["molecule", "scaffold"], ["(a) Molecule-level splits", "(b) Scaffold-level splits"]):
    s = m[m.split == sp].set_index("element").loc[order]
    y = np.arange(len(order))[::-1]
    for yi, (el, r) in zip(y, s.iterrows()):
        g, b = (GREY_L, BLUE_L) if el in rare else (GREY, BLUE)
        ax.plot([r.top1_R_chem * 100, r.top1_R_full * 100], [yi, yi], color=g, lw=1.5, zorder=1)
        ax.scatter(r.top1_R_chem * 100, yi, s=28, color=g, zorder=2)
        ax.scatter(r.top1_R_full * 100, yi, s=36, color=b, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([f"{e}*" if e in rare else e for e in order])
    ax.set_xlim(-2, 100); ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Top-1 accuracy (%)"); ax.set_title(title, loc="left", fontsize=9)
    ax.grid(axis="x", color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
    for sd in ["top", "right"]: ax.spines[sd].set_visible(False)
axes[0].scatter([], [], color=GREY, s=28, label="R_chem (candidate chemistry)")
axes[0].scatter([], [], color=BLUE, s=36, label="R_full (with MS/MS spectrum)")
fig.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
fig.text(0.01, 0.005, "* Br and I: fewer than 35 test spectra per split.", fontsize=7.5, color="#555555")
fig.tight_layout(rect=(0, 0.03, 1, 0.94))
for ext in ["pdf", "eps"]: fig.savefig(f"figures/Figure_2.{ext}")
fig.savefig("figures/Figure_2.png", dpi=600)
print(m.round(3).to_string())

# ---------- Figure 1: workflow
fig, ax = plt.subplots(figsize=(7.2, 4.2)); ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")
def box(x, y, w, h, title, body, fc="#f4f6f9", ec="#7d8794"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top", fontsize=8.5, weight="bold", color=DARK)
    ax.text(x + w / 2, y + h - 6.0, body, ha="center", va="top", fontsize=6.8, color="#333333", linespacing=1.35)
def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1))
# top row
box(0.5, 33, 23, 25, "1. Curation", "MassBank via MoNA\n72,439 records\nMS2, [M+H]+, ≤1000 Da\n±10 ppm precursor check\n27,059 spectra\n3,553 compounds")
box(26, 33, 23, 25, "2. Partitioning", "70/15/15 by group\nInChIKey (molecule)\nor Murcko scaffold\n5 seeds per scheme\nno shared compounds")
box(51.5, 33, 23, 25, "3. Candidates", "3 ppm simulated error\nall formulas ≤10 ppm\ninteger RDBE ≥ 0\nGolden Rules ratios\nTOP_K chosen on val.")
box(77, 33, 22.5, 25, "4. Features", "Candidate chemistry:\nppm error, RDBE,\nratios, atom counts\nSpectrum: heteroatom\npresence, losses")
for x in (24.2, 49.7, 75.2): arrow(x, 45.5, x + 1.6, 45.5)
# bottom row
box(6, 3, 27, 23, "5. Rankers", "Gradient boosting\n(candidate = true formula?)\nMass error only\nR_chem: chemistry\nR_full: + spectrum", fc="#eaf1fb", ec="#1f63c6")
box(37, 3, 27, 23, "6. Model selection", "Hyperparameters\nchosen on validation\nrefit on train + val\nablations reuse\nR_full settings")
box(68, 3, 31, 23, "7. Single test evaluation", "Top-1/3/5, per compound\nknown vs new formulas\nbootstrap 95% CI (2,000)\nper heteroatom\nmean ± SD over 5 seeds")
arrow(88, 32.3, 21, 27)
for x in (33.8, 64.8): arrow(x, 14.5, x + 2.4, 14.5)
for ext in ["pdf", "eps"]: fig.savefig(f"figures/Figure_1.{ext}", bbox_inches="tight")
fig.savefig("figures/Figure_1.png", dpi=600, bbox_inches="tight")
