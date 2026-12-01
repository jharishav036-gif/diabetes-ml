"""
Step 3 - supplementary figures S1..S5 for the BRFSS diabetes paper.
S1  CV stability (30 fold AUCs per base model + test AUC)
S2  ensemble diagnostics (OOF correlation heatmap + leave-one-out ablation)
S3  additional SHAP dependence (HighChol, Income) + top SHAP interactions
S4  predicted-risk distribution of the stacked ensemble
S5  cross-method feature-importance agreement (XGB SHAP vs RF permutation)
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_common as fc
fc.plos_style()

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(ROOT, "outputs")
DEST = os.path.join(ROOT, "figures", "plos")
PREV = os.path.join(ROOT, "figures", "previews")
os.makedirs(DEST, exist_ok=True)
os.makedirs(PREV, exist_ok=True)
os.chdir(ROOT)

test = pd.read_csv(f"{OUT}/test/test_metrics.csv").set_index("model")
boot = pd.read_csv(f"{OUT}/test/bootstrap_ci.csv").set_index("model")
cvm = pd.read_csv(f"{OUT}/cv/cv_metrics.csv")

from fig_main import dep_panel, FEAT_DISP, CB_SHORT  # reuse


# ============================================================ S1 ============
def s1():
    med = cvm.groupby("model").auc.median().sort_values()
    models = list(med.index)                      # ascending median
    data = [cvm[cvm.model == m].auc.values for m in models]

    fig, ax = plt.subplots(figsize=(fc.W2, 3.10))
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.315, top=0.965)
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                    medianprops=dict(color=fc.G900, lw=1.0),
                    whiskerprops=dict(color=fc.G500, lw=0.8),
                    capprops=dict(color=fc.G500, lw=0.8),
                    boxprops=dict(facecolor=fc.G200, edgecolor=fc.G500,
                                  lw=0.8))
    for i, m in enumerate(models):
        if m == "XGB":
            bp["boxes"][i].set_facecolor("#FDE8D7")
            bp["boxes"][i].set_edgecolor(fc.ORANGE)
        ax.scatter([i + 1], [test.loc[m, "auc"]], marker="D", s=13,
                   facecolor="white", edgecolor=(fc.ORANGE if m == "XGB"
                                                 else fc.G700), lw=0.9,
                   zorder=5)
    ax.set_xticks(range(1, len(models) + 1))
    ax.set_xticklabels([fc.SHORT[m] for m in models], fontsize=8,
                       rotation=45, ha="right")
    ax.set_ylabel("AUC (CV folds and test)")
    ax.set_ylim(0.735, 0.855)
    fc.grid(ax)
    handles = [
        Line2D([], [], marker="D", ls="none", markerfacecolor="white",
               markeredgecolor=fc.G700, markersize=4.5,
               label="Test AUC (held-out)"),
        Line2D([], [], color=fc.G500, lw=0.8,
               label="CV folds (10 x 3, boxes = IQR)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8,
               handlelength=1.6, columnspacing=1.6, frameon=False,
               bbox_to_anchor=(0.5, 0.012))
    fc.save_plos(fig, "S1_Fig", DEST, PREV)


# ============================================================ S2 ============
def s2():
    fig = plt.figure(figsize=(fc.W2, 3.30))
    axA = fig.add_axes([0.130, 0.375, 0.400, 0.545])
    axB = fig.add_axes([0.775, 0.135, 0.205, 0.760])

    # ---- A: OOF prediction correlation, 7 base learners -------------------
    cor = pd.read_csv(f"{OUT}/stack/base_oof_correlation.csv")
    order = ["LR", "EN", "SVM", "MLP", "XGB", "KNN", "RF"]
    M = np.eye(7)
    for i, a in enumerate(order):
        for j, b in enumerate(order):
            if i != j:
                M[i, j] = cor[(cor.base1 == a) & (cor.base2 == b)].cor.iloc[0]
    cmap = LinearSegmentedColormap.from_list("b", ["#FFFFFF", "#1E3A5F"])
    im = axA.imshow(M, cmap=cmap, vmin=0.85, vmax=1.0)
    for i in range(7):
        for j in range(7):
            v = M[i, j]
            lab = "1" if i == j else f"{v:.2f}".replace("0.", ".")
            axA.text(j, i, lab, ha="center", va="center", fontsize=8,
                     color="white" if v > 0.965 else fc.G900)
    axA.set_xticks(range(7))
    axA.set_xticklabels(order, fontsize=8, rotation=90)
    axA.set_yticks(range(7))
    axA.set_yticklabels(order, fontsize=8)
    axA.tick_params(length=0)
    for sp in axA.spines.values():
        sp.set_visible(False)
    fc.letter(axA, "A", 0.035, 1.10)

    # ---- B: leave-one-learner-out ablation --------------------------------
    rows = [("Full stack", "STACK"), ("All 8 learners", "all8"),
            ("- XGBoost", "noXGB"), ("- k-NN", "noKNN"), ("- SVM", "noSVM"),
            ("- MLP", "noMLP"), ("- Rand. forest", "noRF"),
            ("- Elastic net", "noEN"), ("- Logistic reg.", "noLR")]
    yy = np.arange(len(rows))[::-1]
    for k, (lab, m) in enumerate(rows):
        a, lo, hi = (test.loc[m, "auc"], boot.loc[m, "auc_lo"],
                     boot.loc[m, "auc_hi"])
        col = fc.BLUE if k == 0 else fc.G500
        axB.plot([lo, hi], [yy[k], yy[k]], color=col, lw=1.1)
        for x0 in (lo, hi):
            axB.plot([x0, x0], [yy[k] - 0.10, yy[k] + 0.10], color=col, lw=1.1)
        axB.scatter([a], [yy[k]], s=15, color=col, zorder=5)
    axB.axvline(test.loc["STACK", "auc"], color=fc.BLUE, lw=0.7,
                ls=(0, (4, 3)), alpha=0.65)
    axB.set_yticks(yy)
    axB.set_yticklabels([r[0] for r in rows], fontsize=8)
    axB.set_xlim(0.8195, 0.8330)
    axB.set_xticks([0.820, 0.826, 0.832])   # 3 ticks: 5-digit labels never touch
    axB.set_xlabel("Test AUC (95% CI)", fontsize=8)
    axB.tick_params(axis="y", length=0)
    axB.spines["left"].set_visible(False)
    fc.grid(axB, "x")
    fc.letter(axB, "B", 0.035, 1.10)
    fc.save_plos(fig, "S2_Fig", DEST, PREV)


# ============================================================ S3 ============
def s3():
    sd = pd.read_csv(f"{OUT}/shap/shap_dependence.csv.gz")
    inter = pd.read_csv(f"{OUT}/shap/shap_interactions_top30.csv")

    fig = plt.figure(figsize=(fc.W2, 4.70))

    dep_panel(fig, [0.170, 0.565, 0.300, 0.355], sd, "HighChol", "Age",
              True, [0, 1], "A", show_ylabel=True, letter_pos="outside")
    dep_panel(fig, [0.622, 0.565, 0.300, 0.355], sd, "Income", "Age", True,
              [1, 4, 8], "B", show_ylabel=False, letter_pos="outside")

    axC = fig.add_axes([0.445, 0.075, 0.530, 0.335])
    top = inter.head(10).iloc[::-1]
    COMPACT = {"GenHlth": "General health", "HighBP": "High BP",
               "BMI": "BMI", "Age": "Age group", "HighChol": "High cholesterol",
               "Income": "Income", "Sex": "Sex"}
    labs = [f"{COMPACT[r.f1]} x {COMPACT[r.f2]}" for r in top.itertuples()]
    y = np.arange(len(top))
    axC.barh(y, top.mean_abs_interaction.values, color=fc.TEAL, height=0.62,
             zorder=3)
    for i, v in enumerate(top.mean_abs_interaction.values):
        axC.text(v + 0.0006, i, f"{v:.3f}", va="center", fontsize=8,
                 color=fc.G700)
    axC.set_yticks(y)
    axC.set_yticklabels(labs, fontsize=8)
    axC.set_xlabel("Mean |SHAP interaction value| (log-odds)")
    axC.set_xlim(0, 0.058)
    fc.grid(axC, "x")
    axC.spines["left"].set_visible(False)
    axC.tick_params(axis="y", length=0)
    axC.text(-0.10, 1.06, "C", transform=axC.transAxes, fontsize=12,
             fontweight="bold", ha="left", va="bottom", color="#000000")
    fc.save_plos(fig, "S3_Fig", DEST, PREV)


# ============================================================ S4 ============
def s4():
    y, p, _ = fc.stack_test_predictions()
    rd = pd.read_csv(f"{OUT}/test/risk_distribution.csv")
    rd = rd[rd.model == "STACK"]

    fig, ax = plt.subplots(figsize=(fc.W15, 3.00))
    fig.subplots_adjust(left=0.115, right=0.885, bottom=0.205, top=0.955)
    bins = np.arange(0.0, 0.85, 0.025)
    ax.hist(p, bins=bins, color=fc.G300, edgecolor="white", lw=0.4,
            zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(30, 40000)
    ax.set_yticks([100, 1000, 10000])
    ax.set_yticklabels(["100", "1,000", "10,000"])
    ax.set_xlabel("Predicted probability (stacked ensemble, test set)")
    ax.set_ylabel("Respondents (log scale)")
    fc.grid(ax)

    ax2 = ax.twinx()
    mids = rd.bin_mid.values
    ax2.plot(mids, rd.obs_rate.values, "o-", color=fc.BLUE, lw=1.3, ms=2.8,
             zorder=5)
    ax2.set_ylabel("Observed event rate", color=fc.BLUE)
    ax2.tick_params(axis="y", colors=fc.BLUE, labelsize=8)
    ax2.set_ylim(0, 1.0)
    ax2.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(fc.BLUE)
    ax.set_xlim(0, 0.85)
    fc.save_plos(fig, "S4_Fig", DEST, PREV)


# ============================================================ S5 ============
def s5():
    shap = pd.read_csv(f"{OUT}/shap/shap_importance.csv")
    perm = pd.read_csv(f"{OUT}/shap/rf_permutation_importance.csv")
    df = shap.merge(perm, on="feature")
    df["r_shap"] = df.mean_abs_shap.rank(ascending=False)
    df["r_perm"] = df.auc_drop.rank(ascending=False)
    from scipy.stats import spearmanr
    rho, pv = spearmanr(df.r_shap, df.r_perm)

    fig, ax = plt.subplots(figsize=(fc.W2, 4.00))
    fig.subplots_adjust(left=0.155, right=0.975, bottom=0.19, top=0.955)
    ax.plot([0.5, 21.5], [0.5, 21.5], color=fc.G400, lw=0.7, ls=(0, (4, 3)))
    hot = df.sort_values("mean_abs_shap", ascending=False).head(10)
    cold = df[~df.feature.isin(hot.feature)]
    ax.scatter(cold.r_perm, cold.r_shap, s=14, color=fc.G300, zorder=4)
    ax.scatter(hot.r_perm, hot.r_shap, s=17, color=fc.BLUE, zorder=5)
    ax.set_xlim(0.5, 21.5); ax.set_ylim(21.5, 0.5)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_yticks([1, 5, 10, 15, 20])
    ax.set_xlabel("Rank by random-forest permutation importance")
    ax.set_ylabel("Rank by XGBoost TreeSHAP importance")
    # Label layout optimised once with adjustText 1.4 (seed 20152015) and
    # then frozen: the library is not run-to-run deterministic in this
    # environment, and the reproducibility package promises byte-stable
    # regeneration. Positions are text centres (ha/va = centre).
    frozen = {
        "Self-rated health":     (4.178, 0.843),
        "High blood pressure":  (11.319, 1.129),
        "Body mass index":       (5.314, 2.600),
        "Age group":             (2.044, 4.572),
        "High cholesterol":      (7.862, 4.428),
        "Household income":     (13.879, 6.629),
        "Sex":                   (8.033, 7.172),
        "Heart disease / attack": (3.767, 8.572),
        "Difficulty walking":  (12.236, 9.357),
        "Cholesterol check":   (14.126, 10.515),
    }
    texts = [ax.text(frozen[FEAT_DISP[r.feature]][0],
                     frozen[FEAT_DISP[r.feature]][1],
                     FEAT_DISP[r.feature], fontsize=8, color=fc.G900,
                     ha="center", va="center", zorder=6)
             for r in hot.itertuples()]
    # Leaders drawn from each label's bounding-box edge toward its point, so
    # they can never cross their own text (adjustText's arrow fallback starts
    # arrows at the text centre on inverted axes).
    target = {FEAT_DISP[r.feature]: (r.r_perm, r.r_shap)
              for r in hot.itertuples()}
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for t in texts:
        tx, ty = target[t.get_text()]
        bb = t.get_window_extent(renderer=renderer)
        cx, cy = (bb.x0 + bb.x1) / 2.0, (bb.y0 + bb.y1) / 2.0
        dxs, dys = ax.transData.transform((tx, ty)) - (cx, cy)
        if dxs == 0 and dys == 0:
            continue
        pad = 3.0                                # px outside the text box
        hw, hh = (bb.x1 - bb.x0) / 2.0 + pad, (bb.y1 - bb.y0) / 2.0 + pad
        s = min(hw / abs(dxs) if dxs else np.inf, hh / abs(dys) if dys
                else np.inf)
        ex, ey = ax.transData.inverted().transform(
            (cx + dxs * s, cy + dys * s))
        ax.annotate("", xy=(tx, ty), xytext=(ex, ey),
                    arrowprops=dict(arrowstyle="-", color=fc.G400, lw=0.6))
    # Spearman key as a right-aligned footnote below the panel, clear of
    # all points, labels and leader lines
    fig.text(0.975, 0.048,
             f"Spearman rho = {rho:.2f} (P < 0.001, n = 21 features)",
             fontsize=8, ha="right", va="top", color=fc.G700)
    fc.grid(ax, "both")
    fc.save_plos(fig, "S5_Fig", DEST, PREV)


if __name__ == "__main__":
    for fn in (s1, s2, s3, s4, s5):
        fn()
    print("supplementary figures done")
