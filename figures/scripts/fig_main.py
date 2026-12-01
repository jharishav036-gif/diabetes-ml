"""
Step 3 - main manuscript figures (Fig 2..Fig 7) for the BRFSS diabetes paper.
All numbers are read directly from the Step 2 pipeline output tables in
/home/z/my-project/diabetes-ml/outputs.  Figure 1 (workflow diagram) is
produced separately with Playwright.

Layout: manual subplots_adjust margins everywhere (deterministic); shared
legends sit in a reserved bottom band; no titles inside figures (PLOS style).
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_common as fc
fc.plos_style()

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from statsmodels.nonparametric.smoothers_lowess import lowess

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(ROOT, "outputs")
DEST = os.path.join(ROOT, "figures", "plos")
PREV = os.path.join(ROOT, "figures", "previews")
os.makedirs(DEST, exist_ok=True)
os.makedirs(PREV, exist_ok=True)
os.chdir(ROOT)

MC = {"STACK": fc.BLUE, "STACKp": fc.TEAL, "XGB": fc.ORANGE, "MLP": fc.CYAN,
      "LR": fc.RED, "EN": fc.G500, "SVM": fc.G500, "KNN": fc.G300,
      "CART": fc.G400, "RF": fc.G700, "MEAN3": fc.G400, "MEAN7": fc.G400,
      "WMEAN": fc.G400}

test = pd.read_csv(f"{OUT}/test/test_metrics.csv").set_index("model")
boot = pd.read_csv(f"{OUT}/test/bootstrap_ci.csv").set_index("model")
cvs = pd.read_csv(f"{OUT}/cv/cv_summary.csv").set_index("model")
roc = pd.read_csv(f"{OUT}/test/roc_curves.csv.gz")
prc = pd.read_csv(f"{OUT}/test/pr_curves.csv.gz")
PREV_RATE = 0.1393338

FEAT_DISP = {"GenHlth": "Self-rated health", "HighBP": "High blood pressure",
             "BMI": "Body mass index", "Age": "Age group",
             "HighChol": "High cholesterol",
             "Income": "Household income", "Sex": "Sex",
             "HeartDiseaseorAttack": "Heart disease / attack",
             "DiffWalk": "Difficulty walking", "CholCheck": "Cholesterol check",
             "HvyAlcoholConsump": "Heavy alcohol use",
             "MentHlth": "Poor mental health days", "Education": "Education",
             "Stroke": "Stroke", "PhysHlth": "Poor physical health days",
             "PhysActivity": "Physical activity", "Smoker": "Smoker",
             "Fruits": "Fruit intake", "Veggies": "Vegetable intake",
             "AnyHealthcare": "Any healthcare coverage",
             "NoDocbcCost": "No doctor due to cost"}


# ============================================================ Fig 2 =========
def fig2():
    models = ["STACK", "XGB", "MLP", "LR", "RF", "KNN"]
    lws = {"STACK": 1.8, "XGB": 1.5, "MLP": 1.2, "LR": 1.2, "RF": 1.2, "KNN": 1.2}
    fig, axes = plt.subplots(1, 2, figsize=(fc.W2, 3.20))
    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.245, top=0.965,
                        wspace=0.36)

    ax = axes[0]
    for m in models:
        d = roc[roc.model == m].sort_values("specificity")
        ax.plot(1.0 - d.specificity.values, d.sensitivity.values, color=MC[m],
                lw=lws[m], solid_capstyle="round",
                label=f"{fc.SHORT[m]} ({test.loc[m,'auc']:.3f})")
    ax.plot([0, 1], [0, 1], color="#000000", lw=0.7, ls=(0, (4, 3)))
    ax.text(0.25, 0.185, "Chance", fontsize=8, color="#000000", rotation=45,
            ha="center", va="center", bbox=fc.HALO, zorder=6)
    ax.set_xlabel("1 - Specificity")
    ax.set_ylabel("Sensitivity")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.005)
    ax.set_xticks([0, .25, .5, .75, 1]); ax.set_yticks([0, .25, .5, .75, 1])
    fc.grid(ax)
    fc.letter(ax, "A", 0.955, 0.05)

    ax = axes[1]
    for m in models:
        d = prc[prc.model == m].sort_values("recall")
        ax.plot(d.recall.values, d.precision.values, color=MC[m], lw=lws[m],
                solid_capstyle="round",
                label=f"{fc.SHORT[m]} ({test.loc[m,'avg_precision']:.3f})")
    ax.axhline(PREV_RATE, color="#000000", lw=0.7, ls=(0, (4, 3)))
    ax.text(0.025, PREV_RATE + 0.020, "Prevalence (0.139)", fontsize=8,
            ha="left", va="bottom", color="#000000", bbox=fc.HALO,
            zorder=6)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1); ax.set_ylim(0, 0.62)
    ax.set_xticks([0, .25, .5, .75, 1]); ax.set_yticks([0, .2, .4, .6])
    fc.grid(ax)
    fc.letter(ax, "B", 0.955, 0.955)

    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=2, fontsize=8,
               handlelength=1.7, columnspacing=1.6, labelspacing=0.32,
               frameon=False, bbox_to_anchor=(0.5, 0.0))
    fc.save_plos(fig, "Fig2", DEST, PREV)


# ============================================================ Fig 3 =========
def fig3():
    rows = ["XGB", "STACKp", "MEAN3", "MLP", "STACK", "WMEAN", "MEAN7",
            "SVM", "LR", "EN", "RF", "KNN", "CART"]
    rows = sorted(rows, key=lambda m: test.loc[m, "auc"])
    y = np.arange(len(rows))

    fig, ax = plt.subplots(figsize=(fc.W2, 4.90))
    fig.subplots_adjust(left=0.225, right=0.975, bottom=0.165, top=0.975)
    for i, m in enumerate(rows):
        lo, hi = boot.loc[m, "auc_lo"], boot.loc[m, "auc_hi"]
        a = test.loc[m, "auc"]
        ax.plot([lo, hi], [i, i], color=MC[m], lw=1.1, alpha=0.9,
                solid_capstyle="butt")
        for x0 in (lo, hi):
            ax.plot([x0, x0], [i - 0.10, i + 0.10], color=MC[m], lw=1.1)
        ax.scatter([a], [i], s=17, color=MC[m], zorder=5)
        if m in cvs.index:
            c, s = cvs.loc[m, "mean_auc"], cvs.loc[m, "sd_auc"]
            ax.errorbar([c], [i], xerr=[[s], [s]], color=fc.G700, lw=0.7,
                        capsize=1.6, elinewidth=0.7, zorder=3)
            ax.scatter([c], [i], s=14, facecolor="white", edgecolor=fc.G700,
                       lw=0.9, marker="D", zorder=4)
        ax.text(0.888, i, f"{a:.3f}", va="center", ha="right", fontsize=8,
                color=fc.G900 if m in ("STACK", "XGB", "STACKp") else fc.G500)

    ax.axvline(test.loc["STACK", "auc"], color=fc.BLUE, lw=0.7, ls=(0, (4, 3)),
               alpha=0.65)
    ax.set_yticks(y)
    ax.set_yticklabels([fc.SHORT[m] for m in rows], fontsize=8)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlim(0.715, 0.898)
    ax.set_xticks([0.72, 0.76, 0.80, 0.84, 0.88])
    ax.set_xlabel("Area under the ROC curve (held-out test set)")
    fc.grid(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    handles = [
        Line2D([], [], marker="o", ls="-", color=fc.G700, lw=1.1,
               label="Test AUC (1,000-bootstrap 95% CI)"),
        Line2D([], [], marker="D", ls="-", color=fc.G700, lw=0.7,
               markerfacecolor="white", markersize=4.5,
               label="CV mean AUC ± SD (10 folds x 3 repeats)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=1, fontsize=8,
               handlelength=1.8, columnspacing=1.8, labelspacing=0.35,
               frameon=False, bbox_to_anchor=(0.5, 0.010))
    fc.save_plos(fig, "Fig3", DEST, PREV)


# ============================================================ Fig 4 =========
def fig4():
    """Two-row layout: (A) calibration curves + side legend, (B) Brier vs
    calibration slope at full width with deterministic hand-placed model
    labels (six models nearly coincide at slope ~1, so their labels sit in
    two staggered rows above the cluster with thin leader lines)."""
    fig = plt.figure(figsize=(fc.W2, 4.70))

    # ---- A: calibration curves (deciles) ---------------------------------
    ax = fig.add_axes([0.115, 0.545, 0.360, 0.400])
    cb = pd.read_csv(f"{OUT}/test/calibration_bins.csv")
    show = ["XGB", "STACK", "LR", "RF"]
    cols = {"XGB": fc.ORANGE, "STACK": fc.BLUE, "LR": fc.G500, "RF": fc.RED}
    for m in show:
        d = cb[cb.model == m]
        ax.plot(d.mean_pred, d.obs_rate, "o-", color=cols[m], lw=1.2, ms=2.6,
                label=(f"{fc.SHORT[m]} ({test.loc[m,'calib_slope']:.2f}, "
                       f"{test.loc[m,'brier']:.3f})"))
    ax.plot([0, 0.60], [0, 0.60], color="#000000", lw=0.7, ls=(0, (4, 3)))
    ax.text(0.50, 0.575, "Ideal", fontsize=8, color="#000000", rotation=40,
            ha="center", va="center", bbox=fc.HALO, zorder=6)
    ax.set_xlabel("Mean predicted probability (deciles)")
    ax.set_ylabel("Observed event rate")
    ax.set_xlim(0, 0.60); ax.set_ylim(0, 0.62)
    fc.grid(ax, "both")
    fc.letter(ax, "A", 0.955, 0.955)

    handles, labels_ = ax.get_legend_handles_labels()
    fig.legend(handles, labels_, loc="center left", fontsize=8,
               handlelength=1.6, labelspacing=0.45, frameon=False,
               bbox_to_anchor=(0.505, 0.745))

    # ---- B: calibration slope vs Brier score ------------------------------
    ax = fig.add_axes([0.115, 0.075, 0.870, 0.400])
    rows = ["LR", "EN", "KNN", "SVM", "CART", "RF", "XGB", "MLP", "STACK",
            "STACKp", "MEAN3", "MEAN7", "WMEAN"]
    for m in rows:
        ax.scatter([test.loc[m, "calib_slope"]], [test.loc[m, "brier"]],
                   s=17, color=MC[m], zorder=5)
    ax.axvline(1.0, color=fc.G500, lw=0.7, ls=(0, (4, 3)), zorder=1)
    ax.axhline(test.loc["XGB", "brier"], color=fc.G500, lw=0.7,
               ls=(0, (4, 3)), zorder=1)
    ax.set_xlabel("Calibration slope (test set)")
    ax.set_ylabel("Brier score (test set)")
    ax.set_xlim(-0.2, 3.85); ax.set_ylim(0.0905, 0.1465)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_yticks([0.09, 0.10, 0.11, 0.12, 0.13, 0.14])
    fc.grid(ax, "both")

    # Deterministic label placement (verified collision-free at 8 pt):
    # text position + ha, plus an explicit leader anchor at the text-box
    # corner nearest the target point (annotate() alone would start the
    # arrow at the text anchor and cross neighbouring labels).
    pt = {m: (test.loc[m, "calib_slope"], test.loc[m, "brier"]) for m in rows}
    lay = [
        # text, (tx, ty), ha, (ax_, ay) leader start, model
        ("Stack",      (-0.15, 0.1340), "left",  (0.15,  0.1326), "STACK"),
        ("EN",         (0.25,  0.1340), "left",  (0.41,  0.1326), "EN"),
        ("SVM",        (0.56,  0.1340), "left",  (0.78,  0.1326), "SVM"),
        ("LR",         (0.02,  0.1285), "left",  (0.16,  0.1271), "LR"),
        ("Stack+feat", (1.70,  0.1285), "left",  (1.68,  0.1271), "STACKp"),
        ("XGB",        (3.52,  0.1250), "left",  (3.50,  0.1238), "XGB"),
        ("CART",       (0.78,  0.1046), "right", (0.80,  0.1046), "CART"),
        ("kNN",        (0.76,  0.0996), "right", (0.78,  0.0996), "KNN"),
        ("RF",         (0.26,  0.0998), "right", (0.28,  0.0998), "RF"),
        ("Mean7",      (1.82,  0.0993), "left",  (1.80,  0.0993), "MEAN7"),
        ("Wmean",      (1.42,  0.0933), "left",  (1.40,  0.0949), "WMEAN"),
        ("Mean3",      (2.20,  0.1062), "left",  (2.18,  0.1050), "MEAN3"),
        ("NN",         (3.51,  0.1398), "left",  (3.49,  0.1398), "MLP"),
    ]
    for txt, (x, y), ha, (ax_, ay), m in lay:
        ax.text(x, y, txt, fontsize=8, color=fc.G900, ha=ha, va="center",
                zorder=6)
        ax.annotate("", xy=pt[m], xytext=(ax_, ay),
                    arrowprops=dict(arrowstyle="-", color=fc.G400, lw=0.6))
    fc.letter(ax, "B", 0.035, 0.955)

    fc.save_plos(fig, "Fig4", DEST, PREV)


# ============================================================ Fig 5 =========
CB_SHORT = {"GenHlth": "General health", "HighBP": "High blood pressure",
            "Age": "Age group", "HighChol": "High cholesterol",
            "Income": "Income"}


def dep_panel(fig, rect, sd, feat, colfeat, jitter, xticks, letter,
              show_ylabel=True, letter_pos="inside"):
    """One SHAP dependence panel at an explicit rect [x, y, w, h] in figure
    fractions, with a tick-only vertical colourbar at its right edge."""
    ax = fig.add_axes(rect)
    d = sd[sd.feature == feat]
    x = d.value.values.astype(float)
    if jitter:
        rng = np.random.default_rng(20152015)
        x = x + rng.uniform(-0.20, 0.20, len(x))
    c = sd[sd.feature == colfeat].value.values.astype(float)
    if len(c) != len(x):
        c = np.resize(c, len(x))
    p1, p99 = np.percentile(c, 1), np.percentile(c, 99)
    vlo, vhi = p1 - 0.04 * (p99 - p1), p99 + 0.04 * (p99 - p1)
    sc = ax.scatter(x, d.shap.values, c=c, cmap=fc.DIV_CMAP, s=2.2,
                    alpha=0.30, lw=0, rasterized=True, vmin=vlo, vmax=vhi)
    lo = lowess(d.shap.values, x, frac=0.35, return_sorted=True)
    ax.plot(lo[:, 0], lo[:, 1], color="#111827", lw=1.0)
    ax.axhline(0, color=fc.G400, lw=0.5, ls=(0, (3, 3)))
    if show_ylabel:
        ax.set_ylabel("SHAP value (log-odds)")
    else:
        ax.set_yticklabels([])
    if xticks is not None:
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"{t:g}" for t in xticks])
    ax.set_xlabel(FEAT_DISP[feat])
    cax = fig.add_axes([rect[0] + rect[2] * 1.07, rect[1] + rect[3] * 0.04,
                        rect[2] * 0.055, rect[3] * 0.92])
    cb = plt.colorbar(sc, cax=cax)
    cb.set_ticks([p1, p99])
    cb.set_ticklabels([f"{p1:g}", f"{p99:g}"])
    cb.ax.tick_params(labelsize=8, length=1.5, pad=1.2)
    cb.outline.set_visible(False)
    if letter_pos == "inside":
        fc.letter(ax, letter, 0.035, 0.955)
    else:
        ax.text(-0.10, 1.06, letter, transform=ax.transAxes, fontsize=12,
                fontweight="bold", ha="left", va="bottom", color="#000000")
    return ax


def fig5():
    imp = pd.read_csv(f"{OUT}/shap/shap_importance.csv").sort_values(
        "mean_abs_shap", ascending=False)
    top10 = imp.head(10).iloc[::-1]
    sd = pd.read_csv(f"{OUT}/shap/shap_dependence.csv.gz")

    fig = plt.figure(figsize=(fc.W2, 6.10))

    # panel A: importance bars (wide left margin for feature names)
    axA = fig.add_axes([0.310, 0.735, 0.665, 0.210])
    y = np.arange(len(top10))
    axA.barh(y, top10.mean_abs_shap.values, color=fc.BLUE, height=0.62,
             zorder=3)
    for i, v in enumerate(top10.mean_abs_shap.values):
        axA.text(v + 0.012, i, f"{v:.2f}", va="center", fontsize=8,
                 color=fc.G700)
    axA.set_yticks(y)
    axA.set_yticklabels([FEAT_DISP[f] for f in top10.feature], fontsize=8)
    axA.set_xlabel("Mean |SHAP value| (log-odds)")
    axA.set_xlim(0, 0.72)
    fc.grid(axA, "x")
    axA.spines["left"].set_visible(False)
    axA.tick_params(axis="y", length=0)
    fig.text(0.300, 0.950, "A", fontsize=12, fontweight="bold",
             ha="left", va="bottom")

    # panels B-E: 2 x 2 dependence grid with its own tighter left margin
    panels = [("GenHlth", "HighBP", True, [1, 2, 3, 4, 5]),
              ("HighBP", "GenHlth", True, [0, 1]),
              ("BMI", "Age", False, [20, 40, 60]),
              ("Age", "GenHlth", True, [1, 4, 7, 10, 13])]
    rects = [(0.160, 0.400, 0.300, 0.255),
             (0.612, 0.400, 0.300, 0.255),
             (0.160, 0.068, 0.300, 0.255),
             (0.612, 0.068, 0.300, 0.255)]
    for k, ((f, cf, jit, xt), rc) in enumerate(zip(panels, rects)):
        dep_panel(fig, rc, sd, f, cf, jit, xt, "BCDE"[k],
                  show_ylabel=(k % 2 == 0))

    fc.save_plos(fig, "Fig5", DEST, PREV)


# ============================================================ Fig 6 =========
def fig6():
    fig, axes = plt.subplots(1, 2, figsize=(fc.W2, 3.20))
    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.26, top=0.965,
                        wspace=0.38)

    ax = axes[0]
    dca = pd.read_csv(f"{OUT}/test/dca.csv")
    show = {"STACK": (fc.BLUE, 1.8, "-"), "XGB": (fc.ORANGE, 1.2, "-"),
            "LR": (fc.G500, 1.2, "-"), "RF": (fc.G700, 1.2, "-")}
    names = {"STACK": "Stacked ensemble", "XGB": "XGBoost",
             "LR": "Logistic regression", "RF": "Random forest"}
    for m, (col, lw, ls) in show.items():
        d = dca[(dca.model == m) & (dca.threshold <= 0.60)]
        ax.plot(d.threshold, d.net_benefit, color=col, lw=lw, ls=ls,
                label=names[m])
    dall = dca[(dca.model == "Treat all") & (dca.threshold <= 0.60)]
    ax.plot(dall.threshold, dall.net_benefit, color="#000000", lw=0.8,
            ls=(0, (4, 3)))
    ax.text(0.175, 0.010, "Treat all", fontsize=8, color="#000000",
            ha="left", va="bottom")
    ax.plot([0, 0.60], [0, 0], color="#000000", lw=0.8, ls=(0, (1, 2)))
    ax.text(0.60, -0.006, "Treat none", fontsize=8, color="#000000",
            ha="right", va="top")
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.set_xlim(0, 0.60); ax.set_ylim(-0.028, 0.17)
    ax.legend(loc="upper right", fontsize=8, handlelength=1.6,
              labelspacing=0.28, borderaxespad=0.4)
    fc.grid(ax, "both")
    fc.letter(ax, "A", 0.035, 0.90)

    ax = axes[1]
    y, p, _ = fc.stack_test_predictions()
    thr = np.arange(0.005, 0.651, 0.005)
    rows = []
    for t in thr:
        flag = p >= t
        tp = int((flag & (y == 1)).sum()); fp = int((flag & (y == 0)).sum())
        fn = int((~flag & (y == 1)).sum()); tn = int((~flag & (y == 0)).sum())
        rows.append((tp / (tp + fn), tn / (tn + fp),
                     tp / max(tp + fp, 1), tn / max(tn + fn, 1)))
    sw = np.array(rows)
    ax.plot(thr, sw[:, 0], color=fc.BLUE, lw=1.4, label="Sensitivity")
    ax.plot(thr, sw[:, 1], color=fc.ORANGE, lw=1.4, label="Specificity")
    ax.plot(thr, sw[:, 2], color=fc.TEAL, lw=1.4, label="PPV")
    ax.plot(thr, sw[:, 3], color=fc.G500, lw=1.4, label="NPV")
    t_you, t_s90 = 0.0993836905481465, 0.0660157846704889
    ax.axvline(t_you, color=fc.G400, lw=0.8, ls=(0, (3, 2)))
    ax.axvline(t_s90, color=fc.G400, lw=0.8, ls=(0, (1, 2)))
    # rotated tag right of the Youden line, clear of it and of all curves
    ax.text(0.148, 0.500, "Youden J", fontsize=8, color=fc.G700,
            rotation=90, va="center", ha="center")
    ax.annotate("90% sens", xy=(0.067, 0.070), xytext=(0.125, 0.070),
                fontsize=8, color=fc.G700, va="center", ha="left",
                arrowprops=dict(arrowstyle="->", color=fc.G500, lw=0.7,
                                shrinkA=1, shrinkB=0.5))
    ax.set_xlabel("Risk threshold")
    ax.set_ylabel("Value")
    ax.set_xlim(0, 0.65); ax.set_ylim(0, 1.04)
    fc.grid(ax, "both")
    fc.letter(ax, "B", 0.955, 0.20)
    handles, labels_ = ax.get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower right", ncol=2, fontsize=8,
               handlelength=1.6, columnspacing=1.4, labelspacing=0.30,
               frameon=False, bbox_to_anchor=(0.985, 0.006))

    fc.save_plos(fig, "Fig6", DEST, PREV)


# ============================================================ Fig 7 =========
def fig7():
    sg = pd.read_csv(f"{OUT}/test/subgroups.csv")
    fig, ax = plt.subplots(figsize=(fc.W2, 6.15))
    fig.subplots_adjust(left=0.345, right=0.985, bottom=0.165, top=0.965)

    XLO, XHI = 0.70, 1.05
    XT = 0.887        # text column 0.887-1.04, right of every whisker end
                       # (largest CI upper bound across all rows = 0.876)

    spec = [
        ("header", "SEX"),
        ("row", "Female", 42531, ("sex", "0")),
        ("row", "Male", 33574, ("sex", "1")),
        ("header", "AGE GROUP"),
        ("row", "18-44 years", 22284, ("age", "18-44")),
        ("row", "45-64 years", 27058, ("age", "45-64")),
        ("row", "65 years and older", 26763, ("age", "65+")),
        ("header", "ANNUAL HOUSEHOLD INCOME"),
        ("row", "Higher ($50k+)", 39886, ("income", "Higher ($50k+)")),
        ("row", "Middle", 18662, ("income", "Middle")),
        ("row", "Lower (<= $20k)", 17557, ("income", "Lower (<=$20k)")),
        ("header", "EDUCATION"),
        ("row", "More than high school", 53103, ("education", "> High school")),
        ("row", "High school or less", 23002, ("education", "<= High school")),
    ]

    ax.axvline(test.loc["STACK", "auc"], color=fc.G400, lw=0.7, ls=(0, (4, 3)),
               zorder=1)

    y_overall = 1.30
    ax.plot([boot.loc["STACK", "auc_lo"], boot.loc["STACK", "auc_hi"]],
            [y_overall + 0.16] * 2, color=fc.BLUE, lw=1.1, zorder=4)
    ax.scatter([test.loc["STACK", "auc"]], [y_overall + 0.16], s=17,
               color=fc.BLUE, zorder=5)
    ax.plot([boot.loc["XGB", "auc_lo"], boot.loc["XGB", "auc_hi"]],
            [y_overall - 0.16] * 2, color=fc.ORANGE, lw=1.1, zorder=4)
    ax.scatter([test.loc["XGB", "auc"]], [y_overall - 0.16],
               marker="D", s=13, facecolor="white", edgecolor=fc.ORANGE,
               lw=0.9, zorder=5)
    ax.text(XT, y_overall,
            f"{test.loc['STACK','auc']:.3f} ({boot.loc['STACK','auc_lo']:.3f}, "
            f"{boot.loc['STACK','auc_hi']:.3f})", fontsize=8, va="center")
    ylvl, ylabels, ybold = [y_overall], ["Overall (all respondents)\n(n = 76,105)"], [True]

    yy = 0.0
    for kind, a, *rest in spec:
        if kind == "header":
            yy -= 0.80
            ax.text(XLO + 0.004, yy, a, fontsize=8, fontweight="bold",
                    color=fc.G700, va="center", ha="left")
            ax.plot([XLO + 0.002, XHI - 0.002], [yy + 0.45, yy + 0.45],
                    color=fc.G300, lw=0.5, clip_on=False)
        else:
            lab, n, (g, lv) = a, rest[0], rest[1]
            d = sg[(sg.grouping == g) & (sg.level == lv)]
            s = d[d.model == "STACK"].iloc[0]
            x = d[d.model == "XGB"].iloc[0]
            yy -= 1.0
            ax.plot([s.auc_lo, s.auc_hi], [yy + 0.16] * 2, color=fc.BLUE,
                    lw=1.1, zorder=4)
            ax.scatter([s.auc], [yy + 0.16], s=17, color=fc.BLUE, zorder=5)
            ax.plot([x.auc_lo, x.auc_hi], [yy - 0.16] * 2, color=fc.ORANGE,
                    lw=1.1, zorder=4)
            ax.scatter([x.auc], [yy - 0.16], marker="D", s=13,
                       facecolor="white", edgecolor=fc.ORANGE, lw=0.9, zorder=5)
            ax.text(XT, yy, f"{s.auc:.3f} ({s.auc_lo:.3f}, {s.auc_hi:.3f})",
                    fontsize=8, va="center")
            ylvl.append(yy)
            ylabels.append(f"{lab}\n(n = {n:,})")
            ybold.append(False)

    ax.set_yticks(ylvl)
    ax.set_yticklabels(ylabels, fontsize=8)
    for tick, b in zip(ax.get_yticklabels(), ybold):
        if b:
            tick.set_fontweight("bold")
    ax.set_ylim(yy - 0.60, y_overall + 1.95)
    ax.set_xlim(XLO, XHI)
    ax.set_xticks([0.72, 0.76, 0.80, 0.84, 0.88])
    ax.set_xlabel("AUC, held-out test set (95% bootstrap CI)")
    fc.grid(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.text(XT, y_overall + 1.80, "Stacked ensemble\nAUC (95% CI)",
            fontsize=8, fontweight="bold", ha="left", va="top",
            linespacing=1.35)
    handles = [Line2D([], [], marker="o", ls="-", color=fc.BLUE, lw=1.1,
                      label="Stacked ensemble"),
               Line2D([], [], marker="D", ls="-", color=fc.ORANGE, lw=1.1,
                      markerfacecolor="white", markersize=4.5,
                      label="XGBoost")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8,
               handlelength=1.8, columnspacing=1.8, frameon=False,
               bbox_to_anchor=(0.62, 0.025))
    fc.save_plos(fig, "Fig7", DEST, PREV)


if __name__ == "__main__":
    for fn in (fig2, fig3, fig4, fig5, fig6, fig7):
        fn()
    print("main figures done")
