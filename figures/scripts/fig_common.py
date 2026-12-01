"""
Shared PLOS ONE figure style for the BRFSS diabetes manuscript (Step 3).

Every figure is drawn at its exact physical print size (PLOS column widths)
and exported as 600-dpi LZW TIFF + Type-42 EPS + PDF, without bbox_inches
cropping so the physical dimensions stay exact.
Font: Liberation Sans (metric-compatible with Arial; PLOS accepts Arial,
Times, Symbol - Liberation Sans is the standard open Arial substitute).
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

# ---------------------------------------------------------------- fonts ----
_LIB = "/usr/share/fonts/truetype/liberation"
for _f in ("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf",
           "LiberationSans-Italic.ttf", "LiberationSans-BoldItalic.ttf"):
    _p = os.path.join(_LIB, _f)
    if os.path.exists(_p):
        font_manager.fontManager.addfont(_p)

# ------------------------------------------------------------- PLOS dims ---
W1, W15, W2 = 2.63, 3.50, 4.25          # column widths, inches
HMAX = 7.30                              # PLOS max height 7.5 in, keep margin
DPI = 600                                # within PLOS 300-600 dpi band

# ------------------------------------------------------------ palette ------
# Paul Tol colourblind-safe bright scheme + neutral greys
BLUE, CYAN, TEAL, ORANGE, RED, MAGENTA = \
    "#0077BB", "#33BBEE", "#009988", "#EE7733", "#CC3311", "#EE3377"
G900, G700, G500, G400, G300, G200 = \
    "#111827", "#374151", "#6B7280", "#9CA3AF", "#D1D5DB", "#E5E7EB"
ACC = BLUE                               # highlight = stacked ensemble

DIV_CMAP = LinearSegmentedColormap.from_list(
    "tol_div", ["#0077BB", "#F8FAFC", "#EE7733"])   # SHAP feature colour

# -------------------------------------------------------- model registry ---
# display names used consistently in every figure and caption
DISP = {
    "LR":     "Logistic regression",
    "EN":     "Elastic-net logistic regression",
    "KNN":    "k-nearest neighbours",
    "SVM":    "Linear SVM (Platt-scaled)",
    "CART":   "Classification tree",
    "RF":     "Random forest",
    "XGB":    "XGBoost",
    "MLP":    "Neural network (1 hidden layer)",
    "STACK":  "Stacked ensemble (7 base learners)",
    "STACKp": "Stacked ensemble + raw features",
    "MEAN3":  "Simple average (top 3)",
    "MEAN7":  "Simple average (7)",
    "WMEAN":  "AUC-weighted average (7)",
}
SHORT = {k: v for k, v in DISP.items()}
SHORT.update({"EN": "Elastic net", "SVM": "Linear SVM", "MLP": "Neural net",
              "STACK": "Stacked ensemble", "STACKp": "Stack + features",
              "LR": "Logistic reg.", "KNN": "k-NN", "CART": "Tree",
              "RF": "Rand. forest", "XGB": "XGBoost",
              "MEAN3": "Mean (top 3)", "MEAN7": "Mean (7)", "WMEAN": "Wtd mean"})

# ------------------------------------------------------------- rc params ----
def plos_style():
    plt.rcParams.update({
        "font.family": "Liberation Sans",
        "font.sans-serif": ["Liberation Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.edgecolor": "#000000",
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "xtick.major.size": 2.0, "ytick.major.size": 2.0,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.color": "#000000", "ytick.color": "#000000",
        "axes.labelsize": 8.5, "axes.labelcolor": "#000000",
        "axes.titlesize": 9, "axes.titleweight": "bold",
        "legend.frameon": False, "legend.fontsize": 7.5,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.dpi": 120, "savefig.dpi": DPI,
        "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
        "axes.labelpad": 2.5,
    })

# --------------------------------------------------------------- helpers ---
def grid(ax, axis="y"):
    ax.set_axisbelow(True)
    if axis in ("y", "both"):
        ax.yaxis.grid(True, lw=0.4, alpha=0.35, color=G300)
    if axis in ("x", "both"):
        ax.xaxis.grid(True, lw=0.4, alpha=0.35, color=G300)


def panel_letters(fig, axes, letters, dx=0.045, dy=0.015):
    """Place bold 12 pt panel letters at the top-left OUTSIDE each axes."""
    fig.canvas.draw()
    for ax, s in zip(axes, letters):
        pos = ax.get_position()
        fig.text(pos.x0 - dx, pos.y1 + dy, s, fontsize=12,
                 fontweight="bold", ha="left", va="bottom", color="#000000")


def letter(ax, s, x=0.035, y=0.955):
    """Bold 12 pt panel letter INSIDE the axes top-left, on a fully opaque
    white chip so any curve or marker behind it stays hidden (PLOS style:
    no titles inside figures)."""
    ax.text(x, y, s, transform=ax.transAxes, fontsize=12, fontweight="bold",
            ha="left", va="top", color="#000000",
            bbox=dict(facecolor="white", edgecolor="none", alpha=1.0,
                      boxstyle="round,pad=0.15"))


HALO = dict(facecolor="white", edgecolor="none", alpha=1.0,
            boxstyle="round,pad=0.12")


def save_plos(fig, stem, outdir, previews=None):
    """Export one figure to PLOS-compliant TIFF (600 dpi, LZW, RGB), EPS and
    PDF. Physical size is preserved exactly (no bbox cropping)."""
    from PIL import Image
    os.makedirs(outdir, exist_ok=True)
    tif = os.path.join(outdir, stem + ".tiff")
    eps = os.path.join(outdir, stem + ".eps")
    pdf = os.path.join(outdir, stem + ".pdf")
    fig.savefig(tif, dpi=DPI, pil_kwargs={"compression": "tiff_lzw"})
    # flatten RGBA -> RGB on white (PLOS requires RGB colour mode)
    im = Image.open(tif)
    if im.mode != "RGB":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1] if im.mode == "RGBA" else None)
        bg.save(tif, compression="tiff_lzw", dpi=(DPI, DPI))
    fig.savefig(eps, dpi=DPI)
    fig.savefig(pdf, dpi=DPI)
    if previews:
        fig.savefig(os.path.join(previews, stem + ".png"), dpi=110)
    w, h = fig.get_size_inches()
    kb = os.path.getsize(tif) / 1024
    print(f"[ok] {stem}: {w:.2f} x {h:.2f} in  TIFF {kb/1024:.1f} MB")


def stack_test_predictions(out="outputs"):
    """Reconstruct stacked-ensemble test probabilities from the saved
    meta-learner coefficients and the 7 base-learner test predictions
    (verified exact to 1e-6 against calibration_bins / test_metrics)."""
    co = pd.read_csv(os.path.join(out, "stack/meta_coefficients.csv"))
    b = dict(zip(co.base_learner, co.log_odds))
    pred = (pd.read_csv(os.path.join(out, "test/predictions_test.csv.gz"))
            .pivot(index="row_id", columns="model", values="pred").sort_index())
    ids = (pd.read_csv("data/derived/test_ids.csv")
           .sort_values("row_id"))
    assert (pred.index.values == ids.row_id.values).all()
    z = b["(Intercept)"] + sum(b["p_" + m] * pred[m].values
                               for m in ["LR", "EN", "KNN", "SVM", "RF", "XGB", "MLP"])
    p = 1.0 / (1.0 + np.exp(-z))
    return ids.y.values, p, pred


def nice_p(p):
    if p == 0:
        return "P < 1e-300"
    if p < 1e-4:
        return f"P = {p:.0e}".replace("e-0", " x 10^-").replace("e-", " x 10^-")
    return f"P = {p:.3f}" if p >= 0.001 else f"P = {p:.4f}"
