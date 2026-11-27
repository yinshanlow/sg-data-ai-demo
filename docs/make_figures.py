"""
make_figures.py
---------------
Regenerates the README charts in docs/figures/ from files already tracked in git:
    data/processed/customer_scored.csv   -> churn_probability_distribution.png
    ml/artifacts/feature_importance.csv  -> feature_importance.png
    data/raw/transactions.csv + data/raw/customers.csv -> revenue_by_country.png

Needs only pandas + matplotlib (no Spark, no scikit-learn).

Run:
    python docs/make_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "figures"

BLUE = "#2a78d6"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=110, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def churn_probability_distribution():
    df = pd.read_csv(ROOT / "data" / "processed" / "customer_scored.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df["churn_probability"], bins=40, range=(0, 1), color=BLUE,
            edgecolor="white", linewidth=1)
    # Risk-band cut-offs used in ml/train_churn_model.py
    for cut in (0.33, 0.66):
        ax.axvline(cut, color=INK_2, linestyle="--", linewidth=1)
    counts = df["churn_risk_band"].value_counts()
    top = ax.get_ylim()[1] * 1.15
    ax.set_ylim(0, top)  # headroom so the band labels sit above the bars
    for label, x in (("Low", 0.165), ("Medium", 0.495), ("High", 0.83)):
        ax.text(x, top * 0.97, f"{label}: {counts.get(label, 0):,}",
                ha="center", va="top", color=INK, fontsize=10)
    ax.set_title(f"Predicted churn probability, all {len(df):,} customers")
    ax.set_xlabel("churn_probability")
    ax.set_ylabel("customers")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    save(fig, "churn_probability_distribution.png")


def feature_importance(top_n=10):
    imp = pd.read_csv(ROOT / "ml" / "artifacts" / "feature_importance.csv")
    imp = imp.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(imp["feature"], imp["importance"], color=BLUE, height=0.65)
    for y, v in enumerate(imp["importance"]):
        ax.text(v + 0.004, y, f"{v:.3f}", va="center", color=INK_2, fontsize=9)
    ax.set_title(f"Random Forest feature importance (top {top_n})")
    ax.set_xlabel("importance")
    ax.set_xlim(0, imp["importance"].max() * 1.15)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    save(fig, "feature_importance.png")


def revenue_by_country():
    tx = pd.read_csv(ROOT / "data" / "raw" / "transactions.csv")
    cust = pd.read_csv(ROOT / "data" / "raw" / "customers.csv")
    rev = (tx.merge(cust[["customer_id", "country"]], on="customer_id")
             .groupby("country")["amount_sgd"].sum().sort_values())
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.barh(rev.index, rev.values / 1e6, color=BLUE, height=0.6)
    total = rev.sum()
    for y, v in enumerate(rev.values):
        ax.text(v / 1e6 + 0.03, y, f"S${v / 1e6:.2f}M ({v / total:.0%})",
                va="center", color=INK_2, fontsize=9)
    ax.set_title(f"Revenue by country (S${total / 1e6:.2f}M across {len(tx):,} transactions)")
    ax.set_xlabel("revenue, S$ millions")
    ax.set_xlim(0, rev.max() / 1e6 * 1.3)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    save(fig, "revenue_by_country.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    churn_probability_distribution()
    feature_importance()
    revenue_by_country()
