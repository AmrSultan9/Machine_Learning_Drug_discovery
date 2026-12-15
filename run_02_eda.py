"""EDA figures + data-quality summary (run after data_cleaning.py and features.py)."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import DATA_RAW, DATA_PROCESSED, FIGURES, REPORTS
from features import DESC_NAMES, FP_NAMES

raw = pd.read_csv(DATA_RAW)
df = pd.read_pickle(DATA_PROCESSED / "features.pkl")
X = df[DESC_NAMES + FP_NAMES]

# 1) class imbalance (raw 3-way label and final binary label)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
raw["activity"].value_counts().plot.bar(ax=ax[0], color=["#4c72b0", "#dd8452", "#c44e52"])
ax[0].set_title("Raw activity labels\n(CI inactive / CM moderate / CA active)")
ax[0].set_yscale("log"); ax[0].set_ylabel("molecules (log)")
df["label"].map({0: "inactive", 1: "active"}).value_counts().plot.bar(ax=ax[1], color=["#4c72b0", "#c44e52"])
ax[1].set_title("Binary target after cleaning"); ax[1].set_yscale("log")
for a in ax:
    a.tick_params(axis="x", rotation=0)
plt.tight_layout(); plt.savefig(FIGURES / "01_class_imbalance.png", dpi=130); plt.close()

# 2) missing / invalid descriptor values
miss = X[DESC_NAMES].isna().sum().sort_values(ascending=False)
miss = miss[miss > 0]
(miss.head(15)).plot.barh(figsize=(7, 5), color="#c44e52")
plt.gca().invert_yaxis(); plt.title("Descriptors with missing / invalid values (top 15)")
plt.xlabel("number of molecules"); plt.tight_layout(); plt.savefig(FIGURES / "02_missing_values.png", dpi=130); plt.close()

# 3) outliers: raw vs winsorised for 4 descriptors
cols = ["MolWt", "MolLogP", "TPSA", "NumRotatableBonds"]
fig, ax = plt.subplots(2, 4, figsize=(14, 6))
for i, c in enumerate(cols):
    v = X[c].dropna()
    lo, hi = np.percentile(v, [1, 99])
    ax[0, i].boxplot(v, vert=False); ax[0, i].set_title(f"{c} (raw)")
    ax[1, i].boxplot(v.clip(lo, hi), vert=False); ax[1, i].set_title(f"{c} (clipped 1-99%)")
plt.tight_layout(); plt.savefig(FIGURES / "03_outliers_before_after.png", dpi=130); plt.close()

# 4) active vs inactive distributions
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for a, c in zip(ax, ["MolWt", "MolLogP", "TPSA"]):
    lo, hi = np.percentile(X[c].dropna(), [1, 99])
    for lab, name, col in [(0, "inactive", "#4c72b0"), (1, "active", "#c44e52")]:
        a.hist(X.loc[df["label"] == lab, c].clip(lo, hi), bins=50, alpha=0.6, density=True, label=name, color=col)
    a.set_title(c); a.legend()
plt.tight_layout(); plt.savefig(FIGURES / "04_active_vs_inactive.png", dpi=130); plt.close()

# 5) descriptor correlation heat-map (first 40 informative descriptors)
sub = X[DESC_NAMES].dropna(axis=1).iloc[:, :60]
sub = sub.loc[:, sub.std() > 0]
plt.figure(figsize=(8, 7)); plt.imshow(sub.corr(), cmap="coolwarm", vmin=-1, vmax=1); plt.colorbar()
plt.title("Correlation of descriptors (subset) -> redundancy removed in preprocessing")
plt.tight_layout(); plt.savefig(FIGURES / "05_correlation.png", dpi=130); plt.close()

summary = {
    "raw_rows": len(raw), "clean_rows": len(df), "n_descriptors": len(DESC_NAMES), "n_fingerprint_bits": len(FP_NAMES),
    "descriptors_with_missing": int((X[DESC_NAMES].isna().sum() > 0).sum()),
    "missing_cells_in_features": int(X.isna().sum().sum()),
    "rows_with_any_missing_descriptor": int(X.isna().any(axis=1).sum()),
}
(REPORTS / "eda_summary.json").write_text(json.dumps(summary, indent=2))
print(summary)
