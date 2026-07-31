"""Builds notebooks/01_eda.ipynb programmatically (source of truth for the notebook
content lives here as plain Python strings, which is easier to review/diff than
raw ipynb JSON). Run this, then execute the notebook with nbconvert/jupyter."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell(
"""# Credit Card Fraud Detection — Exploratory Data Analysis

**Dataset:** Kaggle "Credit Card Fraud Detection" (`creditcard.csv`) — 284,807 transactions made by
European cardholders in September 2013, with 492 labeled as fraud (~0.172%). Features `V1`-`V28` are
principal components from a PCA transformation (original features are not disclosed for confidentiality);
`Time` and `Amount` are the only untransformed features. `Class` = 1 for fraud, 0 for legitimate.

> **Note:** If `data/creditcard.csv` is still the auto-generated synthetic placeholder (see
> `src/make_synthetic_data.py`), the numbers below describe that placeholder, not the real dataset.
> Download the real file from Kaggle, overwrite `data/creditcard.csv`, and re-run this notebook."""
))

cells.append(nbf.v4.new_code_cell(
"""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
FIG_DIR = "../reports/figures"

df = pd.read_csv("../data/creditcard.csv")
print(df.shape)
df.head()"""
))

cells.append(nbf.v4.new_markdown_cell("## 1. Basic structure & sanity checks"))
cells.append(nbf.v4.new_code_cell(
"""df.info()
print("\\nMissing values per column:\\n", df.isna().sum().sum(), "total missing cells")
df.describe().T"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 2. Class imbalance

This is the central challenge of the dataset. Fraud is a tiny minority class, so **accuracy is a
useless metric here**: a model that predicts "not fraud" for every single transaction would still
score ~99.8% accuracy while catching zero fraud. We need precision, recall, F1, and ROC-AUC /
precision-recall curves instead (see the modeling notebook/scripts)."""
))
cells.append(nbf.v4.new_code_cell(
"""class_counts = df["Class"].value_counts().sort_index()
class_pct = df["Class"].value_counts(normalize=True).sort_index() * 100
summary = pd.DataFrame({"count": class_counts, "percent": class_pct.round(4)})
summary.index = ["Legitimate (0)", "Fraud (1)"]
print(summary)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.barplot(x=class_counts.index, y=class_counts.values, hue=class_counts.index,
            palette=["#4C72B0", "#C44E52"], legend=False, ax=axes[0])
axes[0].set_title("Class distribution (linear scale)")
axes[0].set_xticks([0, 1]); axes[0].set_xticklabels(["Legitimate", "Fraud"])
axes[0].set_ylabel("Transaction count")

sns.barplot(x=class_counts.index, y=class_counts.values, hue=class_counts.index,
            palette=["#4C72B0", "#C44E52"], legend=False, ax=axes[1])
axes[1].set_yscale("log")
axes[1].set_title("Class distribution (log scale)")
axes[1].set_xticks([0, 1]); axes[1].set_xticklabels(["Legitimate", "Fraud"])
axes[1].set_ylabel("Transaction count (log)")

plt.tight_layout()
plt.savefig(f"{FIG_DIR}/class_imbalance.png", dpi=150)
plt.show()"""
))

cells.append(nbf.v4.new_markdown_cell("## 3. Correlation heatmap"))
cells.append(nbf.v4.new_code_cell(
"""corr = df.corr(numeric_only=True)
plt.figure(figsize=(14, 11))
sns.heatmap(corr, cmap="coolwarm", center=0, square=True, cbar_kws={"shrink": 0.7})
plt.title("Feature correlation heatmap (V1-V28, Time, Amount, Class)")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/correlation_heatmap.png", dpi=150)
plt.show()

print("Features most correlated with Class:")
print(corr["Class"].drop("Class").abs().sort_values(ascending=False).head(10))"""
))

cells.append(nbf.v4.new_markdown_cell("## 4. Transaction amount by class"))
cells.append(nbf.v4.new_code_cell(
"""fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

sns.boxplot(x="Class", y="Amount", hue="Class", data=df, palette=["#4C72B0", "#C44E52"],
            legend=False, ax=axes[0])
axes[0].set_yscale("log")
axes[0].set_xticks([0, 1]); axes[0].set_xticklabels(["Legitimate", "Fraud"])
axes[0].set_title("Amount by class (log scale)")

for cls, color, label in [(0, "#4C72B0", "Legitimate"), (1, "#C44E52", "Fraud")]:
    sns.kdeplot(df.loc[df["Class"] == cls, "Amount"], label=label, color=color,
                fill=True, alpha=0.3, ax=axes[1], clip=(0, df["Amount"].quantile(0.99)))
axes[1].set_title("Amount distribution by class (KDE, clipped at 99th pct)")
axes[1].legend()

plt.tight_layout()
plt.savefig(f"{FIG_DIR}/amount_by_class.png", dpi=150)
plt.show()

df.groupby("Class")["Amount"].describe()"""
))

cells.append(nbf.v4.new_markdown_cell("## 5. Transaction time by class"))
cells.append(nbf.v4.new_code_cell(
"""df["Hour"] = (df["Time"] % 86400) // 3600  # seconds since first txn -> hour-of-day proxy

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

for cls, color, label in [(0, "#4C72B0", "Legitimate"), (1, "#C44E52", "Fraud")]:
    sns.kdeplot(df.loc[df["Class"] == cls, "Time"], label=label, color=color,
                fill=True, alpha=0.3, ax=axes[0])
axes[0].set_title("Raw Time distribution by class")
axes[0].legend()

sns.histplot(data=df, x="Hour", hue="Class", stat="density", common_norm=False,
             bins=24, palette=["#4C72B0", "#C44E52"], element="step", ax=axes[1])
axes[1].set_title("Hour-of-day distribution by class (density)")

plt.tight_layout()
plt.savefig(f"{FIG_DIR}/time_by_class.png", dpi=150)
plt.show()
df.drop(columns=["Hour"], inplace=True)"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 6. Takeaways for modeling

- **Severe class imbalance** (~0.17% fraud) means accuracy is meaningless; use precision, recall,
  F1, ROC-AUC, and precision-recall curves instead.
- `Amount` and `Time` are on very different scales than the PCA components `V1`-`V28` and need
  scaling before use in models like Logistic Regression.
- Several `V` features show visibly different distributions between classes (see the correlation
  heatmap) — these will carry most of the discriminative signal.
- Because fraud is so rare, the train/test split **must be stratified** on `Class`, or a random
  split could leave the test set with very few (or zero) fraud examples."""
))

nb["cells"] = cells
nbf.write(nb, "notebooks/01_eda.ipynb")
print("Wrote notebooks/01_eda.ipynb")
