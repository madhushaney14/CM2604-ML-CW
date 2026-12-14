"""
eda.py  -  Task 1: Exploratory Data Analysis
Produces summary tables (outputs/results) and figures (outputs/figures).
Run:  python src/eda.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from data_prep import (FIG_DIR, RES_DIR, RANDOM_STATE, TARGET, clean,
                       engineer_features, get_feature_lists, load_raw)

STAY, CHURN = "#257de0", "#f47230"          # colour for each class
PALETTE = {0: STAY, 1: CHURN, "No": STAY, "Yes": CHURN}
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, bbox_inches="tight")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    raw = load_raw()
    report = []
    report.append(f"Raw shape: {raw.shape}")
    report.append(f"Duplicate customerIDs: {raw['customerID'].duplicated().sum()}")
    blanks = (raw["TotalCharges"].str.strip() == "").sum()
    report.append(f"Blank TotalCharges values: {blanks}")
    report.append(f"Null values (pandas): {raw.isna().sum().sum()}")

    df = engineer_features(clean(raw))
    numeric, categorical = get_feature_lists(df)
    report.append(f"Prepared shape: {df.shape}")
    report.append(f"Rows identical once ID removed (kept): {df.duplicated().sum()}")

    # ---------- 1. Class distribution ----------
    counts = df[TARGET].value_counts().sort_index()
    report.append(f"Class counts (0=stay,1=churn): {counts.to_dict()}")
    report.append(f"Churn rate: {df[TARGET].mean():.4f}")
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.bar(["Stayed (0)", "Churned (1)"], counts.values, color=[STAY, CHURN],
           width=0.6)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 60, f"{v} ({v / counts.sum():.1%})", ha="center")
    ax.set_ylabel("Customers")
    ax.set_title("Class distribution of the target")
    save(fig, "01_class_distribution.png")

    # ---------- 2. Numeric summary + distributions ----------
    desc = df[numeric + [TARGET]].describe().T
    desc["skew"] = df[numeric + [TARGET]].skew()
    desc.round(3).to_csv(RES_DIR / "numeric_summary.csv")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, col in zip(axes, ["tenure", "MonthlyCharges", "TotalCharges"]):
        sns.histplot(data=df, x=col, hue=TARGET, palette=PALETTE, bins=30,
                     element="step", stat="density", common_norm=False, ax=ax)
        ax.set_title(f"{col} by churn")
        ax.legend(["Churned", "Stayed"], frameon=False)
    save(fig, "02_numeric_distributions.png")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, col in zip(axes, ["tenure", "MonthlyCharges", "TotalCharges"]):
        sns.boxplot(data=df, x=TARGET, y=col, hue=TARGET, palette=PALETTE,
                    legend=False, ax=ax, width=0.5)
        ax.set_xticks([0, 1], ["Stayed", "Churned"])
        ax.set_xlabel("")
        ax.set_title(col)
    save(fig, "03_numeric_boxplots.png")

    # Outliers by the IQR rule: below Q1 - 1.5*IQR or above Q3 + 1.5*IQR
    out_rows = []
    for col in numeric:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        n_out = int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())
        out_rows.append({"feature": col, "q1": q1, "q3": q3, "iqr": iqr,
                         "outliers": n_out, "skew": df[col].skew()})
    pd.DataFrame(out_rows).round(3).to_csv(RES_DIR / "outliers_iqr.csv",
                                           index=False)

    # Multicollinearity: Variance Inflation Factor, VIF_j = 1 / (1 - R_j^2),
    # where R_j^2 comes from regressing feature j on the other numerics.
    vif_cols = ["tenure", "MonthlyCharges", "TotalCharges", "NumServices",
                "NumProtection"]
    Z = df[vif_cols].astype(float)
    Z = (Z - Z.mean()) / Z.std()
    vif = {}
    for col in vif_cols:
        others = Z.drop(columns=col).values
        A = np.column_stack([np.ones(len(Z)), others])
        coef, *_ = np.linalg.lstsq(A, Z[col].values, rcond=None)
        resid = Z[col].values - A @ coef
        r2 = 1 - resid.var() / Z[col].values.var()
        vif[col] = 1 / (1 - r2)
    pd.Series(vif, name="VIF").round(2).to_csv(RES_DIR / "vif.csv")

    # Mann-Whitney U test: do churners and stayers differ on each numeric?
    tests = []
    for col in numeric:
        a, b = df.loc[df[TARGET] == 0, col], df.loc[df[TARGET] == 1, col]
        p = stats.mannwhitneyu(a, b).pvalue
        tests.append({"feature": col, "test": "Mann-Whitney U",
                      "median_stay": a.median(), "median_churn": b.median(),
                      "p_value": p})

    # ---------- 3. Categorical features: churn rate per level ----------
    rate_rows = []
    for col in categorical:
        ct = pd.crosstab(df[col], df[TARGET])
        chi2, p, _, _ = stats.chi2_contingency(ct)
        n = ct.values.sum()
        cramers_v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
        tests.append({"feature": col, "test": "Chi-square",
                      "chi2": chi2, "cramers_v": cramers_v, "p_value": p})
        g = df.groupby(col)[TARGET].agg(["mean", "count"])
        for level, r in g.iterrows():
            rate_rows.append({"feature": col, "level": level,
                              "churn_rate": r["mean"], "count": int(r["count"])})
    pd.DataFrame(rate_rows).round(4).to_csv(RES_DIR / "churn_rate_by_level.csv",
                                            index=False)
    tests_df = pd.DataFrame(tests).sort_values("p_value")
    tests_df.to_csv(RES_DIR / "statistical_tests.csv", index=False)

    key_cats = ["Contract", "InternetService", "PaymentMethod", "TechSupport",
                "OnlineSecurity", "PaperlessBilling", "SeniorCitizen",
                "Dependents", "gender"]
    fig, axes = plt.subplots(3, 3, figsize=(12, 9))
    overall = df[TARGET].mean()
    for ax, col in zip(axes.ravel(), key_cats):
        r = df.groupby(col)[TARGET].mean().sort_values()
        ax.barh([str(i) for i in r.index], r.values, color=CHURN, height=0.6)
        ax.axvline(overall, color="#666666", ls="--", lw=1)
        for i, v in enumerate(r.values):
            ax.text(v + 0.01, i, f"{v:.0%}", va="center", fontsize=8)
        ax.set_xlim(0, 0.6)
        ax.set_title(f"Churn rate by {col}")
    fig.suptitle("Churn rate per category (dashed line = overall 26.5%)")
    save(fig, "04_churn_rate_categorical.png")

    # ---------- 4. Tenure cohort view ----------
    bins = [-1, 12, 24, 48, 72]
    labels = ["0-12", "13-24", "25-48", "49-72"]
    cohort = df.groupby(pd.cut(df["tenure"], bins, labels=labels),
                        observed=True)[TARGET].mean()
    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.bar(cohort.index.astype(str), cohort.values, color=CHURN, width=0.6)
    for i, v in enumerate(cohort.values):
        ax.text(i, v + 0.01, f"{v:.0%}", ha="center")
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Churn rate")
    ax.set_title("Churn falls sharply with tenure")
    save(fig, "05_churn_by_tenure_band.png")
    cohort.to_csv(RES_DIR / "churn_by_tenure_band.csv")

    # ---------- 5. Correlation heatmap (numeric + target) ----------
    corr = df[numeric + [TARGET]].corr()
    corr.round(3).to_csv(RES_DIR / "correlation.csv")
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
                center=0, ax=ax, linewidths=1, linecolor="white")
    ax.set_title("Pearson correlation (numeric features)")
    save(fig, "06_correlation_heatmap.png")

    # ---------- 6. Tenure vs MonthlyCharges scatter ----------
    fig, ax = plt.subplots(figsize=(6, 3.4))
    smp = df.sample(2000, random_state=RANDOM_STATE)
    for cls, colr, lab in [(0, STAY, "Stayed"), (1, CHURN, "Churned")]:
        s = smp[smp[TARGET] == cls]
        ax.scatter(s["tenure"], s["MonthlyCharges"], s=12, alpha=0.6, c=colr,
                   edgecolor="white", linewidth=0.3, label=lab)
    ax.set_xlabel("tenure")
    ax.set_ylabel("MonthlyCharges")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1),
              markerscale=2)
    ax.set_title("Churners cluster at low tenure + high monthly charge")
    save(fig, "07_tenure_vs_monthly.png")

    # ---------- 7. Unsupervised view: PCA + K-Means segments ----------
    X = pd.get_dummies(df.drop(columns=[TARGET]), drop_first=True).astype(float)
    Xs = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    Z = pca.fit_transform(Xs)
    inertias = []
    for k in range(2, 9):
        inertias.append(KMeans(k, n_init=10, random_state=RANDOM_STATE)
                        .fit(Xs).inertia_)
    km = KMeans(n_clusters=4, n_init=10, random_state=RANDOM_STATE).fit(Xs)
    df_seg = df.assign(segment=km.labels_)
    seg = df_seg.groupby("segment").agg(
        customers=(TARGET, "size"), churn_rate=(TARGET, "mean"),
        tenure=("tenure", "median"), monthly=("MonthlyCharges", "median"))
    seg.round(3).to_csv(RES_DIR / "kmeans_segments.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(range(2, 9), inertias, marker="o", color=STAY, lw=2)
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Inertia (within-cluster SS)")
    axes[0].set_title("K-Means elbow curve")
    for cls, colr, lab in [(0, STAY, "Stayed"), (1, CHURN, "Churned")]:
        m = df[TARGET].values == cls
        axes[1].scatter(Z[m, 0], Z[m, 1], s=5, alpha=0.4, c=colr, label=lab)
    axes[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} var)")
    axes[1].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%} var)")
    axes[1].set_title("PCA projection coloured by churn")
    axes[1].legend(frameon=False, markerscale=3)
    save(fig, "08_unsupervised_pca_kmeans.png")
    report.append(f"PCA variance PC1+PC2: "
                  f"{pca.explained_variance_ratio_[:2].sum():.3f}")

    (RES_DIR / "eda_summary.txt").write_text("\n".join(report))
    print("\n".join(report))
    print(tests_df.round(4).to_string())
    print(seg.round(3))
    print(cohort)


if __name__ == "__main__":
    main()
