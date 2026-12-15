"""
train_evaluate.py  -  Task 2: KNN, Logistic Regression and Random Forest
Experimental settings for each model:
  Setting A (baseline): scikit-learn default hyperparameters
  Setting B (tuned):    GridSearchCV, 5-fold stratified CV, optimising F1
  Setting C (tuned + threshold): Setting B with the decision threshold
                        chosen by cross-validation instead of the fixed 0.5
All models are evaluated once on the same held-out 20% test set.
Extra analyses: feature-set ablation, bootstrap confidence intervals,
McNemar's test between the best two models, and a fairness audit.
Run:  python src/train_evaluate.py
"""
import json
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_predict, cross_val_score,
                                     cross_validate, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder,
                                   StandardScaler)

from data_prep import (FIG_DIR, RES_DIR, RANDOM_STATE, SKEWED_FEATURES,
                       TARGET, get_feature_lists, load_prepared,
                       select_features)

COLORS = {"KNN": "#257de0", "Logistic Regression": "#f47230",
          "Random Forest": "#00b894"}
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9})
# Silence a library notice that does not affect results: undefined precision
# for grid points that predict no churners at all (e.g. C=0.001).
warnings.filterwarnings("ignore", message=".*ill-defined.*")
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


# ------------------------------------------------------------------ helpers
def make_preprocessor(numeric, categorical, scale):
    """One-hot encode categoricals; standardise numerics only if `scale`.
    KNN (distance-based) and Logistic Regression (gradient-based, penalised)
    need scaling; Random Forest splits on thresholds so it does not.
    Right-skewed TotalCharges gets log(1 + x) before scaling so a few very
    large values do not dominate distances or coefficients."""
    ohe = OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                        sparse_output=False)
    if not scale:
        return ColumnTransformer([("num", "passthrough", numeric),
                                  ("cat", ohe, categorical)])
    skewed = [c for c in numeric if c in SKEWED_FEATURES]
    plain = [c for c in numeric if c not in SKEWED_FEATURES]
    log_scale = Pipeline([("log", FunctionTransformer(np.log1p,
                                                      feature_names_out="one-to-one")),
                          ("scale", StandardScaler())])
    return ColumnTransformer([("num", StandardScaler(), plain),
                              ("skew", log_scale, skewed),
                              ("cat", ohe, categorical)])


def best_threshold(model, X, y):
    """Pick the probability cut-off that maximises F1 on out-of-fold
    cross-validated predictions of the TRAINING set (never the test set)."""
    oof = cross_val_predict(model, X, y, cv=CV, method="predict_proba",
                            n_jobs=-1)[:, 1]
    grid = np.round(np.arange(0.10, 0.91, 0.01), 2)
    scores = [f1_score(y, (oof >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmax(scores))])


def bootstrap_ci(y_true, proba, pred, n=1000, seed=RANDOM_STATE):
    """95% bootstrap confidence intervals for test-set F1 and ROC-AUC."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    f1s, aucs = [], []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        f1s.append(f1_score(y_true[idx], pred[idx]))
        aucs.append(roc_auc_score(y_true[idx], proba[idx]))
    return (np.percentile(f1s, [2.5, 97.5]), np.percentile(aucs, [2.5, 97.5]))


def evaluate(model, X_test, y_test, threshold=0.5):
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {
        "accuracy": accuracy_score(y_test, pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
        "pr_auc": average_precision_score(y_test, proba),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }, proba


def build_models(numeric, categorical):
    scaled = make_preprocessor(numeric, categorical, scale=True)
    unscaled = make_preprocessor(numeric, categorical, scale=False)

    models = {
        "KNN": {
            "pipe": Pipeline([("prep", scaled),
                              ("clf", KNeighborsClassifier())]),
            "grid": {"clf__n_neighbors": list(range(3, 102, 2)),
                     "clf__weights": ["uniform", "distance"],
                     "clf__p": [1, 2]},          # 1=Manhattan, 2=Euclidean
        },
        "Logistic Regression": {
            "pipe": Pipeline([("prep", scaled),
                              ("clf", LogisticRegression(
                                  max_iter=5000, random_state=RANDOM_STATE))]),
            "grid": {"clf__C": [0.001, 0.01, 0.1, 1, 10, 100],
                     # l1_ratio 1 = L1 (lasso), 0 = L2 (ridge); newer
                     # scikit-learn replaced the old `penalty` option
                     "clf__l1_ratio": [1.0, 0.0],
                     "clf__solver": ["liblinear"],
                     "clf__class_weight": [None, "balanced"]},
        },
        "Random Forest": {
            "pipe": Pipeline([("prep", unscaled),
                              ("clf", RandomForestClassifier(
                                  random_state=RANDOM_STATE, n_jobs=-1))]),
            "grid": {"clf__n_estimators": [300],
                     "clf__max_depth": [None, 6, 8, 10, 14],
                     "clf__min_samples_leaf": [1, 5, 10, 20],
                     "clf__max_features": ["sqrt", 0.3, 0.5],
                     "clf__class_weight": [None, "balanced",
                                           "balanced_subsample"]},
        },
    }
    return models


# --------------------------------------------------------------------- main
def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_prepared()
    # Final feature set: original + engineered features, gender excluded
    X, y = select_features(df), df[TARGET]
    numeric, categorical = get_feature_lists(X)
    print(f"{X.shape[1]} input features: {list(X.columns)}")

    # Stratified split keeps the 26.5% churn rate in both parts.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    print(f"Train {X_train.shape}, churn {y_train.mean():.3f} | "
          f"Test {X_test.shape}, churn {y_test.mean():.3f}")

    models = build_models(numeric, categorical)
    rows, probas, fitted, best_params, cv_rows = [], {}, {}, {}, []
    thresholds, preds_b = {}, {}

    for name, spec in models.items():
        # ---------- Setting A: defaults ----------
        t0 = time.time()
        base = spec["pipe"].fit(X_train, y_train)
        m, _ = evaluate(base, X_test, y_test)
        rows.append({"model": name, "setting": "A: default", **m,
                     "fit_seconds": round(time.time() - t0, 2)})

        # ---------- Setting B: grid search ----------
        t0 = time.time()
        gs = GridSearchCV(spec["pipe"], spec["grid"], cv=CV,
                          scoring={"f1": "f1", "roc_auc": "roc_auc",
                                   "recall": "recall",
                                   "precision": "precision"},
                          refit="f1", n_jobs=-1, return_train_score=True)
        gs.fit(X_train, y_train)
        secs = round(time.time() - t0, 1)
        m, proba = evaluate(gs.best_estimator_, X_test, y_test)
        rows.append({"model": name, "setting": "B: tuned", **m,
                     "fit_seconds": secs})
        preds_b[name] = (proba >= 0.5).astype(int)

        # ---------- Setting C: tuned model + CV-chosen threshold ----------
        thr = best_threshold(gs.best_estimator_, X_train, y_train)
        thresholds[name] = thr
        m, _ = evaluate(gs.best_estimator_, X_test, y_test, threshold=thr)
        rows.append({"model": name, "setting": f"C: tuned, threshold {thr:.2f}",
                     **m, "fit_seconds": secs})
        probas[name] = proba
        fitted[name] = gs.best_estimator_
        best_params[name] = {k.replace("clf__", ""): v
                             for k, v in gs.best_params_.items()}
        i = gs.best_index_
        cv_rows.append({
            "model": name, "combinations": len(gs.cv_results_["params"]),
            "cv_f1_mean": gs.cv_results_["mean_test_f1"][i],
            "cv_f1_std": gs.cv_results_["std_test_f1"][i],
            "cv_roc_auc_mean": gs.cv_results_["mean_test_roc_auc"][i],
            "cv_recall_mean": gs.cv_results_["mean_test_recall"][i],
            "cv_precision_mean": gs.cv_results_["mean_test_precision"][i],
            "train_f1_mean": gs.cv_results_["mean_train_f1"][i],
            "search_seconds": secs})
        pd.DataFrame(gs.cv_results_).to_csv(
            RES_DIR / f"cv_results_{name.replace(' ', '_')}.csv", index=False)
        print(f"{name}: best {best_params[name]}  (search {secs}s)")

    results = pd.DataFrame(rows)
    results.round(4).to_csv(RES_DIR / "test_results.csv", index=False)
    pd.DataFrame(cv_rows).round(4).to_csv(RES_DIR / "cv_summary.csv",
                                          index=False)
    (RES_DIR / "best_params.json").write_text(
        json.dumps(best_params, indent=2, default=str))
    (RES_DIR / "thresholds.json").write_text(json.dumps(thresholds, indent=2))

    # ---------- Bootstrap 95% confidence intervals (Setting B) ----------
    ci_rows = []
    for name in models:
        f1_ci, auc_ci = bootstrap_ci(y_test, probas[name], preds_b[name])
        ci_rows.append({"model": name,
                        "f1_low": f1_ci[0], "f1_high": f1_ci[1],
                        "roc_auc_low": auc_ci[0], "roc_auc_high": auc_ci[1]})
    pd.DataFrame(ci_rows).round(4).to_csv(RES_DIR / "bootstrap_ci.csv",
                                          index=False)

    # ---------- McNemar's test: tuned RF vs tuned LR on the test set ------
    # Compares the customers each model gets wrong. b = RF right & LR wrong,
    # c = RF wrong & LR right. Exact binomial version of the test.
    rf_ok = preds_b["Random Forest"] == y_test.values
    lr_ok = preds_b["Logistic Regression"] == y_test.values
    b, c = int((rf_ok & ~lr_ok).sum()), int((~rf_ok & lr_ok).sum())
    p_mc = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    mcnemar = {"rf_right_lr_wrong": b, "rf_wrong_lr_right": c,
               "p_value": p_mc}
    (RES_DIR / "mcnemar_rf_vs_lr.json").write_text(json.dumps(mcnemar,
                                                              indent=2))

    # ---------- Feature-set ablation (tuned hyperparameters, 5-fold CV) ----
    # Shows what feature engineering and dropping gender each contribute.
    abl = []
    feature_sets = {
        "Original features (incl. gender)":
            select_features(df, engineered=False, drop_sensitive=False),
        "Original + engineered (incl. gender)":
            select_features(df, engineered=True, drop_sensitive=False),
        "Original + engineered, gender removed (final)":
            select_features(df, engineered=True, drop_sensitive=True),
    }
    for fs_name, Xfs in feature_sets.items():
        Xfs_train = Xfs.loc[X_train.index]
        num_fs, cat_fs = get_feature_lists(Xfs)
        for name in models:
            scale = name != "Random Forest"
            pipe = Pipeline([
                ("prep", make_preprocessor(num_fs, cat_fs, scale=scale)),
                ("clf", clone(fitted[name].named_steps["clf"]))])
            s = cross_val_score(pipe, Xfs_train, y_train, cv=CV, scoring="f1",
                                n_jobs=-1)
            abl.append({"feature_set": fs_name, "model": name,
                        "n_features": Xfs.shape[1],
                        "cv_f1_mean": s.mean(), "cv_f1_std": s.std()})
    abl_df = pd.DataFrame(abl)
    abl_df.round(4).to_csv(RES_DIR / "feature_ablation.csv", index=False)

    # ---------- 5-fold CV of baseline models (variance of Setting A) ------
    base_cv = []
    for name, spec in models.items():
        s = cross_validate(spec["pipe"], X_train, y_train, cv=CV,
                           scoring=["f1", "roc_auc"], n_jobs=-1)
        base_cv.append({"model": name,
                        "cv_f1_mean": s["test_f1"].mean(),
                        "cv_f1_std": s["test_f1"].std(),
                        "cv_roc_auc_mean": s["test_roc_auc"].mean()})
    pd.DataFrame(base_cv).round(4).to_csv(RES_DIR / "cv_baseline.csv",
                                          index=False)

    # ================================================================ plots
    names = list(models)

    # 1. Baseline vs tuned comparison
    metrics = ["recall", "precision", "f1", "roc_auc", "pr_auc"]
    results_ab = results[results.setting.isin(["A: default", "B: tuned"])]
    fig, axes = plt.subplots(1, len(metrics), figsize=(13, 3.2), sharey=True)
    for ax, met in zip(axes, metrics):
        a = results_ab[results_ab.setting == "A: default"].set_index("model")[met]
        b = results_ab[results_ab.setting == "B: tuned"].set_index("model")[met]
        x = np.arange(len(names))
        ax.bar(x - 0.2, a[names], 0.38, color="#c9c9c9", label="A: default")
        ax.bar(x + 0.2, b[names], 0.38,
               color=[COLORS[n] for n in names], label="B: tuned")
        for xi, v in zip(x + 0.2, b[names]):
            ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
        ax.set_xticks(x, ["KNN", "LR", "RF"])
        ax.set_title(met.upper().replace("_", "-"))
        ax.set_ylim(0, 1)
    fig.suptitle("Test-set metrics: Setting A default (grey) vs "
                 "Setting B tuned (colour)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "09_default_vs_tuned.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Confusion matrices of tuned models
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    for ax, name in zip(axes, names):
        r = results[(results.model == name) & (results.setting == "B: tuned")]
        cm = np.array([[r.tn.item(), r.fp.item()], [r.fn.item(), r.tp.item()]])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, v, ha="center", va="center",
                    color="white" if v > cm.max() / 2 else "#191919",
                    fontsize=11)
        ax.set_xticks([0, 1], ["Pred stay", "Pred churn"])
        ax.set_yticks([0, 1], ["Actual stay", "Actual churn"])
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "10_confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)

    # 3. ROC and Precision-Recall curves
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name in names:
        fpr, tpr, _ = roc_curve(y_test, probas[name])
        auc = roc_auc_score(y_test, probas[name])
        axes[0].plot(fpr, tpr, lw=2, color=COLORS[name],
                     label=f"{name} (AUC {auc:.3f})")
        p, r, _ = precision_recall_curve(y_test, probas[name])
        ap = average_precision_score(y_test, probas[name])
        axes[1].plot(r, p, lw=2, color=COLORS[name],
                     label=f"{name} (AP {ap:.3f})")
    axes[0].plot([0, 1], [0, 1], ls="--", color="#999999", lw=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate",
                title="ROC curves (tuned models)")
    axes[1].axhline(y_test.mean(), ls="--", color="#999999", lw=1)
    axes[1].set(xlabel="Recall", ylabel="Precision",
                title="Precision-Recall curves (tuned models)")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "11_roc_pr_curves.png", bbox_inches="tight")
    plt.close(fig)

    # 4. KNN: effect of k (from the grid search, best weights/p fixed)
    knn_cv = pd.read_csv(RES_DIR / "cv_results_KNN.csv")
    bp = best_params["KNN"]
    sub = knn_cv[(knn_cv.param_clf__weights == bp["weights"]) &
                 (knn_cv.param_clf__p == bp["p"])].sort_values(
                     "param_clf__n_neighbors")
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.plot(sub.param_clf__n_neighbors, sub.mean_train_f1, lw=2,
            color="#999999", label="Training F1")
    ax.plot(sub.param_clf__n_neighbors, sub.mean_test_f1, lw=2,
            color=COLORS["KNN"], label="Validation F1 (5-fold CV)")
    ax.axvline(bp["n_neighbors"], ls="--", color="#666666", lw=1)
    ax.set(xlabel="k (number of neighbours)", ylabel="F1",
           title="KNN bias-variance trade-off over k")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "12_knn_k_curve.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Logistic regression coefficients (interpretability)
    lr = fitted["Logistic Regression"]
    feat = lr.named_steps["prep"].get_feature_names_out()
    coefs = pd.Series(lr.named_steps["clf"].coef_[0], index=feat)
    coefs.index = coefs.index.str.replace(r"^(num|skew|cat)__", "", regex=True)
    coefs.sort_values().to_csv(RES_DIR / "lr_coefficients.csv")
    top = coefs[coefs.abs().sort_values(ascending=False).index[:14]]
    top = top.sort_values()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(top.index, top.values,
            color=[COLORS["Logistic Regression"] if v > 0 else "#257de0"
                   for v in top.values], height=0.6)
    ax.axvline(0, color="#666666", lw=1)
    ax.set_title("LR coefficients (log-odds; +ve raises churn risk)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "13_lr_coefficients.png", bbox_inches="tight")
    plt.close(fig)

    # 6. Random forest permutation importance on the test set
    rf = fitted["Random Forest"]
    pi = permutation_importance(rf, X_test, y_test, scoring="roc_auc",
                                n_repeats=10, random_state=RANDOM_STATE,
                                n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=X_test.columns).sort_values()
    imp.to_csv(RES_DIR / "rf_permutation_importance.csv")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(imp.index, imp.values, color=COLORS["Random Forest"], height=0.6)
    ax.set_title("RF permutation importance (drop in ROC-AUC)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "14_rf_permutation_importance.png",
                bbox_inches="tight")
    plt.close(fig)

    # 7. Feature-set ablation chart
    fig, ax = plt.subplots(figsize=(7, 3.4))
    fs_names = list(feature_sets)
    shades = ["#c9c9c9", "#8fb8ea", "#257de0"]
    x = np.arange(len(names))
    for i, (fs_name, shade) in enumerate(zip(fs_names, shades)):
        vals = abl_df[abl_df.feature_set == fs_name].set_index("model")
        ax.bar(x + (i - 1) * 0.26, vals.loc[names, "cv_f1_mean"], 0.25,
               yerr=vals.loc[names, "cv_f1_std"], color=shade, label=fs_name,
               capsize=3)
    ax.set_xticks(x, names)
    ax.set_ylim(0.5, 0.7)
    ax.set_ylabel("5-fold CV F1")
    ax.set_title("Feature-set ablation (tuned hyperparameters)")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "15_feature_ablation.png", bbox_inches="tight")
    plt.close(fig)

    # 8. Fairness audit: recall / FPR per group for each tuned model.
    # gender is not a model input, but is kept aside to audit outcomes.
    fair = []
    audit = df.loc[X_test.index]
    for name in names:
        pred = (probas[name] >= 0.5).astype(int)
        for col in ["gender", "SeniorCitizen"]:
            for g in audit[col].unique():
                m = (audit[col] == g).values
                yt, yp = y_test.values[m], pred[m]
                tn, fp, fn, tp = confusion_matrix(yt, yp).ravel()
                fair.append({"model": name, "attribute": col, "group": g,
                             "n": int(m.sum()), "actual_churn": yt.mean(),
                             "predicted_churn": yp.mean(),
                             "recall": tp / (tp + fn),
                             "false_positive_rate": fp / (fp + tn)})
    pd.DataFrame(fair).round(4).to_csv(RES_DIR / "fairness_check.csv",
                                       index=False)

    print(results.round(4).to_string())
    print(pd.DataFrame(cv_rows).round(4).to_string())
    print(pd.DataFrame(base_cv).round(4).to_string())
    print(json.dumps(best_params, indent=1, default=str))
    print(thresholds)
    print(pd.DataFrame(ci_rows).round(4).to_string())
    print(mcnemar)
    print(abl_df.round(4).to_string())


if __name__ == "__main__":
    main()
