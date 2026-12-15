"""Compare all tuned models, choose the winner, tune its decision threshold, save final model + figures."""
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (ConfusionMatrixDisplay, roc_curve, precision_recall_curve, classification_report)
from sklearn.model_selection import cross_val_predict, StratifiedKFold

from config import MODELS, REPORTS, FIGURES, RANDOM_STATE, CV_FOLDS
from preprocessing import load_split
from features import DESC_NAMES, FP_NAMES
from evaluate import scores, best_f1_threshold
from run_03_train_tune import slug, ALL_MODELS

warnings.filterwarnings("ignore")
rows, tuned_models = [], {}
for name in ALL_MODELS:
    f = REPORTS / "results" / f"{slug(name)}.json"
    if not f.exists():
        print("missing results for", name); continue
    r = json.loads(f.read_text())
    tuned_models[name] = joblib.load(MODELS / f"{slug(name)}.joblib")
    row = {"Model": name, "Bonus": r["bonus"], "CV ROC-AUC": r["cv_roc_auc_mean"], "CV std": r["cv_roc_auc_std"]}
    row.update({f"Test {k}": v for k, v in r["tuned_test"].items()})
    row.update({"Baseline Test ROC-AUC": r["baseline_test"]["ROC-AUC"], "Baseline Test F1": r["baseline_test"]["F1"],
                "Best params": json.dumps(r["best_params"])})
    rows.append(row)

res = pd.DataFrame(rows).sort_values("CV ROC-AUC", ascending=False).reset_index(drop=True)
res.to_csv(REPORTS / "model_comparison.csv", index=False)
winner = res.loc[0, "Model"]
print(res[["Model", "CV ROC-AUC", "Test ROC-AUC", "Test F1", "Test Recall", "Test Precision"]].round(3).to_string())
print("\nWINNER:", winner)

X_tr, X_te, y_tr, y_te, _, _ = load_split()

# ---- bar chart: baseline vs tuned ----------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6))
ypos = np.arange(len(res))
ax.barh(ypos - 0.2, res["Baseline Test ROC-AUC"], 0.4, label="baseline (default params)", color="#9ecae1")
ax.barh(ypos + 0.2, res["Test ROC-AUC"], 0.4, label="tuned (GridSearchCV)", color="#08519c")
ax.set_yticks(ypos); ax.set_yticklabels(res["Model"]); ax.invert_yaxis(); ax.set_xlim(0.5, 1)
ax.set_xlabel("Test ROC-AUC"); ax.set_title("All models: baseline vs GridSearchCV-tuned"); ax.legend()
plt.tight_layout(); plt.savefig(FIGURES / "06_model_comparison.png", dpi=130); plt.close()

# ---- ROC and PR curves of all tuned models ---------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(15, 6))
for name, m in tuned_models.items():
    s = m.predict_proba(X_te)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(X_te)
    fpr, tpr, _ = roc_curve(y_te, s); p, r_, _ = precision_recall_curve(y_te, s)
    lw = 3 if name == winner else 1
    ax[0].plot(fpr, tpr, lw=lw, label=name); ax[1].plot(r_, p, lw=lw, label=name)
ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set_title("ROC curves (test set)"); ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR")
ax[1].axhline(y_te.mean(), color="k", ls="--"); ax[1].set_title("Precision-Recall curves (test set)")
ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(FIGURES / "07_roc_pr_curves.png", dpi=130); plt.close()

# ---- winner: threshold tuned on OUT-OF-FOLD training scores, then ONE evaluation on test ----
best = tuned_models[winner]
method = "predict_proba" if hasattr(best, "predict_proba") else "decision_function"
oof = cross_val_predict(best, X_tr, y_tr, cv=StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE),
                        method=method, n_jobs=1)
oof = oof[:, 1] if oof.ndim == 2 else oof
thr, oof_f1 = best_f1_threshold(y_tr, oof)
default_scores, s_te = scores(best, X_te, y_te)
tuned_thr_scores, _ = scores(best, X_te, y_te, threshold=thr)
pred = (s_te >= thr).astype(int)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ConfusionMatrixDisplay.from_predictions(y_te, (s_te >= (0.5 if method == "predict_proba" else 0)).astype(int), ax=ax[0],
                                        display_labels=["inactive", "active"], colorbar=False)
ax[0].set_title(f"{winner}\nthreshold = default")
ConfusionMatrixDisplay.from_predictions(y_te, pred, ax=ax[1], display_labels=["inactive", "active"], colorbar=False)
ax[1].set_title(f"threshold = {thr:.2f} (tuned on CV)")
plt.tight_layout(); plt.savefig(FIGURES / "08_confusion_matrix_winner.png", dpi=130); plt.close()

# ---- feature importance (if the winner exposes it) -------------------------------------------
clf = best.named_steps["clf"]
if hasattr(clf, "feature_importances_"):
    prep = best.named_steps["prep"]
    keep = prep.named_transformers_["desc"].named_steps["filter"].keep_
    names = [DESC_NAMES[i] for i in keep] + FP_NAMES
    imp = pd.Series(clf.feature_importances_, index=names).sort_values(ascending=False).head(20)
    imp[::-1].plot.barh(figsize=(8, 7), color="#08519c"); plt.title(f"Top-20 feature importances - {winner}")
    plt.tight_layout(); plt.savefig(FIGURES / "09_feature_importance.png", dpi=130); plt.close()
    imp.to_csv(REPORTS / "top_features.csv")

joblib.dump({"pipeline": best, "threshold": thr, "model_name": winner, "score_method": method},
            MODELS / "final_model.joblib", compress=3)

final = {"winner": winner, "decision_threshold": thr, "oof_f1_at_threshold": oof_f1,
         "test_scores_default_threshold": default_scores, "test_scores_tuned_threshold": tuned_thr_scores,
         "test_size": int(len(y_te)), "test_actives": int(y_te.sum()),
         "classification_report": classification_report(y_te, pred, target_names=["inactive", "active"], output_dict=True)}
(REPORTS / "final_metrics.json").write_text(json.dumps(final, indent=2))
print(json.dumps({k: final[k] for k in ["winner", "decision_threshold", "test_scores_default_threshold",
                                         "test_scores_tuned_threshold"]}, indent=2))
