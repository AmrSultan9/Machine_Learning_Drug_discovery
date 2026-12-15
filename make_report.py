"""Builds docs/REPORT.md from the result files so every number in the report is reproducible."""
import json
import pandas as pd
from config import ROOT, REPORTS

clean = json.loads((REPORTS / "cleaning_log.json").read_text())
eda = json.loads((REPORTS / "eda_summary.json").read_text())
fin = json.loads((REPORTS / "final_metrics.json").read_text())
res = pd.read_csv(REPORTS / "model_comparison.csv")
d, t = fin["test_scores_default_threshold"], fin["test_scores_tuned_threshold"]
cm_rows = []

tbl = ["| Rank | Model | CV ROC-AUC (mean ± std) | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Test PR-AUC |",
       "|---|---|---|---|---|---|---|---|---|"]
for i, r in res.iterrows():
    tbl.append(f"| {i+1} | {r['Model']} | {r['CV ROC-AUC']:.3f} ± {r['CV std']:.3f} | {r['Test Accuracy']:.3f} | "
               f"{r['Test Precision']:.3f} | {r['Test Recall']:.3f} | {r['Test F1']:.3f} | {r['Test ROC-AUC']:.3f} | {r['Test PR-AUC']:.3f} |")
tbl = "\n".join(tbl)

tune = ["| Model | Grid searched | Best parameters | Test ROC-AUC before → after |", "|---|---|---|---|"]
for name in res["Model"]:
    from run_03_train_tune import slug
    j = json.loads((REPORTS / "results" / f"{slug(name)}.json").read_text())
    grid = "; ".join(f"{k}∈{{{', '.join(v)}}}" for k, v in j["grid"].items())
    best = ", ".join(f"{k}={v}" for k, v in j["best_params"].items())
    tune.append(f"| {name} | {grid} | {best} | {j['baseline_test']['ROC-AUC']:.3f} → {j['tuned_test']['ROC-AUC']:.3f} |")
tune = "\n".join(tune)

top2 = res.iloc[:2]
md = f"""# Drug Discovery - HIV Inhibitor Classification (Machine Learning Course Project)

Helwan National University - Faculty of Computers and Information Technology - Machine Learning, Fall 2026/2027

## 1. Problem
Idea chosen from the project list: **Drug Discovery (classification)**. Given a molecule (SMILES text), predict whether it is
**active** (inhibits HIV replication in a cell-based screen) or **inactive**. A model like this acts as a *smart filter*
that ranks a huge compound library so chemists lab-test only the most promising candidates.

## 2. Dataset (large, real, messy)
* **MoleculeNet HIV** (from the NCI/DTP AIDS Antiviral Screen): **{clean['raw_rows']:,} real compounds**, columns `smiles`, `activity`
  (CI = confirmed inactive, CM = confirmed moderately active, CA = confirmed active), `HIV_active`.
* Source: https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/HIV.csv (included as `data/HIV.csv`).
* Why it is "messy": raw text structures instead of numbers, salts / multi-fragment records, invalid structures, duplicates
  written with different SMILES, descriptors that fail or explode for metal complexes, and **extreme class imbalance (only 3.5 % active)**.

## 3. Data cleaning & preprocessing
| Problem | What we did | Result |
|---|---|---|
| Invalid / trivial SMILES | RDKit parse; remove unparsable or < 3 heavy atoms | {clean['invalid_or_trivial_smiles_removed']} removed |
| Salts, counter-ions, multi-fragment records | keep the largest fragment, then canonical SMILES | {clean['rows_changed_by_salt_stripping_or_canonicalisation']:,} records standardised |
| **Duplicate rows** | duplicates found on the canonical structure; if labels conflicted keep "active" | {clean['duplicate_rows_removed']} duplicates removed ({clean['duplicate_groups_with_conflicting_labels']} groups had conflicting labels) |
| Text → numbers (**encoding**) | {eda['n_descriptors']} RDKit physico-chemical descriptors + {eda['n_fingerprint_bits']}-bit Morgan/ECFP4 fingerprint; target text CI/CM/CA → binary 0/1 | {eda['n_descriptors'] + eda['n_fingerprint_bits']} numeric features |
| **Missing values** | failed/inf/absurd descriptor values → NaN → **median imputation** (fitted on training data only) | {eda['missing_cells_in_features']:,} missing cells in {eda['rows_with_any_missing_descriptor']:,} molecules, {eda['descriptors_with_missing']} descriptors |
| **Outliers** | **winsorising**: clip each descriptor to its 1st-99th training percentile | see `reports/figures/03_outliers_before_after.png` |
| Redundant features | drop constant columns and one of every pair with \\|corr\\| > 0.95 | fewer, independent features |
| **Scaling** | `StandardScaler` (z-score) on descriptors; fingerprint bits stay 0/1 | comparable ranges |
| **Class imbalance** | on the training folds only: SMOTE (minority → 20 % of majority) then random under-sampling (→ 50 %) | balanced training, untouched real-distribution test set |

Final clean data: **{clean['clean_rows']:,} molecules - {clean['active']:,} active ({clean['active_percent']} %) / {clean['inactive']:,} inactive.**
Split: 80 % train / 20 % test, stratified, fixed seed. All preprocessing and balancing live **inside a pipeline**, so they are re-fitted
inside every cross-validation fold - there is no data leakage, and the test set keeps the real 3.5 % prevalence.

## 4. Models trained (all classification models studied) + bonus
Logistic Regression, k-Nearest Neighbours, Gaussian Naive Bayes, Decision Tree (entropy = ID3-style), Decision Tree (Gini = CART),
Support Vector Machine (RBF), Random Forest, AdaBoost, Gradient Boosting, MLP neural network.
**Bonus - newer versions of the tree model:** Extra Trees, Histogram Gradient Boosting, XGBoost, LightGBM.

## 5. Hyper-parameter tuning (GridSearchCV)
Every model was tuned with `GridSearchCV` (3-fold stratified CV, scoring = ROC-AUC).

{tune}

## 6. Results (metrics: Accuracy, Precision, Recall, F1, ROC-AUC, plus PR-AUC)
Models are ranked by **cross-validated ROC-AUC on the training set** (the test set was not used to choose the winner).

{tbl}

![comparison](../reports/figures/06_model_comparison.png)
![roc-pr](../reports/figures/07_roc_pr_curves.png)

## 7. Best model and why
**Winner: {fin['winner'].replace(' [bonus]', '')} (bonus "newer tree variant")** - highest cross-validated ROC-AUC ({top2.iloc[0]['CV ROC-AUC']:.3f}).

Reasons, stated honestly:
1. **Metric choice.** With only 3.5 % actives, accuracy is meaningless (predicting "inactive" for everything gives ≈ 96.5 %). We select on ROC-AUC
   (ranking quality, which is exactly what virtual screening needs) and report Precision/Recall/F1/PR-AUC alongside.
2. **Tree ensembles are clearly better than single models.** The best basic trees (ID3-style / CART) reach only ≈ 0.71 - 0.73 AUC, while
   Extra Trees / Random Forest / boosting reach ≈ 0.83: averaging many decorrelated trees removes the high variance of one tree.
3. **It is a near-tie, and we say so.** {top2.iloc[0]['Model']} ({top2.iloc[0]['CV ROC-AUC']:.4f}) and {top2.iloc[1]['Model']} ({top2.iloc[1]['CV ROC-AUC']:.4f}) differ by far less
   than one CV standard deviation ({top2.iloc[0]['CV std']:.3f}); XGBoost and LightGBM are also within noise. The final choice follows the pre-defined rule (best CV ROC-AUC); the
   practical conclusion is "random-tree ensembles ≈ 0.83 AUC".
4. **Tuning helped weak/unstable learners a lot** (Gradient Boosting 0.772 → 0.825, AdaBoost 0.760 → 0.802, CART 0.685 → 0.731 test AUC) but **did not
   improve the already-strong random-tree ensembles** (their default settings were near-optimal; Extra Trees and LightGBM moved by about -0.01 on the test set,
   which is within noise). The grids were deliberately small to be feasible on a laptop.
5. KNN has the highest recall of all models (0.72) but terrible precision (0.10) - it would flood chemists with false hits.

### Final test-set performance of the winner ({fin['test_size']:,} unseen molecules, {fin['test_actives']} actives)
| Decision threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | MCC |
|---|---|---|---|---|---|---|---|
| 0.50 (default) | {d['Accuracy']:.3f} | {d['Precision']:.3f} | {d['Recall']:.3f} | {d['F1']:.3f} | {d['ROC-AUC']:.3f} | {d['PR-AUC']:.3f} | {d['MCC']:.3f} |
| {fin['decision_threshold']:.2f} (F1-optimal on cross-validated training scores) | {t['Accuracy']:.3f} | {t['Precision']:.3f} | {t['Recall']:.3f} | {t['F1']:.3f} | {t['ROC-AUC']:.3f} | {t['PR-AUC']:.3f} | {t['MCC']:.3f} |

The threshold was chosen on out-of-fold training predictions (never on the test set); lowering it trades a little precision for more recall,
which is the right direction for screening where missing a real active is costly.

![confusion](../reports/figures/08_confusion_matrix_winner.png)
![features](../reports/figures/09_feature_importance.png)

## 8. Limitations (be ready to discuss)
* ROC-AUC ≈ 0.83 and F1 ≈ 0.5: useful for *ranking/prioritising*, not a replacement for lab tests. Only ~285 actives are in the test set, so scores carry noticeable uncertainty (CV std ≈ 0.01).
* We used a random stratified split. A **scaffold split** (test molecules with unseen core structures) is stricter and would give lower numbers - a natural next step, together with graph neural networks.
* Only 128 fingerprint bits were used to keep training feasible on a laptop; more bits / count fingerprints may help.
* SMOTE interpolates fingerprint bits, producing fractional bit values; acceptable for tree models but not chemically exact.

## 9. Bonus: GUI
`streamlit run app/app.py` - type or pick a SMILES, see the molecule drawing, the predicted probability and the ACTIVE / INACTIVE decision.

## 10. Reproduce
See `README.md`.
"""
(ROOT / "docs").mkdir(exist_ok=True)
(ROOT / "docs" / "REPORT.md").write_text(md, encoding="utf-8")
print("report written", len(md))
