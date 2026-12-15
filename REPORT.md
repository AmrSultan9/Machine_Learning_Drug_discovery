# Drug Discovery - HIV Inhibitor Classification (Machine Learning Course Project)

Helwan National University - Faculty of Computers and Information Technology - Machine Learning, Fall 2026/2027

## 1. Problem
Idea chosen from the project list: **Drug Discovery (classification)**. Given a molecule (SMILES text), predict whether it is
**active** (inhibits HIV replication in a cell-based screen) or **inactive**. A model like this acts as a *smart filter*
that ranks a huge compound library so chemists lab-test only the most promising candidates.

## 2. Dataset (large, real, messy)
* **MoleculeNet HIV** (from the NCI/DTP AIDS Antiviral Screen): **41,127 real compounds**, columns `smiles`, `activity`
  (CI = confirmed inactive, CM = confirmed moderately active, CA = confirmed active), `HIV_active`.
* Source: https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/HIV.csv (included as `data/HIV.csv`).
* Why it is "messy": raw text structures instead of numbers, salts / multi-fragment records, invalid structures, duplicates
  written with different SMILES, descriptors that fail or explode for metal complexes, and **extreme class imbalance (only 3.5 % active)**.

## 3. Data cleaning & preprocessing
| Problem | What we did | Result |
|---|---|---|
| Invalid / trivial SMILES | RDKit parse; remove unparsable or < 3 heavy atoms | 9 removed |
| Salts, counter-ions, multi-fragment records | keep the largest fragment, then canonical SMILES | 3,619 records standardised |
| **Duplicate rows** | duplicates found on the canonical structure; if labels conflicted keep "active" | 168 duplicates removed (16 groups had conflicting labels) |
| Text → numbers (**encoding**) | 217 RDKit physico-chemical descriptors + 128-bit Morgan/ECFP4 fingerprint; target text CI/CM/CA → binary 0/1 | 345 numeric features |
| **Missing values** | failed/inf/absurd descriptor values → NaN → **median imputation** (fitted on training data only) | 16,001 missing cells in 3,103 molecules, 13 descriptors |
| **Outliers** | **winsorising**: clip each descriptor to its 1st-99th training percentile | see `reports/figures/03_outliers_before_after.png` |
| Redundant features | drop constant columns and one of every pair with \|corr\| > 0.95 | fewer, independent features |
| **Scaling** | `StandardScaler` (z-score) on descriptors; fingerprint bits stay 0/1 | comparable ranges |
| **Class imbalance** | on the training folds only: SMOTE (minority → 20 % of majority) then random under-sampling (→ 50 %) | balanced training, untouched real-distribution test set |

Final clean data: **40,950 molecules - 1,426 active (3.482 %) / 39,524 inactive.**
Split: 80 % train / 20 % test, stratified, fixed seed. All preprocessing and balancing live **inside a pipeline**, so they are re-fitted
inside every cross-validation fold - there is no data leakage, and the test set keeps the real 3.5 % prevalence.

## 4. Models trained (all classification models studied) + bonus
Logistic Regression, k-Nearest Neighbours, Gaussian Naive Bayes, Decision Tree (entropy = ID3-style), Decision Tree (Gini = CART),
Support Vector Machine (RBF), Random Forest, AdaBoost, Gradient Boosting, MLP neural network.
**Bonus - newer versions of the tree model:** Extra Trees, Histogram Gradient Boosting, XGBoost, LightGBM.

## 5. Hyper-parameter tuning (GridSearchCV)
Every model was tuned with `GridSearchCV` (3-fold stratified CV, scoring = ROC-AUC).

| Model | Grid searched | Best parameters | Test ROC-AUC before → after |
|---|---|---|---|
| Extra Trees [bonus] | max_depth∈{15, None}; min_samples_leaf∈{1, 3} | max_depth=15, min_samples_leaf=3 | 0.838 → 0.826 |
| Random Forest | max_depth∈{10, None}; min_samples_leaf∈{1, 5} | max_depth=None, min_samples_leaf=1 | 0.835 → 0.835 |
| LightGBM [bonus] | num_leaves∈{15, 31}; learning_rate∈{0.05, 0.1} | learning_rate=0.05, num_leaves=31 | 0.836 → 0.827 |
| XGBoost [bonus] | max_depth∈{4, 6}; learning_rate∈{0.05, 0.1} | learning_rate=0.05, max_depth=6 | 0.820 → 0.826 |
| HistGradientBoosting [bonus] | learning_rate∈{0.05, 0.1}; max_leaf_nodes∈{15, 31} | learning_rate=0.1, max_leaf_nodes=31 | 0.815 → 0.815 |
| Gradient Boosting | n_estimators∈{100, 200}; max_depth∈{3, 5} | max_depth=5, n_estimators=200 | 0.772 → 0.825 |
| KNN | n_neighbors∈{5, 15, 31}; weights∈{uniform, distance} | n_neighbors=15, weights=distance | 0.808 → 0.818 |
| SVM (RBF) | C∈{1.0, 5.0}; gamma∈{scale, 0.002} | C=1.0, gamma=scale | 0.823 → 0.823 |
| MLP (Neural Network) | hidden_layer_sizes∈{(64,), (128, 64)}; alpha∈{0.0001, 0.01} | alpha=0.0001, hidden_layer_sizes=(64,) | 0.826 → 0.827 |
| Logistic Regression | C∈{0.01, 0.1, 1.0} | C=0.01 | 0.798 → 0.799 |
| AdaBoost | n_estimators∈{100, 300}; learning_rate∈{0.5, 1.0} | learning_rate=1.0, n_estimators=300 | 0.760 → 0.802 |
| Naive Bayes | var_smoothing∈{1e-09, 1e-06, 0.001} | var_smoothing=1e-09 | 0.705 → 0.705 |
| Decision Tree (CART, gini) | max_depth∈{5, 10, 20}; min_samples_leaf∈{5, 20} | max_depth=20, min_samples_leaf=20 | 0.685 → 0.731 |
| Decision Tree (ID3-style, entropy) | max_depth∈{5, 10, 20}; min_samples_leaf∈{5, 20} | max_depth=20, min_samples_leaf=20 | 0.687 → 0.707 |

## 6. Results (metrics: Accuracy, Precision, Recall, F1, ROC-AUC, plus PR-AUC)
Models are ranked by **cross-validated ROC-AUC on the training set** (the test set was not used to choose the winner).

| Rank | Model | CV ROC-AUC (mean ± std) | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|---|---|---|---|---|
| 1 | Extra Trees [bonus] | 0.829 ± 0.012 | 0.971 | 0.631 | 0.396 | 0.487 | 0.826 | 0.449 |
| 2 | Random Forest | 0.829 ± 0.007 | 0.971 | 0.622 | 0.411 | 0.495 | 0.835 | 0.456 |
| 3 | LightGBM [bonus] | 0.826 ± 0.017 | 0.970 | 0.603 | 0.411 | 0.489 | 0.827 | 0.462 |
| 4 | XGBoost [bonus] | 0.826 ± 0.014 | 0.971 | 0.629 | 0.428 | 0.509 | 0.826 | 0.461 |
| 5 | HistGradientBoosting [bonus] | 0.818 ± 0.016 | 0.971 | 0.622 | 0.404 | 0.489 | 0.815 | 0.447 |
| 6 | Gradient Boosting | 0.816 ± 0.014 | 0.970 | 0.596 | 0.404 | 0.481 | 0.825 | 0.434 |
| 7 | KNN | 0.804 ± 0.018 | 0.772 | 0.103 | 0.716 | 0.180 | 0.818 | 0.338 |
| 8 | SVM (RBF) | 0.802 ± 0.019 | 0.960 | 0.441 | 0.523 | 0.478 | 0.823 | 0.419 |
| 9 | MLP (Neural Network) | 0.796 ± 0.028 | 0.955 | 0.387 | 0.523 | 0.445 | 0.827 | 0.445 |
| 10 | Logistic Regression | 0.780 ± 0.015 | 0.909 | 0.191 | 0.502 | 0.277 | 0.799 | 0.282 |
| 11 | AdaBoost | 0.777 ± 0.016 | 0.960 | 0.407 | 0.351 | 0.377 | 0.802 | 0.318 |
| 12 | Naive Bayes | 0.725 ± 0.006 | 0.814 | 0.088 | 0.463 | 0.148 | 0.705 | 0.107 |
| 13 | Decision Tree (CART, gini) | 0.723 ± 0.017 | 0.925 | 0.202 | 0.393 | 0.267 | 0.731 | 0.207 |
| 14 | Decision Tree (ID3-style, entropy) | 0.712 ± 0.005 | 0.935 | 0.228 | 0.368 | 0.282 | 0.707 | 0.194 |

![comparison](../reports/figures/06_model_comparison.png)
![roc-pr](../reports/figures/07_roc_pr_curves.png)

## 7. Best model and why
**Winner: Extra Trees (bonus "newer tree variant")** - highest cross-validated ROC-AUC (0.829).

Reasons, stated honestly:
1. **Metric choice.** With only 3.5 % actives, accuracy is meaningless (predicting "inactive" for everything gives ≈ 96.5 %). We select on ROC-AUC
   (ranking quality, which is exactly what virtual screening needs) and report Precision/Recall/F1/PR-AUC alongside.
2. **Tree ensembles are clearly better than single models.** The best basic trees (ID3-style / CART) reach only ≈ 0.71 - 0.73 AUC, while
   Extra Trees / Random Forest / boosting reach ≈ 0.83: averaging many decorrelated trees removes the high variance of one tree.
3. **It is a near-tie, and we say so.** Extra Trees [bonus] (0.8292) and Random Forest (0.8291) differ by far less
   than one CV standard deviation (0.012); XGBoost and LightGBM are also within noise. The final choice follows the pre-defined rule (best CV ROC-AUC); the
   practical conclusion is "random-tree ensembles ≈ 0.83 AUC".
4. **Tuning helped weak/unstable learners a lot** (Gradient Boosting 0.772 → 0.825, AdaBoost 0.760 → 0.802, CART 0.685 → 0.731 test AUC) but **did not
   improve the already-strong random-tree ensembles** (their default settings were near-optimal; Extra Trees and LightGBM moved by about -0.01 on the test set,
   which is within noise). The grids were deliberately small to be feasible on a laptop.
5. KNN has the highest recall of all models (0.72) but terrible precision (0.10) - it would flood chemists with false hits.

### Final test-set performance of the winner (8,190 unseen molecules, 285 actives)
| Decision threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | MCC |
|---|---|---|---|---|---|---|---|
| 0.50 (default) | 0.971 | 0.631 | 0.396 | 0.487 | 0.826 | 0.449 | 0.487 |
| 0.39 (F1-optimal on cross-validated training scores) | 0.968 | 0.543 | 0.491 | 0.516 | 0.826 | 0.449 | 0.500 |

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
