# Individual Discussion - likely questions and short answers

Everyone should know the **"whole project in 30 seconds"** and then their own section in detail.

**Whole project in 30 seconds:** We classify molecules as HIV-active or inactive from their structure. Data: 41k real compounds
(MoleculeNet HIV), only 3.5 % active. We cleaned it, turned SMILES into 345 numeric features, balanced the classes inside
cross-validation, trained 14 classification models, tuned each with GridSearchCV, and picked the best by cross-validated ROC-AUC:
Extra Trees (≈ 0.83 AUC), a "newer" tree variant. A Streamlit app predicts new molecules.

---
## Member 1 - Dataset & EDA
* **Why this dataset?** Large (41k), real lab data, messy, imbalanced, text input - ticks every requirement; fits "Drug Discovery".
* **Why is accuracy a bad metric here?** Always predicting "inactive" is 96.5 % accurate and finds zero drugs.
* **What do CI / CM / CA mean?** Confirmed inactive / moderately active / active. CM + CA = active (1).
* **What did the EDA show?** Strong imbalance (fig 01), 13 descriptors with missing values (fig 02), heavy outliers (fig 03), actives are on average larger/more polar molecules (fig 04), many correlated descriptors (fig 05).
* **Did you tell the TA?** Yes - same category (classification), similar dataset from the idea list.

## Member 2 - Data cleaning
* **What is a SMILES?** A text string describing a molecule's structure, e.g. `CCO` = ethanol.
* **Why keep the largest fragment?** Records contain salts/counter-ions (Na+, Cl-) that are not the drug; the largest fragment is the active molecule.
* **Why canonical SMILES?** The same molecule can be written many ways; canonical form makes duplicates detectable. 168 duplicates removed, 16 groups with conflicting labels → we keep "active" (conservative for screening).
* **Why remove duplicates?** Otherwise the same molecule could be in train and test → inflated scores.
* **Final size?** 40,950 molecules, 1,426 active.

## Member 3 - Features & preprocessing
* **How do you turn text into numbers?** 217 RDKit descriptors (weight, logP, TPSA, ring counts...) + 128-bit Morgan fingerprint (1 = a sub-structure is present).
* **Missing values?** Some descriptors fail on exotic molecules → NaN → median imputation, fitted on train only.
* **Outliers?** Winsorising: clip to the 1st-99th percentile learned on the training data. Chosen over deleting rows because we cannot afford to lose rare actives.
* **Scaling?** StandardScaler (mean 0, std 1) - needed by KNN, SVM, logistic regression, MLP; harmless for trees.
* **Imbalance?** SMOTE (creates synthetic minority samples by interpolating neighbours) to 20 %, then random under-sampling to 50 %. Only on training data.
* **What is data leakage and how did you avoid it?** Using test information during training. Every step is inside a pipeline, so it is re-fitted on each training fold; the test set is never resampled.

## Member 4 - Classical models
* **Logistic regression** - linear model, sigmoid of a weighted sum; grid: C (regularisation strength). **KNN** - votes of the k closest molecules; grid: k, weights; high recall, very low precision here. **Naive Bayes** - assumes features independent (wrong for correlated descriptors) → weakest. **Decision trees** - entropy (ID3-style, information gain) vs Gini (CART); single trees overfit → ≈ 0.71-0.73 AUC. **SVM (RBF)** - max-margin boundary in a kernel space; grid: C, gamma; best recall/precision balance among non-ensembles.
* **ID3 vs CART?** ID3 uses information gain (entropy); CART uses Gini and makes binary splits; sklearn implements an optimised CART, `criterion="entropy"` mimics ID3's criterion.
* **Why did Naive Bayes do worst?** Independence assumption is violated by highly correlated chemical descriptors.

## Member 5 - Ensembles, bonus models & tuning
* **What is GridSearchCV?** Tries every combination of a parameter grid with k-fold cross-validation and keeps the best (we used 3-fold stratified, scoring ROC-AUC, then refit on all training data).
* **Bagging vs boosting?** Random Forest / Extra Trees average many independent trees (reduce variance); AdaBoost / Gradient Boosting / XGBoost / LightGBM build trees sequentially, each correcting the last (reduce bias).
* **Extra Trees vs Random Forest?** Extra Trees picks split thresholds at random → even more decorrelated trees, faster.
* **Bonus - what is "newer"?** Extra Trees, HistGradientBoosting, XGBoost, LightGBM are newer, stronger tree-model variants than basic ID3/CART. They improve AUC from ≈ 0.72 to ≈ 0.83.
* **Why did tuning not help the best models?** Their defaults were already near-optimal and the grid was small; differences of ±0.01 are within CV noise. Tuning clearly helped Gradient Boosting, AdaBoost and CART.
* **Why scoring='roc_auc'?** Threshold-independent and robust to imbalance, evaluated on un-balanced validation folds.

## Member 6 - Evaluation, GUI & report
* **Define the metrics.** Precision = TP/(TP+FP); Recall = TP/(TP+FN); F1 = harmonic mean; ROC-AUC = probability a random active is ranked above a random inactive; PR-AUC = area under precision-recall curve (more informative under imbalance).
* **Why did Extra Trees win?** Highest CV ROC-AUC (0.829). Honest note: Random Forest (0.829), XGBoost and LightGBM (0.826) are statistically tied - selection used the CV score, never the test set.
* **Why tune the threshold?** The default 0.5 is arbitrary after resampling; we picked 0.39 by maximising F1 on out-of-fold training predictions → recall 0.40 → 0.49 on test, F1 0.49 → 0.52.
* **What would you do next?** Scaffold split, more fingerprint bits, graph neural networks, calibration.
* **Explain the GUI.** Streamlit app loads `final_model.joblib` (preprocessing + model), converts the typed SMILES with the same cleaning + featurisation code, shows the molecule, probability and decision.
* **Limitations?** AUC 0.83 is for ranking, not a clinical result; random split is optimistic compared with a scaffold split.
