# Team Plan - 6 members, GitHub workflow

The project is split into six parts. Each member owns the files listed below, works on **their own branch**,
makes **several commits**, and opens a **Pull Request**. This gives the "every member contributes
(commits, branches, PRs)" evidence the grading table asks for.

The ready-made files for every member are in `team/` (`m1_dataset_eda`, `m2_cleaning`, `m3_features`, `m4_classical`, `m5_ensemble`, `m6_eval_gui`), each with the same folder structure as the repo. Do not upload the `team/` folder itself - upload only your own package's contents.
Merge order matters because later parts import earlier ones: **1 -> 2 -> 3 -> 4 -> 5 -> 6**.

| # | Role | Branch | Files owned | What you must be able to explain |
|---|------|--------|-------------|----------------------------------|
| 1 | Repo owner, dataset & EDA | `feature/dataset-eda` | `README.md`, `requirements.txt`, `.gitignore`, `src/config.py`, `src/run_02_eda.py`, `data/README.md`, `reports/figures/01-05*.png`, `reports/eda_summary.json` | Why the HIV dataset, what it contains, imbalance, EDA plots |
| 2 | Data cleaning | `feature/data-cleaning` | `src/data_cleaning.py`, `reports/cleaning_log.json` | Invalid SMILES, salts, duplicates, label conflicts, target encoding |
| 3 | Features & preprocessing | `feature/preprocessing` | `src/features.py`, `src/preprocessing.py` | Descriptors/fingerprints (text -> numbers), missing values, outliers, scaling, SMOTE + under-sampling, no leakage |
| 4 | Classical models | `feature/classical-models` | `src/models_classical.py`, `reports/results/` (LR, KNN, NB, DT x2, SVM) | How each classic model works, its grid, its results |
| 5 | Ensembles, bonus models & tuning | `feature/ensemble-tuning` | `src/models_ensemble.py`, `src/run_03_train_tune.py`, `reports/training_log.txt`, `reports/results/` (RF, AdaBoost, GB, MLP, bonus) | GridSearchCV, cross-validation, boosting vs bagging, XGBoost/LightGBM (bonus) |
| 6 | Evaluation, GUI & report | `feature/evaluation-gui` | `src/evaluate.py`, `src/run_04_final_evaluation.py`, `app/app.py`, `docs/`, `reports/model_comparison.csv`, `reports/final_metrics.json`, `reports/figures/06-09*.png`, `models/final_model.joblib` | Metrics, why the winner won, threshold tuning, the Streamlit app |

## Git commands (every member)

```bash
git clone <repo-url>
cd <repo>
git checkout -b feature/<your-branch>          # name from the table
# copy the files from team/mN_*/ into the repo (keep the same folders)
git add <first file>      && git commit -m "Add <first file>: <what it does>"
git add <second file>     && git commit -m "Add <second file>: <what it does>"
# ...one commit per file or logical step (at least 3 commits each)
git push -u origin feature/<your-branch>
# open a Pull Request on GitHub -> a teammate reviews -> Merge
```

Member 1 creates the empty GitHub repo first, pushes `main` with the README, and adds the other five as
collaborators (Settings -> Collaborators). Everyone else pulls `main` after each merge before opening their PR.

## Run the whole project after all merges

```bash
pip install -r requirements.txt
cd src
python data_cleaning.py            # step 1  (Member 2)
python features.py                 # step 2  (Member 3)
python run_02_eda.py               # EDA     (Member 1)
python run_03_train_tune.py        # train + GridSearchCV for all 14 models (Members 4+5)
python run_04_final_evaluation.py  # compare, choose winner, save model (Member 6)
cd ..
streamlit run app/app.py           # GUI (Member 6)
```

The dataset file `data/HIV.csv` (2 MB) is included. If it is missing, download it from
https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/HIV.csv

## Tell your TA (required by the project-ideas document)

We used the suggested idea "Drug Discovery" (classification: active vs inactive) with the MoleculeNet **HIV**
dataset (41,127 compounds, DTP AIDS antiviral screen). Send this one-liner to the TA before the discussion.

## Honest notes
* The six packages were prepared in one go. For the grading item "GitHub teamwork", the real evidence is **your own commits, branches and PRs** -
  so each member must do the git steps above with their own account (and be able to explain their part, see `DISCUSSION_QA.md`).
* Retraining everything takes about an hour; the results in `reports/` and `models/final_model.joblib` are already included.
