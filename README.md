# 💊 HIV Drug Discovery - Machine Learning Course Project

Helwan National University - FCI - Machine Learning (Fall 2026/2027)

Classify molecules as **active / inactive** against HIV from their chemical structure (SMILES), using the MoleculeNet HIV
dataset (41,127 real compounds, 3.5 % active). 14 models trained and tuned with GridSearchCV; best model: Extra Trees
(ROC-AUC ≈ 0.83). Includes a Streamlit GUI.

📄 **Full write-up: [docs/REPORT.md](docs/REPORT.md)** · 👥 **Team workflow: [docs/TEAM_PLAN.md](docs/TEAM_PLAN.md)** · 🎤 **Discussion prep: [docs/DISCUSSION_QA.md](docs/DISCUSSION_QA.md)**

## Pipeline
```
data/HIV.csv --> data_cleaning.py --> features.py --> run_02_eda.py
                                         |
                       run_03_train_tune.py  (14 models x GridSearchCV, imbalance handled inside CV)
                                         |
                       run_04_final_evaluation.py --> models/final_model.joblib --> app/app.py (GUI)
```

## Run
```bash
pip install -r requirements.txt
cd src
python data_cleaning.py
python features.py
python run_02_eda.py
python run_03_train_tune.py          # ~1 hour on a laptop; results are cached per model, safe to re-run
python run_04_final_evaluation.py
python make_report.py
cd ..
streamlit run app/app.py
```
(`models/final_model.joblib` is already included, so the GUI runs without retraining.)

## Project requirements checklist
| Requirement | Where |
|---|---|
| GitHub teamwork (commits / branches / PRs) | `docs/TEAM_PLAN.md` |
| Large, real, messy dataset | MoleculeNet HIV, 41k compounds - `data/README.md` |
| Missing values, duplicates, outliers, imbalance, encoding, scaling | `src/data_cleaning.py`, `src/features.py`, `src/preprocessing.py` |
| All classification models + justified best model | `src/models_classical.py`, `src/models_ensemble.py`, `docs/REPORT.md` §6-7 |
| GridSearchCV | `src/run_03_train_tune.py` |
| Accuracy, Precision, Recall, F1, ROC-AUC | `src/evaluate.py`, `reports/model_comparison.csv` |
| Bonus: newer model versions | Extra Trees, HistGradientBoosting, XGBoost, LightGBM |
| Bonus: GUI | `app/app.py` (Streamlit) |

## Repository layout
```
src/      config, data_cleaning, features, preprocessing, models_*, evaluate, run_0*.py, make_report.py
app/      Streamlit GUI
data/     HIV.csv (raw) ; data/processed/ is generated
models/   final_model.joblib
reports/  figures/, model_comparison.csv, final_metrics.json, cleaning_log.json, training_log.txt, results/
docs/     REPORT.md, TEAM_PLAN.md, DISCUSSION_QA.md
```
