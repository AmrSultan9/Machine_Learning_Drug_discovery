"""Train EVERY model (baseline defaults) and tune it with GridSearchCV.

For each model:
  1. baseline  : default hyper-parameters, fitted on the (balanced) training set, scored on the untouched test set
  2. tuned     : GridSearchCV (3-fold stratified, scoring = ROC-AUC) -> best params, CV score, test scores
Results are cached per model in reports/results/<name>.json so an interrupted run can resume.

Usage:  python run_03_train_tune.py            (all models)
        python run_03_train_tune.py "KNN" ...  (only the named models)
"""
import json
import re
import sys
import time
import warnings
import joblib
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from config import MODELS, REPORTS, RANDOM_STATE, CV_FOLDS
from preprocessing import make_pipeline, load_split
from evaluate import scores
from models_classical import CLASSICAL
from models_ensemble import ENSEMBLE, BONUS

warnings.filterwarnings("ignore")
RESULTS = REPORTS / "results"
RESULTS.mkdir(exist_ok=True)
ALL_MODELS = {**CLASSICAL, **ENSEMBLE, **BONUS}


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def run(name, est, grid, X_tr, X_te, y_tr, y_te, n_jobs):
    out_json = RESULTS / f"{slug(name)}.json"
    if out_json.exists():
        print(f"[skip] {name} (cached)")
        return
    print(f"\n=== {name} ===", flush=True)

    t0 = time.time()
    base = make_pipeline(clone(est)).fit(X_tr, y_tr)
    base_scores, _ = scores(base, X_te, y_te)
    t_base = time.time() - t0
    print(f"baseline  AUC={base_scores['ROC-AUC']:.3f} F1={base_scores['F1']:.3f}  ({t_base:.0f}s)", flush=True)

    t0 = time.time()
    gs = GridSearchCV(make_pipeline(clone(est)), grid, scoring="roc_auc",
                      cv=StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE),
                      n_jobs=n_jobs, refit=True, return_train_score=False)
    gs.fit(X_tr, y_tr)
    tuned_scores, _ = scores(gs.best_estimator_, X_te, y_te)
    t_tune = time.time() - t0
    print(f"tuned     AUC={tuned_scores['ROC-AUC']:.3f} F1={tuned_scores['F1']:.3f} "
          f"cvAUC={gs.best_score_:.3f} best={gs.best_params_} ({t_tune:.0f}s)", flush=True)

    joblib.dump(gs.best_estimator_, MODELS / f"{slug(name)}.joblib", compress=3)
    out_json.write_text(json.dumps({
        "model": name, "bonus": "[bonus]" in name,
        "baseline_test": base_scores, "tuned_test": tuned_scores,
        "cv_roc_auc_mean": gs.best_score_,
        "cv_roc_auc_std": float(gs.cv_results_["std_test_score"][gs.best_index_]),
        "best_params": {k.replace("clf__", ""): (v if isinstance(v, (int, float, str, type(None), bool)) else str(v))
                        for k, v in gs.best_params_.items()},
        "grid": {k.replace("clf__", ""): [str(x) for x in v] for k, v in grid.items()},
        "n_fits": int(len(gs.cv_results_["params"]) * CV_FOLDS),
        "baseline_seconds": t_base, "tuning_seconds": t_tune,
    }, indent=2))


if __name__ == "__main__":
    X_tr, X_te, y_tr, y_te, _, _ = load_split()
    wanted = sys.argv[1:] or list(ALL_MODELS)
    print(f"train={X_tr.shape} test={X_te.shape} actives(train)={y_tr.sum()} actives(test)={y_te.sum()}")
    for name in wanted:
        est, grid = ALL_MODELS[name]
        run(name, est, grid, X_tr, X_te, y_tr, y_te, n_jobs=3)
    print("\nALL DONE")
