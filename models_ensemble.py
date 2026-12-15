"""Ensemble / neural models + BONUS 'newer versions' of tree models, with GridSearchCV grids.

Bonus (newer tree variants replacing the basic ID3/CART tree):
  Extra-Trees, Histogram Gradient Boosting, XGBoost, LightGBM
"""
from sklearn.ensemble import (RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier,
                              ExtraTreesClassifier, HistGradientBoostingClassifier)
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from config import RANDOM_STATE

ENSEMBLE = {
    "Random Forest": (
        RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=RANDOM_STATE),
        {"clf__max_depth": [10, None], "clf__min_samples_leaf": [1, 5]},
    ),
    "AdaBoost": (
        AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=2), random_state=RANDOM_STATE),
        {"clf__n_estimators": [100, 300], "clf__learning_rate": [0.5, 1.0]},
    ),
    "Gradient Boosting": (
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        {"clf__n_estimators": [100, 200], "clf__max_depth": [3, 5]},
    ),
    "MLP (Neural Network)": (
        MLPClassifier(max_iter=300, early_stopping=True, random_state=RANDOM_STATE),
        {"clf__hidden_layer_sizes": [(64,), (128, 64)], "clf__alpha": [1e-4, 1e-2]},
    ),
}

BONUS = {
    "Extra Trees [bonus]": (
        ExtraTreesClassifier(n_estimators=300, n_jobs=1, random_state=RANDOM_STATE),
        {"clf__max_depth": [15, None], "clf__min_samples_leaf": [1, 3]},
    ),
    "HistGradientBoosting [bonus]": (
        HistGradientBoostingClassifier(random_state=RANDOM_STATE),
        {"clf__learning_rate": [0.05, 0.1], "clf__max_leaf_nodes": [15, 31]},
    ),
    "XGBoost [bonus]": (
        XGBClassifier(n_estimators=300, eval_metric="logloss", n_jobs=1, random_state=RANDOM_STATE, verbosity=0),
        {"clf__max_depth": [4, 6], "clf__learning_rate": [0.05, 0.1]},
    ),
    "LightGBM [bonus]": (
        LGBMClassifier(n_estimators=300, n_jobs=1, random_state=RANDOM_STATE, verbose=-1),
        {"clf__num_leaves": [15, 31], "clf__learning_rate": [0.05, 0.1]},
    ),
}
