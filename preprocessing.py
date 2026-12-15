"""Step 3 - Preprocessing pipeline (missing values, outliers, scaling, class balance).

Everything is an sklearn / imblearn step, so it is fitted on training folds only
(no data leakage) and is saved together with the model for the GUI.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

from config import RANDOM_STATE, SMOTE_RATIO, UNDER_RATIO
from features import DESC_NAMES, FP_NAMES


class Winsorizer(BaseEstimator, TransformerMixin):
    """Outlier handling: clip each column to its [lower, upper] training percentiles."""

    def __init__(self, lower=1.0, upper=99.0):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanpercentile(X, self.lower, axis=0)
        self.hi_ = np.nanpercentile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


class VarianceAndCorrelationFilter(BaseEstimator, TransformerMixin):
    """Drop constant columns and one of every pair with |corr| > threshold."""

    def __init__(self, threshold=0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        keep = np.where(X.std(axis=0) > 1e-8)[0]
        corr = np.abs(np.corrcoef(X[:, keep], rowvar=False))
        upper = np.triu(corr, k=1)
        drop = {j for j in range(upper.shape[1]) if (upper[:, j] > self.threshold).any()}
        self.keep_ = np.array([k for i, k in enumerate(keep) if i not in drop])
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.keep_]


def build_preprocessor():
    desc_branch = Pipeline([
        ("impute", SimpleImputer(strategy="median")),          # missing values
        ("outliers", Winsorizer(1, 99)),                        # outliers
        ("filter", VarianceAndCorrelationFilter(0.95)),         # redundant features
        ("scale", StandardScaler()),                            # standardisation
    ])
    fp_branch = SimpleImputer(strategy="constant", fill_value=0)  # bits are already 0/1
    return ColumnTransformer(
        [("desc", desc_branch, DESC_NAMES), ("fp", fp_branch, FP_NAMES)],
        sparse_threshold=0.0,
    )


def make_pipeline(clf, balance=True):
    """prep -> SMOTE -> random under-sampling -> classifier (samplers only act in fit)."""
    steps = [("prep", build_preprocessor())]
    if balance:
        steps += [
            ("smote", SMOTE(sampling_strategy=SMOTE_RATIO, random_state=RANDOM_STATE)),
            ("under", RandomUnderSampler(sampling_strategy=UNDER_RATIO, random_state=RANDOM_STATE)),
        ]
    steps.append(("clf", clf))
    return ImbPipeline(steps)


def load_split():
    from sklearn.model_selection import train_test_split
    from config import DATA_PROCESSED, TEST_SIZE
    df = pd.read_pickle(DATA_PROCESSED / "features.pkl")
    X = df[DESC_NAMES + FP_NAMES]
    y = df["label"].values
    smiles = df["smiles"].to_numpy(dtype=object)
    return train_test_split(X, y, smiles, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
