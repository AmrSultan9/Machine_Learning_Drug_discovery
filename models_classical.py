"""Classical classification models studied in the course + their GridSearchCV grids.

Each entry: name -> (estimator, param_grid). Grid keys use the 'clf__' prefix because
the classifier is the last step of the preprocessing/balancing pipeline.
"""
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC

from config import RANDOM_STATE

CLASSICAL = {
    "Logistic Regression": (
        LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        {"clf__C": [0.01, 0.1, 1.0]},
    ),
    "KNN": (
        KNeighborsClassifier(n_jobs=1),
        {"clf__n_neighbors": [5, 15, 31], "clf__weights": ["uniform", "distance"]},
    ),
    "Naive Bayes": (
        GaussianNB(),
        {"clf__var_smoothing": [1e-9, 1e-6, 1e-3]},
    ),
    "Decision Tree (ID3-style, entropy)": (
        DecisionTreeClassifier(criterion="entropy", random_state=RANDOM_STATE),
        {"clf__max_depth": [5, 10, 20], "clf__min_samples_leaf": [5, 20]},
    ),
    "Decision Tree (CART, gini)": (
        DecisionTreeClassifier(criterion="gini", random_state=RANDOM_STATE),
        {"clf__max_depth": [5, 10, 20], "clf__min_samples_leaf": [5, 20]},
    ),
    "SVM (RBF)": (
        SVC(kernel="rbf", cache_size=1000, random_state=RANDOM_STATE),
        {"clf__C": [1.0, 5.0], "clf__gamma": ["scale", 0.002]},
    ),
}
