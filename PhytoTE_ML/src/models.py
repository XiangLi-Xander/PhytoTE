"""Traditional-ML model zoo (scikit-learn) for handcrafted TE features."""
from __future__ import annotations

from typing import Dict, List

from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

DEFAULT_MODELS: List[str] = ["ridge", "random_forest", "extra_trees", "hist_gbdt", "gbdt"]


def _linear(model) -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", model),
        ]
    )


def build_model(name: str, seed: int = 42, n_jobs: int = -1):
    """Return a fresh, unfitted estimator for ``name``."""
    if name == "ridge":
        return _linear(Ridge(alpha=10.0, random_state=seed))
    if name == "elasticnet":
        return _linear(ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000, random_state=seed))
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=500, max_features=0.3, min_samples_leaf=1,
            n_jobs=n_jobs, random_state=seed,
        )
    if name == "extra_trees":
        return ExtraTreesRegressor(
            n_estimators=500, max_features=0.3, min_samples_leaf=1,
            n_jobs=n_jobs, random_state=seed,
        )
    if name == "hist_gbdt":
        return HistGradientBoostingRegressor(
            max_iter=800, learning_rate=0.05, max_leaf_nodes=63,
            min_samples_leaf=20, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.1,
            n_iter_no_change=40, random_state=seed,
        )
    if name == "gbdt":
        return GradientBoostingRegressor(
            n_estimators=500, learning_rate=0.05, max_depth=5,
            subsample=0.8, random_state=seed,
        )
    if name == "svr":
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("model", SVR(C=4.0, epsilon=0.1, gamma="scale", cache_size=1000)),
            ]
        )
    if name == "mlp":
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("model", MLPRegressor(
                    hidden_layer_sizes=(256, 128), alpha=1e-4, batch_size=256,
                    learning_rate_init=1e-3, max_iter=200, early_stopping=True,
                    n_iter_no_change=15, random_state=seed,
                )),
            ]
        )
    raise ValueError(f"unknown model: {name}")


def model_catalog() -> Dict[str, str]:
    return {
        "ridge": "L2 linear regression",
        "elasticnet": "L1+L2 linear regression",
        "random_forest": "Random Forest",
        "extra_trees": "Extremely Randomized Trees",
        "hist_gbdt": "Histogram Gradient Boosting (LightGBM-style)",
        "gbdt": "Gradient Boosting (exact)",
        "svr": "RBF-kernel SVR",
        "mlp": "Multi-layer perceptron",
    }
