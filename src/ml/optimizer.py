"""
Bayesian hyperparameter optimization using Optuna.
Automatically finds the best model configuration.
"""

from __future__ import annotations
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier
from typing import Optional

from config.settings import settings


def optimize_random_forest(X: np.ndarray, y: np.ndarray,
                           n_trials: int = None) -> dict:
    """
    Use Optuna to find optimal Random Forest hyperparameters.
    Returns the best parameter dict.
    """
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        print("  ⚠️  Optuna not installed — using default parameters")
        return {
            "n_estimators": 200, "max_depth": 25,
            "min_samples_split": 5, "min_samples_leaf": 2,
        }

    n_trials = n_trials or settings.ml.optuna_trials

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 500),
            "max_depth": trial.suggest_int("max_depth", 5, 50),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        }
        clf = RandomForestClassifier(**params, random_state=42, n_jobs=-1)
        scores = cross_val_score(clf, X, y, cv=3, scoring="f1_weighted")
        return scores.mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"  🎯 Best F1: {study.best_value:.4f}")
    print(f"  🔧 Best params: {study.best_params}")

    return study.best_params