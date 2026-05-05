"""
Stacking ensemble that combines predictions from multiple models
using a weighted voting strategy based on validation performance.
"""

from __future__ import annotations
import numpy as np
import joblib
from pathlib import Path
from typing import Optional

from config.settings import settings


class StackingEnsemble:
    """
    Weighted ensemble classifier that aggregates predictions from
    Random Forest, XGBoost, and LightGBM using soft voting.

    The weight of each model is proportional to its validation F1 score.
    """

    def __init__(self, model_dir: Optional[str] = None):
        self.model_dir = Path(model_dir or settings.ml.model_dir)
        self.models: dict = {}
        self.weights: dict[str, float] = {}
        self.scaler = None
        self.label_encoder = None
        self.feature_columns = None

    def load(self):
        """Load all saved models and preprocessing artifacts."""
        self.scaler = joblib.load(self.model_dir / "scaler.joblib")
        self.label_encoder = joblib.load(self.model_dir / "label_encoder.joblib")
        self.feature_columns = joblib.load(self.model_dir / "feature_columns.joblib")

        model_files = list(self.model_dir.glob("model_*.joblib"))
        for mf in model_files:
            name = mf.stem.replace("model_", "")
            self.models[name] = joblib.load(mf)

        n = len(self.models)
        if n > 0:
            self.weights = {name: 1.0 / n for name in self.models}

    def set_weights(self, performance: dict[str, float]):
        """
        Set model weights based on performance scores (e.g., F1 scores).
        Weights are softmax-normalized.
        """
        names = [n for n in performance if n in self.models]
        scores = np.array([performance[n] for n in names])
        exp_scores = np.exp(scores - np.max(scores))
        softmax = exp_scores / exp_scores.sum()
        self.weights = {n: float(w) for n, w in zip(names, softmax)}

    def predict(self, feature_array: np.ndarray) -> str:
        """
        Ensemble prediction using weighted soft voting.
        Each model outputs class probabilities, weighted and summed.
        """
        X = feature_array.reshape(1, -1)
        X_scaled = self.scaler.transform(X)
        n_classes = len(self.label_encoder.classes_)

        weighted_proba = np.zeros(n_classes)

        for name, model in self.models.items():
            weight = self.weights.get(name, 1.0)
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X_scaled)[0]
                if len(proba) == n_classes:
                    weighted_proba += weight * proba
                else:
                    pred_idx = model.predict(X_scaled)[0]
                    one_hot = np.zeros(n_classes)
                    one_hot[pred_idx] = 1.0
                    weighted_proba += weight * one_hot
            else:
                pred_idx = model.predict(X_scaled)[0]
                one_hot = np.zeros(n_classes)
                one_hot[pred_idx] = 1.0
                weighted_proba += weight * one_hot

        best_idx = int(np.argmax(weighted_proba))
        return self.label_encoder.inverse_transform([best_idx])[0]

    def predict_with_confidence(self, feature_array: np.ndarray) -> tuple[str, float, dict]:
        """
        Returns (predicted_label, confidence, all_probabilities).
        """
        X = feature_array.reshape(1, -1)
        X_scaled = self.scaler.transform(X)
        n_classes = len(self.label_encoder.classes_)

        weighted_proba = np.zeros(n_classes)

        for name, model in self.models.items():
            weight = self.weights.get(name, 1.0)
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X_scaled)[0]
                if len(proba) == n_classes:
                    weighted_proba += weight * proba
            else:
                pred_idx = model.predict(X_scaled)[0]
                one_hot = np.zeros(n_classes)
                one_hot[pred_idx] = 1.0
                weighted_proba += weight * one_hot

        total = weighted_proba.sum()
        if total > 0:
            weighted_proba /= total

        best_idx = int(np.argmax(weighted_proba))
        label = self.label_encoder.inverse_transform([best_idx])[0]
        confidence = float(weighted_proba[best_idx])

        all_proba = {
            self.label_encoder.inverse_transform([i])[0]: round(float(p), 4)
            for i, p in enumerate(weighted_proba)
        }

        return label, confidence, all_proba