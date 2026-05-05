"""
ML training pipeline with multiple model architectures,
cross-validation, and automatic model selection.
"""

from __future__ import annotations
import time
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, f1_score
from typing import Optional

from config.settings import settings
from src.sensors.simulator import EnvironmentSimulator
from src.features.engineering import FeatureEngineer


CONTROL_STATES = [
    "IDLE", "COOLING", "HEATING", "HUMIDIFY", "DEHUMIDIFY",
    "VENTILATE", "LIGHTING_UP", "LIGHTING_DOWN",
    "COOLING_DEHUMIDIFY", "HEATING_HUMIDIFY",
]


def assign_label(features: dict) -> str:
    """
    Rule-based labelling engine for generating ground-truth training data.
    Uses comfort thresholds, air quality, and lighting levels.
    """
    temp = features.get("current_temperature_c", 22.0)
    hum = features.get("current_humidity_pct", 50.0)
    co2 = features.get("current_co2_ppm", 450.0)
    light = features.get("current_light_lux", 500.0)

    sp = settings.control.setpoints
    db = settings.control.deadbands

    hot = temp > sp["temperature_c"] + db["temperature_c"]
    cold = temp < sp["temperature_c"] - db["temperature_c"]
    humid = hum > sp["humidity_pct"] + db["humidity_pct"]
    dry = hum < sp["humidity_pct"] - db["humidity_pct"]
    high_co2 = co2 > sp["co2_ppm"] + db["co2_ppm"]
    dark = light < sp["light_lux"] - db["light_lux"]
    bright = light > sp["light_lux"] + db["light_lux"]

    if high_co2:
        return "VENTILATE"
    if hot and humid:
        return "COOLING_DEHUMIDIFY"
    if cold and dry:
        return "HEATING_HUMIDIFY"
    if hot:
        return "COOLING"
    if cold:
        return "HEATING"
    if humid:
        return "DEHUMIDIFY"
    if dry:
        return "HUMIDIFY"
    if dark:
        return "LIGHTING_UP"
    if bright:
        return "LIGHTING_DOWN"
    return "IDLE"


def generate_training_data(n_samples: int = None) -> pd.DataFrame:
    """Generate a diverse labelled dataset using the environment simulator."""
    n_samples = n_samples or settings.ml.training_samples
    print(f"  📊 Generating {n_samples:,} training samples...")

    rows = []
    fe = FeatureEngineer(window_size=10)

    for seed_offset in range(0, n_samples, 200):
        sim = EnvironmentSimulator(seed=seed_offset)
        fe_local = FeatureEngineer(window_size=10)

        for _ in range(12):
            data = sim.step()
            data["timestamp"] = f"2026-01-01T{(seed_offset % 24):02d}:00:00+00:00"
            fe_local.update(data)

        batch_size = min(200, n_samples - len(rows))
        for i in range(batch_size):
            data = sim.step()
            hour = (seed_offset + i) % 24
            data["timestamp"] = f"2026-01-01T{hour:02d}:{i % 60:02d}:00+00:00"
            fe_local.update(data)

            if fe_local.is_ready:
                features = fe_local.extract()
                label = assign_label(features)
                features["label"] = label
                rows.append(features)

            if len(rows) >= n_samples:
                break

        if len(rows) >= n_samples:
            break

    return pd.DataFrame(rows[:n_samples])


class ModelTrainer:
    """
    Trains and evaluates classification models for environment control.
    Supports Random Forest, XGBoost, and LightGBM.
    """

    def __init__(self):
        self.model_dir = Path(settings.ml.model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.scaler: Optional[StandardScaler] = None
        self.label_encoder: Optional[LabelEncoder] = None
        self.models: dict = {}
        self.best_model_name: Optional[str] = None

    def train(self) -> dict:
        """Full training pipeline with model comparison."""
        print("\n" + "═" * 60)
        print("  🧠 AtmosphereML Training Pipeline")
        print("═" * 60)

        start_time = time.time()

        df = generate_training_data()

        feature_cols = sorted([c for c in df.columns if c != "label"])
        X = df[feature_cols].values.astype(np.float64)
        y = df["label"].values

        print(f"  📐 Feature dimensions: {X.shape}")
        print(f"  🏷️  Classes: {np.unique(y).tolist()}")
        print(f"  📊 Class distribution:")
        for cls, count in zip(*np.unique(y, return_counts=True)):
            print(f"      {cls}: {count}")

        # Encode and scale
        self.label_encoder = LabelEncoder()
        y_enc = self.label_encoder.fit_transform(y)

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_enc, test_size=settings.ml.test_split,
            random_state=42, stratify=y_enc,
        )

        results = {}
        model_configs = self._get_model_configs()

        for name, model in model_configs.items():
            print(f"\n  🔧 Training {name}...")
            t0 = time.time()
            model.fit(X_train, y_train)
            train_time = time.time() - t0

            y_pred = model.predict(X_test)
            accuracy = float(np.mean(y_pred == y_test))
            f1 = float(f1_score(y_test, y_pred, average="weighted"))

            cv_scores = cross_val_score(
                model, X_scaled, y_enc, cv=settings.ml.cv_folds, scoring="accuracy"
            )

            results[name] = {
                "accuracy": accuracy,
                "f1_score": f1,
                "cv_mean": float(cv_scores.mean()),
                "cv_std": float(cv_scores.std()),
                "train_time": train_time,
            }
            self.models[name] = model

            print(f"      Accuracy: {accuracy:.4f} | F1: {f1:.4f} | "
                  f"CV: {cv_scores.mean():.4f}±{cv_scores.std():.4f} | "
                  f"Time: {train_time:.2f}s")

        self.best_model_name = max(results, key=lambda k: results[k]["f1_score"])
        best = self.models[self.best_model_name]

        print(f"\n  🏆 Best model: {self.best_model_name}")
        print(f"\n  📋 Classification Report ({self.best_model_name}):")
        y_pred_best = best.predict(X_test)
        print(classification_report(
            y_test, y_pred_best,
            target_names=self.label_encoder.classes_,
        ))

        self._save_artifacts(feature_cols)

        total_time = time.time() - start_time
        print(f"  ⏱️  Total training time: {total_time:.2f}s")
        print("═" * 60)

        return results

    def _get_model_configs(self) -> dict:
        """Initialize all model architectures."""
        models = {
            "random_forest": RandomForestClassifier(
                n_estimators=200, max_depth=25,
                min_samples_split=5, min_samples_leaf=2,
                random_state=42, n_jobs=-1,
            ),
        }

        try:
            from xgboost import XGBClassifier
            models["xgboost"] = XGBClassifier(
                n_estimators=200, max_depth=8, learning_rate=0.1,
                subsample=0.8, colsample_bytree=0.8,
                random_state=42, n_jobs=-1,
                eval_metric="mlogloss", verbosity=0,
            )
        except ImportError:
            print("  ⚠️  XGBoost not installed, skipping...")

        try:
            from lightgbm import LGBMClassifier
            models["lightgbm"] = LGBMClassifier(
                n_estimators=200, max_depth=8, learning_rate=0.1,
                subsample=0.8, colsample_bytree=0.8,
                random_state=42, n_jobs=-1, verbose=-1,
            )
        except ImportError:
            print("  ⚠️  LightGBM not installed, skipping...")

        return models

    def _save_artifacts(self, feature_cols: list[str]):
        """Persist model, scaler, encoder, and metadata."""
        joblib.dump(self.models[self.best_model_name], self.model_dir / "best_model.joblib")
        joblib.dump(self.scaler, self.model_dir / "scaler.joblib")
        joblib.dump(self.label_encoder, self.model_dir / "label_encoder.joblib")
        joblib.dump(feature_cols, self.model_dir / "feature_columns.joblib")

        for name, model in self.models.items():
            joblib.dump(model, self.model_dir / f"model_{name}.joblib")

        print(f"  💾 Artifacts saved to {self.model_dir}/")