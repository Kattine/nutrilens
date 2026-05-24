"""CLIP-feature + XGBoost classifier with Optuna hyperparameter tuning.

This is the deployed model. The decoupled architecture (frozen CLIP backbone
+ XGBoost head) enables (a) fast inference on CPU, (b) per-sample SHAP
attribution on the 512-dim feature space, and (c) easy retraining on new
classes without re-encoding old images.

Pipeline:
    1. Load precomputed CLIP features from data/processed/features/{split}.npz
    2. Optuna search over XGBoost hyperparameters using val Macro-F1
    3. Refit best config on train (val held for early stopping)
    4. Evaluate on test set using shared scripts.evaluation utilities
    5. Save artifacts: model, label encoder, study, classes, predictions
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import optuna
import xgboost as xgb
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder

from scripts.evaluation import (
    append_to_results_table,
    evaluate,
    plot_confusion_matrix,
    plot_per_class_f1,
)

FEATURES_DIR = Path("data/processed/features")
MODELS_DIR = Path("models")
OUTPUTS_DIR = Path("data/outputs")
RESULTS_CSV = OUTPUTS_DIR / "results_summary.csv"

N_TRIALS = 40
TUNING_SEED = 42


@dataclass
class FeatureBundle:
    """Container for one split's features and labels."""

    features: np.ndarray
    labels: np.ndarray
    paths: np.ndarray

    @classmethod
    def from_npz(cls, path: Path) -> "FeatureBundle":
        data = np.load(path, allow_pickle=True)
        return cls(
            features=data["features"].astype(np.float32),
            labels=data["labels"].astype(str),
            paths=data["paths"].astype(str),
        )


class CLIPXGBClassifier:
    """XGBoost classifier operating on precomputed CLIP embeddings."""

    def __init__(self) -> None:
        self.model: xgb.XGBClassifier | None = None
        self.label_encoder: LabelEncoder = LabelEncoder()
        self.best_params_: dict | None = None

    # ---------- core training API ----------

    def _make_model(self, params: dict) -> xgb.XGBClassifier:
        defaults = {
            "objective": "multi:softprob",
            "tree_method": "hist",
            "eval_metric": "mlogloss",
            "random_state": TUNING_SEED,
            "n_jobs": -1,
            "verbosity": 0,
        }
        return xgb.XGBClassifier(**{**defaults, **params})

    def _suggest_params(self, trial: optuna.Trial) -> dict:
        return {
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }

    def tune_and_fit(
        self,
        train: FeatureBundle,
        val: FeatureBundle,
        n_trials: int = N_TRIALS,
    ) -> optuna.Study:
        """Run Optuna tuning on val Macro-F1, then refit best params on train."""
        y_train = self.label_encoder.fit_transform(train.labels)
        y_val = self.label_encoder.transform(val.labels)

        def objective(trial: optuna.Trial) -> float:
            params = self._suggest_params(trial)
            model = self._make_model(params)
            model.fit(
                train.features,
                y_train,
                eval_set=[(val.features, y_val)],
                verbose=False,
            )
            preds = model.predict(val.features)
            return f1_score(y_val, preds, average="macro")

        sampler = optuna.samplers.TPESampler(seed=TUNING_SEED)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

        self.best_params_ = study.best_params
        self.model = self._make_model(study.best_params)
        self.model.fit(train.features, y_train, verbose=False)
        return study

    # ---------- inference API ----------

    def predict(self, features: np.ndarray) -> np.ndarray:
        assert self.model is not None, "Call tune_and_fit() or load() first."
        idx = self.model.predict(features)
        return self.label_encoder.inverse_transform(idx)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        assert self.model is not None
        return self.model.predict_proba(features)

    @property
    def classes_(self) -> list[str]:
        return list(self.label_encoder.classes_)

    # ---------- persistence ----------

    def save(self, path: Path) -> None:
        assert self.model is not None
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self.model,
                "label_encoder": self.label_encoder,
                "best_params": self.best_params_,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "CLIPXGBClassifier":
        obj = cls()
        bundle = joblib.load(path)
        obj.model = bundle["model"]
        obj.label_encoder = bundle["label_encoder"]
        obj.best_params_ = bundle.get("best_params")
        return obj


def save_study_artifacts(study: optuna.Study, out_dir: Path) -> None:
    """Persist Optuna study summary and visualizations."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # Best params as JSON
    with open(out_dir / "xgb_best_params.json", "w") as f:
        json.dump(
            {
                "best_value_macro_f1": study.best_value,
                "best_params": study.best_params,
                "n_trials": len(study.trials),
            },
            f,
            indent=2,
        )

    # Optuna visualizations (matplotlib backend, no plotly dep)
    try:
        from optuna.visualization.matplotlib import (
            plot_optimization_history,
            plot_param_importances,
        )
        import matplotlib.pyplot as plt

        fig = plot_optimization_history(study).figure
        fig.tight_layout()
        fig.savefig(out_dir / "optuna_history.png", dpi=150)
        plt.close(fig)

        fig = plot_param_importances(study).figure
        fig.tight_layout()
        fig.savefig(out_dir / "optuna_param_importance.png", dpi=150)
        plt.close(fig)
    except Exception as e:
        print(f"  (could not save Optuna plots: {e})")


def main() -> None:
    """End-to-end: load features, tune, train, evaluate, save artifacts."""
    print("Loading precomputed CLIP features ...")
    train = FeatureBundle.from_npz(FEATURES_DIR / "train.npz")
    val = FeatureBundle.from_npz(FEATURES_DIR / "val.npz")
    test = FeatureBundle.from_npz(FEATURES_DIR / "test.npz")
    print(f"  train={train.features.shape}, val={val.features.shape}, test={test.features.shape}")

    clf = CLIPXGBClassifier()
    print(f"\nTuning with Optuna ({N_TRIALS} trials, maximizing val Macro-F1) ...")
    study = clf.tune_and_fit(train, val, n_trials=N_TRIALS)
    print(f"\nBest val Macro-F1: {study.best_value:.4f}")
    print("Best params:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")

    # Save model + study artifacts
    model_path = MODELS_DIR / "clip_xgb.pkl"
    clf.save(model_path)
    save_study_artifacts(study, OUTPUTS_DIR / "tuning" / "clip_xgb")
    print(f"\nSaved model to {model_path}")

    # Evaluate on test
    print("\nEvaluating on test split ...")
    y_pred = clf.predict(test.features)
    y_proba = clf.predict_proba(test.features)
    result = evaluate(
        y_true=list(test.labels),
        y_pred=list(y_pred),
        class_names=clf.classes_,
        model_name="clip_xgb",
        split_name="test",
        y_proba=y_proba,
    )

    print(f"  Macro-F1:       {result.macro_f1:.4f}")
    print(f"  Top-1 Accuracy: {result.top1_accuracy:.4f}")
    print(f"  Top-3 Accuracy: {result.top3_accuracy:.4f}")
    print("\nPer-class F1:")
    for cls, f1 in sorted(result.per_class_f1.items(), key=lambda kv: kv[1]):
        print(f"  {cls:<20s} {f1:.4f}")

    plot_confusion_matrix(result, OUTPUTS_DIR / "figures" / "clip_xgb_confusion_matrix.png")
    plot_per_class_f1(result, OUTPUTS_DIR / "figures" / "clip_xgb_per_class_f1.png")
    append_to_results_table(result, RESULTS_CSV)
    print(f"\nResults appended to {RESULTS_CSV}")


if __name__ == "__main__":
    main()