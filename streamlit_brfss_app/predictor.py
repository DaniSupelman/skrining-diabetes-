"""Utilities for loading and validating the trained BRFSS diabetes model."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "best_diabetes_model.joblib"
METADATA_FILE = BASE_DIR / "model_metadata.json"


class ArtifactError(RuntimeError):
    """Raised when the trained model or its metadata is missing/inconsistent."""


def load_artifacts(
    model_path: Path = MODEL_FILE,
    metadata_path: Path = METADATA_FILE,
) -> tuple[Any, dict[str, Any]]:
    """Load the serialized model and metadata, then validate their schema."""
    if not model_path.is_file():
        raise ArtifactError(f"File model tidak ditemukan: {model_path.name}")
    if not metadata_path.is_file():
        raise ArtifactError(f"File metadata tidak ditemukan: {metadata_path.name}")

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"Metadata tidak dapat dibaca: {exc}") from exc

    try:
        model = joblib.load(model_path)
    except Exception as exc:  # joblib may raise several serialization exceptions
        raise ArtifactError(
            "Model gagal dimuat. Pastikan scikit-learn sesuai versi saat model dilatih (1.6.1). "
            f"Detail: {exc}"
        ) from exc

    features = metadata.get("features")
    if not isinstance(features, list) or not features:
        raise ArtifactError("Metadata tidak memiliki daftar fitur yang valid.")

    model_features = getattr(model, "feature_names_in_", None)
    if model_features is not None and list(model_features) != features:
        raise ArtifactError(
            "Urutan fitur di metadata berbeda dengan urutan fitur pada model. "
            "Jangan mengubah urutan fitur secara manual."
        )

    n_features = getattr(model, "n_features_in_", None)
    if n_features is not None and int(n_features) != len(features):
        raise ArtifactError(
            f"Jumlah fitur model ({n_features}) tidak sama dengan metadata ({len(features)})."
        )

    target_classes = [int(value) for value in getattr(model, "classes_", [])]
    expected_classes = sorted(int(value) for value in metadata.get("class_mapping", {}).keys())
    if target_classes and expected_classes and target_classes != expected_classes:
        raise ArtifactError(
            f"Kelas model {target_classes} tidak sesuai dengan metadata {expected_classes}."
        )

    return model, metadata


def predict_one(model: Any, metadata: Mapping[str, Any], values: Mapping[str, Any]) -> int:
    """Run one prediction using exactly the feature order stored in metadata."""
    features = metadata["features"]
    missing = [feature for feature in features if feature not in values]
    if missing:
        raise ValueError("Input belum lengkap: " + ", ".join(missing))

    # Keep the original names and exact order expected by the saved pipeline.
    row = pd.DataFrame(
        [[float(values[feature]) for feature in features]],
        columns=features,
    )
    prediction = model.predict(row)
    return int(prediction[0])
