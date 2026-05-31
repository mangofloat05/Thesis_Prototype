from __future__ import annotations

from pathlib import Path
import random

import numpy as np
from joblib import dump
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


HEAD_SPOT_TYPES = ["A", "B", "C", "D", "E"]
HEAD_SPOT_CODE = {value: idx for idx, value in enumerate(HEAD_SPOT_TYPES)}


def generate_dummy_data(sample_count: int = 240, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)

    features: list[list[float]] = []
    labels: list[str] = []

    for _ in range(sample_count):
        is_female = rng.random() < 0.55

        if is_female:
            wld = rng.gauss(5.07, 0.6)
            mgv = rng.gauss(134.3, 2.5)
            head_spot = rng.choices(["A", "B", "C", "D", "E"], weights=[5, 2, 1, 2, 5], k=1)[0]
        else:
            wld = rng.gauss(2.54, 0.5)
            mgv = rng.gauss(137.6, 2.5)
            head_spot = rng.choices(["A", "B", "C", "D", "E"], weights=[2, 2, 5, 2, 1], k=1)[0]

        score = 1.0 if wld >= 3.8 else -1.0
        if head_spot in {"A", "E"}:
            score += 0.4
        elif head_spot == "C":
            score -= 0.4
        score += 0.2 if mgv < 136.0 else -0.2

        label = "Female" if score > 0 else "Male"

        features.append([wld, HEAD_SPOT_CODE[head_spot], mgv])
        labels.append(label)

    return np.array(features, dtype=float), np.array(labels, dtype=str)


def train_model() -> Path:
    x, y = generate_dummy_data()

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42, stratify=y
    )

    model = DecisionTreeClassifier(max_depth=4, random_state=42)
    model.fit(x_train, y_train)

    accuracy = model.score(x_test, y_test)
    print(f"Validation accuracy (dummy data): {accuracy:.3f}")

    model_dir = Path(__file__).resolve().parent / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "chick_sex_tree.joblib"
    dump(model, model_path)

    print(f"Saved model to {model_path}")
    return model_path


if __name__ == "__main__":
    train_model()
