"""Illustrative baseline, NOT a verified reproduction of the missing Sheet 3."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.datasets import load_wine
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, cross_val_score
from sklearn.metrics import accuracy_score, mean_absolute_error
from supervised_prediction import classification_models

SEED = 42

def main():
    lines = ["ILLUSTRATIVE WALKTHROUGH (Sheet 3 not supplied)"]
    wine = load_wine()
    Xd, Xt, yd, yt = train_test_split(
        wine.data, wine.target, test_size=.2, random_state=SEED, stratify=wine.target
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = {k: v for k, v in classification_models().items() if k != "SVM (RBF)"}
    scores = {}
    for name, model in models.items():
        scores[name] = cross_val_score(model, Xd, yd, cv=cv, scoring="accuracy").mean()
        lines.append(f"{name}: validation accuracy = {scores[name]:.4f}")
    choice = max(scores, key=scores.get)
    pred = models[choice].fit(Xd, yd).predict(Xt)
    lines.append(f"Selected classifier: {choice}; held-out accuracy = {accuracy_score(yt, pred):.4f}")
    # An intentionally simple linear relationship for the baseline.
    X = np.arange(12, dtype=float).reshape(-1, 1)
    y = 5 + 3 * X.ravel()
    Xd, Xt, yd, yt = train_test_split(X, y, test_size=.25, random_state=SEED)
    cv = KFold(n_splits=3, shuffle=True, random_state=SEED)
    models = {"Dummy": DummyRegressor(strategy="mean"), "Linear": LinearRegression()}
    errors = {}
    for name, model in models.items():
        errors[name] = -cross_val_score(model, Xd, yd, cv=cv, scoring="neg_mean_absolute_error").mean()
        lines.append(f"{name}: validation MAE = {errors[name]:.4f}")
    choice = min(errors, key=errors.get)
    pred = models[choice].fit(Xd, yd).predict(Xt)
    lines.append(f"Selected regressor: {choice}; held-out MAE = {mean_absolute_error(yt, pred):.4f}")
    lines.append("Independent task changes: add SVM; replace linear sample with 20 noisy quadratic rows; add a polynomial pipeline.")
    report = "\n".join(lines) + "\n"
    Path(__file__).with_name("walkthrough_output.txt").write_text(report, encoding="utf-8")
    print(report, end="")

if __name__ == "__main__":
    main()
