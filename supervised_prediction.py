"""Week 03: compare supervised models without selecting on held-out data."""
from pathlib import Path
import csv
import numpy as np
from sklearn.datasets import load_wine
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, mean_absolute_error
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.svm import SVC
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
OUTPUT = Path(__file__).resolve().parent / "outputs"


def classification_models():
    """Scaling is learned within each validation fold, not before splitting."""
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0)),
    }


def regression_models():
    return {
        "Dummy (mean)": DummyRegressor(strategy="mean"),
        "Linear regression": LinearRegression(),
        "Polynomial (degree 2)": make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False),
            StandardScaler(), LinearRegression()
        ),
    }


def synthetic_data():
    """Fictional hours of testing and simulated testing workload."""
    x = np.arange(0, 20, dtype=float).reshape(-1, 1)
    # Fixed small deviations keep the target from being a perfect quadratic.
    noise = np.array([0, 2, -1, 1, -2, 0, 1, -1, 2, 0,
                      -2, 1, 0, -1, 2, -2, 1, 0, -1, 2])
    y = 8 + 3*x.ravel() + 0.55*x.ravel()**2 + noise
    return x, y


def validate_predict(model, X, n_features):
    """Check shape and finiteness; zero and negative numeric inputs are accepted."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] != n_features:
        raise ValueError(f"Provide at least one row with {n_features} feature(s).")
    if not np.isfinite(X).all():
        raise ValueError("Features must contain finite numeric values.")
    return model.predict(X)


def write_csv(path, headings, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headings)
        writer.writerows(rows)


def evaluate():
    OUTPUT.mkdir(exist_ok=True)
    lines = []
    def log(message=""):
        lines.append(str(message))

    wine = load_wine()
    X_dev, X_test, y_dev, y_test, id_dev, id_test = train_test_split(
        wine.data, wine.target, np.arange(len(wine.target)), test_size=0.2,
        random_state=SEED, stratify=wine.target
    )
    cv_class = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = classification_models()
    log("WEEK 03 - SUPERVISED PREDICTION COMPARISON")
    log("Seed: 42 | Model selection: development folds only")
    log("\nCLASSIFICATION - BUILT-IN WINE DATASET")
    log(f"Rows: {len(wine.target)} | Features: {wine.data.shape[1]} | Classes: {wine.target_names.tolist()}")
    log(f"Development: {len(y_dev)} | Held-out test: {len(y_test)}")
    log("Features: " + ", ".join(wine.feature_names))
    log("Target: cultivar category (0, 1, 2)")
    log("5-fold stratified development validation (accuracy; higher is better)")
    c_scores = {}
    c_rows = []
    for name, model in models.items():
        scores = cross_val_score(model, X_dev, y_dev, cv=cv_class, scoring="accuracy")
        c_scores[name] = scores.mean()
        c_rows.append([name, *scores, scores.mean(), scores.std()])
        log(f"{name:24} mean={scores.mean():.4f}  SD={scores.std():.4f}  folds={np.round(scores, 4)}")
    c_best = max(c_scores, key=c_scores.get)
    best_classifier = models[c_best].fit(X_dev, y_dev)
    predicted = validate_predict(best_classifier, X_test, wine.data.shape[1])
    accuracy = accuracy_score(y_test, predicted)
    matrix = confusion_matrix(y_test, predicted, labels=[0, 1, 2])
    log(f"Selected on validation: {c_best}")
    log(f"Held-out accuracy: {accuracy:.4f} ({(predicted == y_test).sum()}/{len(y_test)})")
    log("Confusion matrix (rows = actual, columns = predicted; class order 0,1,2)")
    log(matrix)
    log("First five held-out predictions (row index | actual | predicted):")
    for i, a, p in zip(id_test[:5], y_test[:5], predicted[:5]):
        log(f"{i:3} | {wine.target_names[a]} | {wine.target_names[p]}")
    mistakes = np.flatnonzero(predicted != y_test)
    if mistakes.size:
        i = mistakes[0]
        log(f"Observed error: row {id_test[i]} is {wine.target_names[y_test[i]]} but predicted {wine.target_names[predicted[i]]}.")
    else:
        log("Observation: no errors on these held-out rows; this does not guarantee perfect future accuracy.")

    X, y = synthetic_data()
    # Same split and folds for all three regression models.
    Xd, Xt, yd, yt = train_test_split(X, y, test_size=0.2, random_state=SEED)
    cv_reg = KFold(n_splits=4, shuffle=True, random_state=SEED)
    regressors = regression_models()
    log("\nREGRESSION - SELF-CREATED SYNTHETIC DATA")
    log(f"Rows: {len(y)} | Development: {len(yd)} | Held-out test: {len(yt)}")
    log("Feature: testing_hours; target: simulated_workload_points (numeric score)")
    log("4-fold development validation (MAE; lower is better)")
    r_scores = {}
    r_rows = []
    for name, model in regressors.items():
        scores = -cross_val_score(model, Xd, yd, cv=cv_reg, scoring="neg_mean_absolute_error")
        r_scores[name] = scores.mean()
        r_rows.append([name, *scores, scores.mean(), scores.std()])
        log(f"{name:24} mean={scores.mean():.4f}  SD={scores.std():.4f}  folds={np.round(scores, 4)}")
    r_best = min(r_scores, key=r_scores.get)
    best_regressor = regressors[r_best].fit(Xd, yd)
    estimates = validate_predict(best_regressor, Xt, 1)
    mae = mean_absolute_error(yt, estimates)
    log(f"Selected on validation: {r_best}")
    log(f"Held-out MAE: {mae:.4f} workload points")
    log("Held-out predictions (hours | actual | predicted | absolute error):")
    for x, actual, pred in zip(Xt.ravel(), yt, estimates):
        log(f"{x:5.1f} | {actual:7.2f} | {pred:9.2f} | {abs(pred-actual):7.2f}")
    log("\nObservation: the quadratic data-generating pattern favors a degree-2 model;")
    log("low synthetic error is not evidence of performance on real project data.")
    log("Classification predicts categories, whereas regression predicts numeric quantities.")

    write_csv(OUTPUT / "classification_validation.csv",
              ["model", "fold1", "fold2", "fold3", "fold4", "fold5", "mean_accuracy", "std_accuracy"], c_rows)
    write_csv(OUTPUT / "classification_predictions.csv",
              ["wine_row_index", "actual_class", "predicted_class"],
              zip(id_test, wine.target_names[y_test], wine.target_names[predicted]))
    write_csv(OUTPUT / "regression_data.csv", ["testing_hours", "simulated_workload_points"], zip(X.ravel(), y))
    write_csv(OUTPUT / "regression_validation.csv",
              ["model", "fold1", "fold2", "fold3", "fold4", "mean_mae", "std_mae"], r_rows)
    write_csv(OUTPUT / "regression_predictions.csv", ["testing_hours", "actual", "predicted", "absolute_error"],
              zip(Xt.ravel(), yt, estimates, np.abs(yt-estimates)))
    report = "\n".join(lines) + "\n"
    (OUTPUT / "actual_output.txt").write_text(report, encoding="utf-8")
    print(report, end="")
    # Two separate metrics with distinct axes; no misleading shared scale.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, vals, ylabel, title, color in [
        (axes[0], c_scores, "Mean validation accuracy", "Wine classification", "#176e85"),
        (axes[1], r_scores, "Mean validation MAE (units)", "Synthetic regression", "#cc6e38"),
    ]:
        bars = ax.bar(range(len(vals)), vals.values(), color=color, width=0.62)
        ax.set_xticks(range(len(vals)), list(vals), rotation=15, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].set_ylim(0, 1.12)
    axes[1].set_ylim(0, max(r_scores.values()) * 1.18)
    fig.suptitle("Development validation only")
    fig.tight_layout()
    fig.savefig(OUTPUT / "validation_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return c_best, accuracy, r_best, mae


if __name__ == "__main__":
    evaluate()
