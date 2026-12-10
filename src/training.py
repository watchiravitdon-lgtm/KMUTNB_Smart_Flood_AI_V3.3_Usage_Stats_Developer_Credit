"""Train the RandomForest prototype (shared by train_model.py and the runtime fallback)."""
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split

FEATURES = ["Rainfall_mm", "Water_Level_m", "Humidity_percent", "Temperature_C"]
LABELS = ["LOW", "MEDIUM", "HIGH"]


def train_bundle(df) -> dict:
    X, y = df[FEATURES], df["Risk"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42,
                                   class_weight="balanced")
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_te, pred, average="weighted", zero_division=0)
    metrics = {
        "accuracy": float(accuracy_score(y_te, pred)),
        "precision": float(prec), "recall": float(rec), "f1": float(f1),
        "report": classification_report(y_te, pred, labels=LABELS, output_dict=True,
                                        zero_division=0),
        "confusion_matrix": confusion_matrix(y_te, pred, labels=LABELS).tolist(),
        "labels": LABELS, "n_rows": int(len(df)), "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)), "n_estimators": int(model.n_estimators),
        "data_source": "synthetic",
    }
    return {"model": model, "features": FEATURES, "metrics": metrics,
            "importances": {f: float(v) for f, v in zip(FEATURES, model.feature_importances_)},
            "sklearn_version": sklearn.__version__, "retrained_at_runtime": False}
