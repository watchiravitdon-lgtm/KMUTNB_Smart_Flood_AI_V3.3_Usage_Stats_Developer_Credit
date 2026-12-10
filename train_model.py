"""Train the RandomForest prototype on the synthetic dataset and save it."""
from pathlib import Path

import joblib
import numpy as np

import generate_data
from src.data_analysis import load_dataset, save_feature_importance
from src.training import train_bundle

MODEL_PATH = Path(__file__).resolve().parent / "models" / "flood_model.pkl"


def main() -> None:
    df = load_dataset()
    if df is None:
        print("Dataset not found -> generating synthetic dataset")
        generate_data.main()
        df = load_dataset()

    bundle = train_bundle(df)
    m = bundle["metrics"]
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    save_feature_importance(bundle["importances"])

    print(f"Accuracy (synthetic test set): {m['accuracy']:.4f}")
    print(f"Weighted precision/recall/F1: {m['precision']:.4f} / {m['recall']:.4f} / {m['f1']:.4f}")
    print(np.array(m["confusion_matrix"]))
    print("Feature importance:", bundle["importances"])
    print(f"Saved model -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
