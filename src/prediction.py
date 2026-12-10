"""Load the trained prototype, predict risk, and apply the real-time safety layer."""
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "flood_model.pkl"
FEATURES = ["Rainfall_mm", "Water_Level_m", "Humidity_percent", "Temperature_C"]
LABELS = ["LOW", "MEDIUM", "HIGH"]
INPUT_RANGES = {
    "Rainfall_mm": (0.0, 500.0),
    "Water_Level_m": (0.0, 10.0),
    "Humidity_percent": (0.0, 100.0),
    "Temperature_C": (-10.0, 50.0),
}


@lru_cache(maxsize=1)
def load_bundle() -> dict:
    """Load the saved model. If the .pkl is missing, unreadable, or was saved with a
    different scikit-learn version, retrain from data/flood_data.csv (synthetic) instead."""
    import sklearn

    try:
        bundle = joblib.load(MODEL_PATH)
        if bundle.get("sklearn_version") == sklearn.__version__:
            return bundle
    except Exception:  # version mismatch / corrupt / missing file
        pass

    from src.data_analysis import load_dataset
    from src.training import train_bundle

    df = load_dataset()
    if df is None:
        import generate_data
        df = generate_data.generate()
    bundle = train_bundle(df)
    bundle["retrained_at_runtime"] = True
    try:  # best effort; read-only deployments just skip this
        joblib.dump(bundle, MODEL_PATH)
    except OSError:
        pass
    return bundle


def validate_input(data: dict) -> dict:
    clean = {}
    for name, (lo, hi) in INPUT_RANGES.items():
        value = data.get(name)
        if value is None:
            raise ValueError(f"Missing value: {name}")
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"Invalid number: {name}")
        if value != value or not lo <= value <= hi:
            raise ValueError(f"{name} must be between {lo} and {hi}")
        clean[name] = value
    return clean


def predict_risk(data: dict):
    """Return (label, {label: probability}) from the RandomForest prototype."""
    bundle = load_bundle()
    clean = validate_input(data)
    row = pd.DataFrame([[clean[f] for f in bundle["features"]]], columns=bundle["features"])
    model = bundle["model"]
    probs = model.predict_proba(row)[0]
    prob_map = {str(c): float(p) for c, p in zip(model.classes_, probs)}
    label = str(model.predict(row)[0])
    return label, prob_map


def apply_realtime_safety_layer(model_pred: str, model_probs: dict, data: dict) -> dict:
    """Rule-based layer (NOT machine learning) using real station status counts.

    data: {"overbank": int|None, "warning_critical": int|None}
    Never lowers the AI result; only raises it.
    """
    overbank = int((data or {}).get("overbank") or 0)
    warn = int((data or {}).get("warning_critical") or 0)
    final, reason = model_pred, "ไม่มีสถานีที่ล้นตลิ่งหรืออยู่ในระดับเตือนภัย จึงคงผลของ AI"

    if overbank > 0:
        final = "HIGH"
        reason = f"พบสถานีล้นตลิ่ง {overbank} แห่ง จึงยกระดับเป็น HIGH"
    elif warn > 0 and LABELS.index(model_pred) < LABELS.index("MEDIUM"):
        final = "MEDIUM"
        reason = f"พบสถานีระดับเฝ้าระวัง/วิกฤต {warn} แห่ง จึงยกระดับอย่างน้อย MEDIUM"

    return {"final": final, "changed": final != model_pred, "reason": reason,
            "model_pred": model_pred, "model_probs": model_probs}
