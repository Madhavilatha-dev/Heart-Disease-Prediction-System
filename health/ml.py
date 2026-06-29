import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Location where model artifact will be saved
MODEL_DIR = Path(__file__).resolve().parent / "model_artifacts"
MODEL_PATH = MODEL_DIR / "heart_model.joblib"


def train_and_save_model(csv_path: str, overwrite: bool = True):
    """Train the model from csv_path and save pipeline+metadata to disk.

    Returns: dict with keys: accuracy, features, model_path
    """
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)

    features = ['age','sex','cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
    X = df[features]
    y = df['target']

    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=0)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(n_estimators=100, learning_rate=1.0, max_depth=1, random_state=0)),
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred))
    precision = float(precision_score(y_test, y_pred, zero_division=0))
    recall = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    cm = confusion_matrix(y_test, y_pred).tolist()

    artifact = {
        'pipeline': pipeline,
        'metrics': {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': cm,
        },
        'features': features,
    }

    joblib.dump(artifact, MODEL_PATH)
    return {'metrics': artifact['metrics'], 'features': features, 'model_path': str(MODEL_PATH)}


_LOADED = None


def load_model():
    """Lazy-load the saved artifact and cache it in memory."""
    global _LOADED
    if _LOADED is not None:
        return _LOADED
    if not MODEL_PATH.exists():
        return None
    _LOADED = joblib.load(MODEL_PATH)
    return _LOADED


def predict(list_data):
    """Predict using the saved pipeline.

    list_data: list or array with length equal to number of features
    Returns: (accuracy, prediction)
    """
    artifact = load_model()
    if artifact is None:
        raise FileNotFoundError(f"Model artifact not found at {MODEL_PATH}. Run 'python manage.py train_heart_model' to create it.")
    pipeline = artifact['pipeline']
    features = artifact['features']

    arr = np.array(list_data, dtype=float).reshape(1, -1)
    pred = pipeline.predict(arr)
    # metrics are stored under artifact['metrics']
    accuracy = artifact.get('metrics', {}).get('accuracy', 0.0)
    # return percent accuracy and a scalar prediction (0 or 1)
    return (accuracy * 100, int(pred[0]))
