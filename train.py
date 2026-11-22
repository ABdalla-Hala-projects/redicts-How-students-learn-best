import os
import numpy as np
import pandas as pd
import joblib
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

NUM = ["study_hours", "sleep_hours", "attendance", "prev_gpa", "distraction"]
METHODS = ["practice_tests", "flashcards", "group_study", "reading_notes", "video_lectures"]
REAL_DATA = "data/user_data.csv"
MODEL_PATH = "study_predictor.keras"
SCALER_PATH = "scaler.pkl"
REAL_REPEAT = 5  # each real row counts this many times during training
SYNTHETIC_ROWS = 3000


def make_synthetic(n=SYNTHETIC_ROWS, seed=42):
    """Same generator as your Colab notebook."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "study_hours": rng.uniform(2, 30, n),
        "sleep_hours": rng.uniform(4, 10, n),
        "attendance": rng.uniform(50, 100, n),
        "prev_gpa": rng.uniform(1.5, 4.0, n),
        "distraction": rng.uniform(0, 10, n),
        "method": rng.choice(METHODS, n),
    })
    method_effect = df["method"].map({
        "practice_tests": 6, "flashcards": 4, "group_study": 1,
        "reading_notes": 0, "video_lectures": -1,
    }).astype(float)
    method_effect += np.where(df["method"] == "group_study", 0.4 * df["distraction"] - 2, 0)
    marks = (25 + 0.8 * df["study_hours"] + 0.15 * df["attendance"]
             + 8 * df["prev_gpa"] - 0.9 * df["distraction"]
             - 0.5 * np.abs(df["sleep_hours"] - 8) + method_effect
             + rng.normal(0, 4, n))
    df["marks"] = np.clip(marks, 0, 100).round(1)
    return df


def load_training_data():
    """Synthetic data plus any real user rows saved in data/user_data.csv."""
    syn = make_synthetic()
    if os.path.exists(REAL_DATA):
        real = pd.read_csv(REAL_DATA)
        if len(real) > 0:
            real_rep = pd.concat([real] * REAL_REPEAT, ignore_index=True)
            return pd.concat([syn, real_rep], ignore_index=True), len(real)
    return syn, 0


def preprocess(d, scaler):
    numeric = scaler.transform(d[NUM])
    onehot = (pd.get_dummies(d["method"])
              .reindex(columns=METHODS, fill_value=0)
              .values.astype(float))
    return np.hstack([numeric, onehot]).astype("float32")


def train_and_save():
    """Retrain on synthetic + user data, then save the model and scaler."""
    df, real_count = load_training_data()
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    scaler = StandardScaler().fit(train_df[NUM])
    X_train = preprocess(train_df, scaler)
    X_test = preprocess(test_df, scaler)
    y_train = train_df["marks"].values.astype("float32")
    y_test = test_df["marks"].values.astype("float32")

    keras.utils.set_random_seed(42)
    model = keras.Sequential([
        keras.layers.Input(shape=(X_train.shape[1],)),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(1),
    ])
    model.compile(optimizer=keras.optimizers.Adam(0.001), loss="mse", metrics=["mae"])
    model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=200,
        batch_size=32,
        verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)],
    )

    y_pred = model.predict(X_test, verbose=0).flatten()
    metrics = {
        "mae": round(float(mean_absolute_error(y_test, y_pred)), 2),
        "r2": round(float(r2_score(y_test, y_pred)), 3),
        "rows": len(df),
        "real_rows": real_count,
    }

    model.save(MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    return metrics


if __name__ == "__main__":
    # Run `python train.py` once locally to create the model files before deploying
    print(train_and_save())
