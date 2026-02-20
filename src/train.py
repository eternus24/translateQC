# src/train.py

import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import EarlyStopping

from src.model import build_baseline
from src.config import MODEL_PATH, SCALER_PATH
from src.data_loader import load_raw_data
from src.preprocessing import clean_dataframe
from src.feature_engineering import make_features
from src.label_generator import generate_quality_score


def train_model(df):
    X = df[['ko_len', 'end_punct']]
    y = df['quality_score']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = build_baseline(X_train.shape[1])

    model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=50,
        batch_size=32,
        callbacks=[EarlyStopping(patience=5, restore_best_weights=True)],
        verbose=1
    )

    model.save(MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    return model, scaler


def main():
    print("🚀 Training started...")

    df = load_raw_data()
    df = clean_dataframe(df)
    df = make_features(df)
    df = generate_quality_score(df)

    train_model(df)

    print("✅ Training finished!")


if __name__ == "__main__":
    main()