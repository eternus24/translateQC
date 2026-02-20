import numpy as np

def predict_quality(model, scaler, source, translation):
    ko_len = len(source)
    end_punct = int(translation.endswith(('.', '?', '!')))

    # ⚠️ 학습과 동일한 feature 순서
    X = np.array([[ko_len, end_punct]])
    X = scaler.transform(X)

    return float(model.predict(X, verbose=0)[0][0])