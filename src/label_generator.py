import numpy as np

def generate_quality_score(df):
    df = df.copy()

    # 🔑 label 생성용으로만 en_len 계산
    en_len = df['translation'].astype(str).apply(len)

    ratio = en_len / (df['ko_len'] + 1e-6)
    score = np.exp(-abs(ratio - 1.1))

    df['quality_score'] = score.clip(0, 1)
    return df