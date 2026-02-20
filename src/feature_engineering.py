import pandas as pd

def make_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 1️⃣ 원문 길이
    df["src_len"] = df["source"].astype(str).str.len()

    # 2️⃣ 번역문 문장 끝 구두점 여부
    df["end_punct"] = (
        df["google_translation"]
        .astype(str)
        .str.strip()
        .str.endswith(('.', '?', '!'))
        .astype(int)
    )

    # 3️⃣ 품질 점수 (0 ~ 1)
    df["quality_score"] = (
        (df["src_len"] >= 20).astype(int) * 0.5 +
        df["end_punct"] * 0.5
    )

    return df