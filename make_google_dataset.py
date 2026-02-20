import pandas as pd
from src.data_loader import load_raw_data
from src.preprocessing import clean_dataframe
from src.google_translate import translate_ko_to_en

# ===============================
# 설정값
# ===============================
MAX_ROWS = None
PRINT_EVERY = 1000
CHECKPOINT_EVERY = 5000

# ===============================
# 데이터 로드
# ===============================
print("📥 데이터 로드 중...")
df = load_raw_data()
df = clean_dataframe(df)

if MAX_ROWS is not None:
    df = df.head(MAX_ROWS)

total = len(df)
print(f"📊 번역 대상 문장 수: {total}")

# ===============================
# 번역 수행
# ===============================
dataset_translations = []
google_translations = []

for i, row in df.iterrows():
    source = row["source"]
    dataset_tr = row["translation"]

    google_tr = ""

    # 이미 번역된 문장은 재사용
    if isinstance(dataset_tr, str) and dataset_tr.strip():
        google_tr = dataset_tr
    else:
        try:
            google_tr = translate_ko_to_en(source)
        except Exception as e:
            print(f"❌ 번역 실패 (index={i}): {e}")

    dataset_translations.append(dataset_tr)
    google_translations.append(google_tr)

    if (i + 1) % PRINT_EVERY == 0:
        print(f"⏳ 번역 진행 중... {i + 1}/{total} ({(i + 1) / total * 100:.2f}%)")

    # -------------------------------
    # 중간 저장 (안전)
    # -------------------------------
    if (i + 1) % CHECKPOINT_EVERY == 0:
        checkpoint_len = len(google_translations)
        checkpoint_df = pd.DataFrame({
            "source": df["source"].iloc[:checkpoint_len].values,
            "dataset_translation": dataset_translations,
            "google_translation": google_translations
        })
        checkpoint_df.to_csv(
            "data/processed/dataset_with_google_checkpoint.csv",
            index=False,
            encoding="utf-8-sig"
        )

# ===============================
# 최종 결과 DataFrame 생성
# ===============================
final_len = len(google_translations)

result_df = pd.DataFrame({
    "source": df["source"].iloc[:final_len].values,
    "dataset_translation": dataset_translations,
    "google_translation": google_translations
})

# ===============================
# feature / quality_score 생성
# ===============================
result_df["src_len"] = result_df["source"].astype(str).str.len()

result_df["end_punct"] = (
    result_df["google_translation"]
    .astype(str)
    .str.strip()
    .str.endswith(('.', '?', '!'))
    .astype(int)
)

result_df["quality_score"] = (
    (result_df["src_len"] >= 20).astype(int) * 0.5 +
    result_df["end_punct"] * 0.5
)

# ===============================
# 저장
# ===============================
# 1️⃣ 번역 + feature 전체
result_df.to_csv(
    "data/processed/dataset_with_google.csv",
    index=False,
    encoding="utf-8-sig"
)

# 2️⃣ feature 전용 (Streamlit / 모델용)
result_df[["src_len", "end_punct", "quality_score"]].to_csv(
    "data/processed/quality_features.csv",
    index=False,
    encoding="utf-8-sig"
)

print("✅ dataset_with_google.csv / quality_features.csv 생성 완료")