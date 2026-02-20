import streamlit as st
import pandas as pd
import joblib
from tensorflow.keras.models import load_model

from src.predict import predict_quality
from src.hf_translate import hf_translate_ko_to_en
from src.google_translate import translate_ko_to_en
from src.config import MODEL_PATH, SCALER_PATH


# ===============================
# 기본 설정
# ===============================
st.set_page_config(page_title="번역 품질 비교", layout="wide")
st.title("번역 품질 비교 (Baseline vs Google)")
st.caption("AI 기반 번역 품질 예측 모델을 활용한 구조적 안정도 비교")


# ===============================
# 모델 로드 (캐싱)
# ===============================
@st.cache_resource
def load_resources():
    model = load_model(MODEL_PATH, compile=False)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


model, scaler = load_resources()


# ===============================
# 사용자 입력
# ===============================
source = st.text_area(
    "한국어 문장을 입력하세요",
    height=120,
    placeholder="예: 딥러닝은 어렵다."
)


# ===============================
# 실행
# ===============================
if st.button("번역 및 비교"):

    if not source.strip():
        st.warning("⚠️ 문장을 입력해주세요.")
        st.stop()

    with st.spinner("번역 및 품질 예측 중..."):
        try:
            # 번역
            hf_tr = hf_translate_ko_to_en(source)
            gg_tr = translate_ko_to_en(source)

            # 품질 예측
            score_hf = predict_quality(model, scaler, source, hf_tr)
            score_gg = predict_quality(model, scaler, source, gg_tr)

        except Exception as e:
            st.error(f"처리 중 오류가 발생했습니다: {e}")
            st.stop()

    # ===============================
    # 결과 출력
    # ===============================
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Baseline 번역 (HuggingFace)")
        st.write(hf_tr)
        st.metric("구조적 안정도 점수", f"{score_hf:.3f}")

    with col2:
        st.subheader("Google 번역")
        st.write(gg_tr)
        st.metric("구조적 안정도 점수", f"{score_gg:.3f}")

    # ===============================
    # 비교 결과 해석
    # ===============================
    st.divider()

    if score_hf > score_gg:
        st.success("👉 Baseline 번역이 구조적으로 더 안정적인 패턴을 보입니다.")
    elif score_hf < score_gg:
        st.success("👉 Google 번역이 구조적으로 더 안정적인 패턴을 보입니다.")
    else:
        st.info("👉 두 번역 결과는 구조적으로 유사한 수준입니다.")

    st.caption(
        "※ 구조적 안정도 점수는 문장 길이 및 구조적 특성을 기반으로 "
        "AI 모델이 예측한 상대적 품질 지표입니다."
    )
    
    # ===============================
    # 전처리 데이터 표
    # ===============================
    st.divider()
    st.subheader("전처리된 데이터 예시")
    st.caption("모델 학습에 사용된 전처리 완료 데이터 일부")

    # 전처리된 데이터 로드 (예: CSV)
    @st.cache_data
    def load_preprocessed_df():
        return pd.read_csv("data/processed/quality_features.csv")

    df_pre = load_preprocessed_df()

    show_cols = ["src_len", "end_punct", "quality_score"]
    st.dataframe(df_pre[show_cols].head(10))