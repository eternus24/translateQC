from transformers import pipeline

translator = pipeline(
    "translation",
    model="Helsinki-NLP/opus-mt-ko-en",
    framework="pt"   # 🔑 이 줄이 핵심 (PyTorch 강제)
)

def hf_translate_ko_to_en(text: str) -> str:
    result = translator(text, max_length=256)
    return result[0]["translation_text"]