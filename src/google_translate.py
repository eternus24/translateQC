from google.cloud import translate_v2 as translate

def translate_ko_to_en(text: str) -> str:
    client = translate.Client()  # GOOGLE_APPLICATION_CREDENTIALS 자동 인식
    result = client.translate(
        text,
        source_language='ko',
        target_language='en'
    )
    return result['translatedText']