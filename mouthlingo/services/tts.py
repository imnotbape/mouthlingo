"""음성 출력: Gemini TTS 우선, 실패 시 pyttsx3 오프라인 대체."""


def speak(text: str, lang: str = "ko"):
    """텍스트를 읽어 준다. TODO: Gemini TTS 연동."""
    import pyttsx3
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()
