"""services 테스트: 네트워크는 전부 가짜 클라이언트로 대체한다."""
import io
import sys
import types as pytypes
import wave

import numpy as np
import pytest

from mouthlingo.services import gemini, mic, tts


class FakeModels:
    def __init__(self, text=None, audio=None, error=None):
        self.text, self.audio, self.error = text, audio, error
        self.calls = []

    def generate_content(self, model, contents, config=None):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.error:
            raise self.error
        part = pytypes.SimpleNamespace(inline_data=pytypes.SimpleNamespace(data=self.audio))
        cand = pytypes.SimpleNamespace(content=pytypes.SimpleNamespace(parts=[part]))
        return pytypes.SimpleNamespace(text=self.text, candidates=[cand])


class FakeClient:
    def __init__(self, **kw):
        self.models = FakeModels(**kw)


@pytest.fixture(autouse=True)
def no_key(monkeypatch, tmp_path):
    """기본은 키 없음 + 캐시는 임시 폴더."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(tts, "CACHE_DIR", tmp_path / "tts")
    gemini.reset_client()
    yield
    gemini.reset_client()


# ---------------------------------------------------------------- gemini

def test_no_key_means_offline():
    assert gemini.get_client() is None
    assert not gemini.is_available()


@pytest.mark.parametrize("score,band", [(85, "pass"), (70, "pass"), (60, "close"), (49, "retry")])
def test_score_band(score, band):
    assert gemini.score_band(score) == band


def test_feedback_offline_mentions_segment():
    msg = gemini.feedback_text("think", 55, wrong_segment="th")
    assert "think" in msg and "th" in msg


def test_feedback_uses_gemini_text():
    c = FakeClient(text="혀끝을 윗니 사이로 살짝 내밀어 보세요.")
    assert gemini.feedback_text("think", 40, "th", client=c) == "혀끝을 윗니 사이로 살짝 내밀어 보세요."
    prompt = c.models.calls[0]["contents"][0]
    assert "think" in prompt and "th" in prompt


def test_feedback_attaches_audio_only():
    c = FakeClient(text="좋아요")
    gemini.feedback_text("very", 60, audio_wav=mic.to_wav_bytes(np.zeros(160)), client=c)
    contents = c.models.calls[0]["contents"]
    assert len(contents) == 2
    assert contents[1].inline_data.mime_type == "audio/wav"


@pytest.mark.parametrize("err", [ConnectionError("offline"), RuntimeError("429 RESOURCE_EXHAUSTED")])
def test_feedback_falls_back_on_error(err):
    msg = gemini.feedback_text("apple", 90, client=FakeClient(error=err))
    assert msg == gemini.offline_feedback("apple", 90)


def test_lesson_parses_json():
    c = FakeClient(text='[{"text": "thank", "hint": "혀 내밀기"}, {"text": "very"}, {"bad": 1}]')
    items = gemini.generate_lesson("en", 3, n=5, client=c)
    assert items == [{"text": "thank", "hint": "혀 내밀기"}, {"text": "very", "hint": ""}]


@pytest.mark.parametrize("text", [None, "죄송해요", "[not json"])
def test_lesson_falls_back(text):
    items = gemini.generate_lesson("ja", 1, n=3, client=FakeClient(text=text))
    assert items == gemini.offline_lesson("ja", 1, 3)
    assert len(items) == 3


@pytest.mark.parametrize("lang", ["ko", "ja", "en"])
@pytest.mark.parametrize("level", [0, 1, 2, 3, 4, 9])
def test_offline_lesson_every_level(lang, level):
    items = gemini.offline_lesson(lang, level)
    assert items and all(i["text"] for i in items)


# ---------------------------------------------------------------- tts

def _wav_ok(data):
    with wave.open(io.BytesIO(data), "rb") as w:
        return w.getframerate() == tts.PCM_RATE and w.getnframes() > 0


def test_pcm_is_wrapped_and_cached():
    c = FakeClient(audio=b"\x01\x00" * 2400)
    p1 = tts.synthesize("안녕하세요", "ko", client=c)
    assert p1 and p1.exists() and _wav_ok(p1.read_bytes())
    p2 = tts.synthesize("안녕하세요", "ko", client=c)
    assert p1 == p2 and len(c.models.calls) == 1  # 두 번째는 캐시


def test_wav_response_kept_as_is():
    wav = tts.pcm_to_wav(b"\x00\x00" * 100)
    assert tts.gemini_tts("hi", client=FakeClient(audio=wav)) == wav


def test_cache_key_depends_on_lang_and_voice():
    a = tts.cache_path("hello", "en", "Kore")
    assert a != tts.cache_path("hello", "ja", "Kore")
    assert a != tts.cache_path("hello", "en", "Puck")
    assert a == tts.cache_path("hello", "en", "Kore")


def test_tts_request_config():
    c = FakeClient(audio=b"\x00\x00" * 10)
    tts.gemini_tts("hi", voice="Puck", client=c)
    cfg = c.models.calls[0]["config"]
    assert cfg["response_modalities"] == ["AUDIO"]
    assert cfg["speech_config"]["voice_config"]["prebuilt_voice_config"]["voice_name"] == "Puck"


def test_speak_falls_back_to_offline(monkeypatch):
    spoken = []
    monkeypatch.setattr(tts, "speak_offline", lambda t, l: spoken.append((t, l)) or True)
    assert tts.speak("hello", "en", client=FakeClient(error=TimeoutError())) == "offline"
    assert tts.speak("hello", "en") == "offline"  # 키 없음
    assert spoken == [("hello", "en")] * 2


def test_speak_uses_gemini_when_playable(monkeypatch):
    monkeypatch.setattr(tts, "play_wav", lambda p, block=True: True)
    monkeypatch.setattr(tts, "speak_offline", lambda t, l: pytest.fail("오프라인으로 가면 안 됨"))
    assert tts.speak("hi", "en", client=FakeClient(audio=b"\x00\x00" * 10)) == "gemini"


def test_speak_none_when_everything_fails(monkeypatch):
    monkeypatch.setattr(tts, "speak_offline", lambda t, l: False)
    assert tts.speak("hi") == "none"


def test_speak_offline_handles_missing_engine(monkeypatch):
    broken = pytypes.ModuleType("pyttsx3")
    broken.init = lambda: (_ for _ in ()).throw(RuntimeError("no driver"))
    monkeypatch.setitem(sys.modules, "pyttsx3", broken)
    assert tts.speak_offline("hi", "en") is False


# ---------------------------------------------------------------- mic

def test_to_wav_bytes_float_and_int():
    for audio in (np.linspace(-1, 1, 1600, dtype=np.float32), np.zeros(1600, dtype=np.int16)):
        with wave.open(io.BytesIO(mic.to_wav_bytes(audio, 16000)), "rb") as w:
            assert (w.getframerate(), w.getnchannels(), w.getnframes()) == (16000, 1, 1600)


def test_rms_level():
    assert mic.rms_level(mic.to_wav_bytes(np.zeros(100))) == 0.0
    assert mic.rms_level(mic.to_wav_bytes(np.full(100, 0.5))) == pytest.approx(0.5, abs=1e-3)


def test_record_with_fake_sounddevice(monkeypatch):
    fake = pytypes.ModuleType("sounddevice")
    fake.rec = lambda n, samplerate, channels, dtype, device=None: np.ones((n, channels), dtype=np.int16)
    fake.wait = lambda: None
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    with wave.open(io.BytesIO(mic.record(0.5, 16000)), "rb") as w:
        assert w.getnframes() == 8000


def test_try_record_without_device(monkeypatch):
    fake = pytypes.ModuleType("sounddevice")
    fake.rec = lambda *a, **k: (_ for _ in ()).throw(OSError("no input device"))
    fake.wait = lambda: None
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    assert mic.try_record(1.0) is None
    with pytest.raises(mic.MicError):
        mic.record(1.0)
    with pytest.raises(ValueError):
        mic.record(0)
