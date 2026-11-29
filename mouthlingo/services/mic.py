"""마이크 입력: sounddevice 로 녹음해 WAV 바이트로 돌려준다.

녹음 음성은 Gemini 피드백(services.gemini.feedback_text)에 선택적으로 넘길 수 있다.
"""
from __future__ import annotations

import io
import logging
import wave

import numpy as np

log = logging.getLogger(__name__)

DEFAULT_RATE = 16000  # 음성 인식/분석에 충분한 16kHz 모노


class MicError(RuntimeError):
    """마이크를 쓸 수 없을 때 (장치 없음, PortAudio 없음 등)."""


def to_wav_bytes(audio: np.ndarray, rate: int = DEFAULT_RATE) -> bytes:
    """float(-1~1) 또는 int16 배열을 16비트 WAV 바이트로 변환한다."""
    a = np.asarray(audio)
    if a.dtype != np.int16:
        a = (np.clip(a.astype(np.float32), -1.0, 1.0) * 32767).astype(np.int16)
    if a.ndim == 1:
        a = a[:, None]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(a.shape[1])
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(a.tobytes())
    return buf.getvalue()


def _sd():
    try:
        import sounddevice as sd
        return sd
    except Exception as e:  # OSError: PortAudio library not found 등
        raise MicError(f"sounddevice 를 쓸 수 없습니다: {e}") from e


def list_input_devices() -> list[dict]:
    """입력 가능한 오디오 장치 목록 [{"index", "name"}]. 실패하면 빈 목록."""
    try:
        sd = _sd()
        return [{"index": i, "name": d["name"]} for i, d in enumerate(sd.query_devices())
                if d.get("max_input_channels", 0) > 0]
    except Exception as e:
        log.warning("오디오 장치 조회 실패: %s", e)
        return []


def record(seconds: float = 2.0, rate: int = DEFAULT_RATE, device: int | None = None) -> bytes:
    """seconds 초 동안 모노로 녹음해 WAV 바이트를 돌려준다. 실패하면 MicError."""
    if seconds <= 0:
        raise ValueError("seconds 는 0보다 커야 합니다")
    sd = _sd()
    try:
        audio = sd.rec(int(seconds * rate), samplerate=rate, channels=1, dtype="int16", device=device)
        sd.wait()
    except Exception as e:
        raise MicError(f"녹음 실패: {e}") from e
    return to_wav_bytes(audio, rate)


def try_record(seconds: float = 2.0, rate: int = DEFAULT_RATE, device: int | None = None) -> bytes | None:
    """record 와 같지만 실패하면 None (음성 없이 진행할 때 사용)."""
    try:
        return record(seconds, rate, device)
    except (MicError, ValueError) as e:
        log.warning("%s", e)
        return None


def rms_level(wav_bytes: bytes) -> float:
    """WAV 의 RMS 음량(0~1). 말을 안 했는지 확인할 때 쓴다."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return float(np.sqrt(np.mean((a / 32768.0) ** 2))) if a.size else 0.0
