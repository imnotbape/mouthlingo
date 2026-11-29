"""Gemini API 도우미: 피드백 문장·레슨 생성. 키는 .env의 GEMINI_API_KEY."""
import os

from dotenv import load_dotenv

load_dotenv()


def get_client():
    """google-genai 클라이언트 반환 (키가 없으면 None)."""
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return None
    from google import genai
    return genai.Client(api_key=key)
