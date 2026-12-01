"""화면들이 함께 쓰는 상태: 설정, DB 연결, 현재 사용자, 앱 설정 파일."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import yaml

from mouthlingo import storage
from mouthlingo.vision import tuning
from mouthlingo.learning.personal import personal_targets
from mouthlingo.vision.decision import load_targets

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "default.yaml"
DB_PATH = ROOT / "data" / "mouthlingo.db"
SETTINGS_PATH = ROOT / "cache" / "app_settings.json"

DEFAULT_SETTINGS = {
    "user": None,
    "language": "ko",
    "level": 1,
    "use_tts": True,
    "use_gemini": True,
    "show_landmarks": True,
    "neutral_width": {},   # 사용자 이름 → 무표정 입 폭 (숫자만)
    "mouth_shapes": {},    # 사용자 이름 → 내 입모양 등록값 {"a": {"mean": [...], "std": [...]}, ...}
}


class LessonParams:
    """레슨 판정 값 (LessonRunner 인자). 설정 파일 lesson 항목 → 개발 모드 슬라이더로 조정."""

    def __init__(self, overrides: dict | None = None):
        for t in tuning.TUNABLES:
            if t.owner == "lesson":
                setattr(self, t.key, t.default)
        for k, v in (overrides or {}).items():
            if k in tuning.BY_KEY and tuning.BY_KEY[k].owner == "lesson":
                tuning.write_value(self, tuning.BY_KEY[k], v)

    def kwargs(self) -> dict:
        out = {}
        for t in tuning.TUNABLES:
            if t.owner == "lesson":
                v = getattr(self, t.key)
                out[t.key] = int(v) if t.integer else float(v)
        return out


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


class AppContext:
    def __init__(self, config: dict | None = None, db_path=DB_PATH,
                 settings_path: Path | None = SETTINGS_PATH):
        self.config = config or load_config()
        self.conn = storage.connect(db_path)
        self.base_targets = load_targets()
        self.targets = self.base_targets
        self.settings_path = settings_path
        self.settings = dict(DEFAULT_SETTINGS)
        self.settings["neutral_width"] = {}
        self.settings["mouth_shapes"] = {}
        self._load_settings()
        self.user = self._initial_user()
        self.refresh_targets()
        self.pipeline = None  # MainWindow 가 만든다
        self.lesson_params = LessonParams(self.config.get("lesson"))

    # ---------------- 설정 파일
    def _load_settings(self) -> None:
        if self.settings_path and self.settings_path.exists():
            try:
                self.settings.update(json.loads(self.settings_path.read_text(encoding="utf-8")))
            except (OSError, ValueError) as e:
                log.warning("앱 설정을 읽지 못함: %s", e)

    def save_settings(self) -> None:
        if not self.settings_path:
            return
        try:
            self.settings_path.parent.mkdir(parents=True, exist_ok=True)
            self.settings_path.write_text(json.dumps(self.settings, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
        except OSError as e:
            log.warning("앱 설정 저장 실패: %s", e)

    # ---------------- 사용자
    def _initial_user(self):
        name = self.settings.get("user")
        users = storage.list_users(self.conn)
        for u in users:
            if u.name == name:
                return u
        if users:
            return users[0]
        return storage.create_user(self.conn, "학습자")

    def set_user(self, user) -> None:
        self.user = user
        self.settings["user"] = user.name
        self.save_settings()
        self.refresh_targets()

    # ---------------- 내 입모양 등록 (프로필마다)
    def mouth_shapes(self) -> dict:
        return self.settings.setdefault("mouth_shapes", {}).get(self.user.name) or {}

    def has_mouth_shapes(self) -> bool:
        return bool(self.mouth_shapes())

    def set_mouth_shapes(self, shapes: dict | None) -> None:
        store = self.settings.setdefault("mouth_shapes", {})
        if shapes:
            store[self.user.name] = shapes
        else:
            store.pop(self.user.name, None)
        self.save_settings()
        self.refresh_targets()

    def refresh_targets(self) -> None:
        """현재 프로필의 등록 입모양을 기본 목표값에 덮어쓴다."""
        self.targets = personal_targets(self.base_targets, self.mouth_shapes())

    def neutral_width(self) -> float | None:
        return self.settings["neutral_width"].get(self.user.name)

    def set_neutral_width(self, value: float | None) -> None:
        if value is None:
            self.settings["neutral_width"].pop(self.user.name, None)
        else:
            self.settings["neutral_width"][self.user.name] = round(float(value), 5)
        self.save_settings()

    def levels(self) -> list[dict]:
        return self.config.get("levels", [])
