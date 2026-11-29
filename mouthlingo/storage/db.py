"""SQLite 연결과 스키마.

표준 라이브러리 sqlite3만 쓴다. 테스트에서는 path=":memory:"로 메모리 DB를 쓴다.
"""
import sqlite3
from pathlib import Path

DEFAULT_DB_PATH = Path("data") / "mouthlingo.db"
SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL UNIQUE,
    profile     TEXT NOT NULL DEFAULT '',      -- 간단한 프로필 메모(아바타 이름 등)
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    language    TEXT NOT NULL CHECK (language IN ('ko', 'ja', 'en')),
    level       INTEGER NOT NULL CHECK (level BETWEEN 1 AND 3),
    started_at  TEXT NOT NULL,
    ended_at    TEXT
);

CREATE TABLE IF NOT EXISTS attempts (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id     INTEGER REFERENCES sessions(id) ON DELETE SET NULL,
    user_id        INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    language       TEXT NOT NULL CHECK (language IN ('ko', 'ja', 'en')),
    level          INTEGER NOT NULL CHECK (level BETWEEN 1 AND 3),
    item_id        TEXT NOT NULL,
    score          REAL NOT NULL CHECK (score BETWEEN 0 AND 100),
    grade          TEXT NOT NULL CHECK (grade IN ('pass', 'almost', 'retry')),
    wrong_segment  TEXT,          -- 틀린 구간 설명(예: 'th', '2-3') 또는 NULL
    features_json  TEXT,          -- 숫자/좌표만 담은 JSON. 이미지는 금지
    xp             INTEGER NOT NULL DEFAULT 0,
    created_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_attempts_user ON attempts(user_id, language, item_id);

CREATE TABLE IF NOT EXISTS progress (
    user_id          INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    xp               INTEGER NOT NULL DEFAULT 0,
    streak           INTEGER NOT NULL DEFAULT 0,
    best_streak      INTEGER NOT NULL DEFAULT 0,
    last_active_day  TEXT                         -- YYYY-MM-DD
);

CREATE TABLE IF NOT EXISTS review_queue (
    user_id      INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    language     TEXT NOT NULL,
    item_id      TEXT NOT NULL,
    due_turn     INTEGER NOT NULL,
    wrong_count  INTEGER NOT NULL,
    pass_streak  INTEGER NOT NULL,
    PRIMARY KEY (user_id, language, item_id)
);

CREATE TABLE IF NOT EXISTS review_state (
    user_id   INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    language  TEXT NOT NULL,
    turn      INTEGER NOT NULL,
    PRIMARY KEY (user_id, language)
);
"""


def init_schema(conn: sqlite3.Connection) -> None:
    """테이블이 없으면 만든다. 여러 번 불러도 안전하다."""
    conn.executescript(SCHEMA)
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    conn.commit()


def connect(path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """DB에 연결하고 스키마를 준비한다. ':memory:'면 메모리 DB."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    init_schema(conn)
    return conn
