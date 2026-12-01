"""저장소 헬퍼: 사용자 선택, 세션, 시도 기록, XP·연속 학습, 오답 큐 저장."""
import json
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime
from numbers import Real

from mouthlingo.learning.levels import Level, check_language, check_score, grade_score
from mouthlingo.learning.review import ReviewEntry, ReviewQueue
from mouthlingo.learning.rewards import next_streak, xp_for_attempt

MAX_FEATURE_VALUES = 5000  # 랜드마크 좌표 몇 프레임 정도. 이보다 크면 이미지일 가능성


@dataclass(frozen=True)
class User:
    """사용자 (이름으로 고르거나, 얼굴을 등록했으면 얼굴 로그인으로 고름)."""

    id: int
    name: str
    profile: str
    created_at: str


@dataclass(frozen=True)
class Attempt:
    """저장된 시도 한 번."""

    id: int
    session_id: int | None
    user_id: int
    language: str
    level: int
    item_id: str
    score: float
    grade: str
    wrong_segment: str | None
    features: object | None
    xp: int
    created_at: str


@dataclass(frozen=True)
class Progress:
    """누적 XP와 연속 학습 일수."""

    user_id: int
    xp: int
    streak: int
    best_streak: int
    last_active_day: date | None


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ---------------- 사용자 ----------------

def _row_to_user(row: sqlite3.Row) -> User:
    return User(row["id"], row["name"], row["profile"], row["created_at"])


def create_user(conn: sqlite3.Connection, name: str, profile: str = "") -> User:
    """새 사용자를 만든다. 이름이 비었거나 이미 있으면 ValueError."""
    name = name.strip()
    if not name:
        raise ValueError("이름을 입력해 주세요")
    try:
        cur = conn.execute(
            "INSERT INTO users(name, profile, created_at) VALUES (?, ?, ?)",
            (name, profile, _now()),
        )
    except sqlite3.IntegrityError:
        raise ValueError(f"이미 있는 이름입니다: {name}") from None
    conn.execute("INSERT INTO progress(user_id) VALUES (?)", (cur.lastrowid,))
    conn.commit()
    return get_user(conn, cur.lastrowid)


def get_user(conn: sqlite3.Connection, user_id: int) -> User | None:
    """id로 사용자를 찾는다."""
    row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return _row_to_user(row) if row else None


def get_or_create_user(conn: sqlite3.Connection, name: str, profile: str = "") -> User:
    """이름으로 사용자를 고르고, 없으면 새로 만든다 (프로필 선택 화면용)."""
    row = conn.execute("SELECT * FROM users WHERE name = ?", (name.strip(),)).fetchone()
    return _row_to_user(row) if row else create_user(conn, name, profile)


def list_users(conn: sqlite3.Connection) -> list[User]:
    """프로필 선택 화면에 보여 줄 사용자 목록 (이름순)."""
    rows = conn.execute("SELECT * FROM users ORDER BY name").fetchall()
    return [_row_to_user(r) for r in rows]


# ---------------- 세션 ----------------

def start_session(conn: sqlite3.Connection, user_id: int, language: str, level: int) -> int:
    """연습 세션을 시작하고 세션 id를 돌려준다."""
    check_language(language)
    cur = conn.execute(
        "INSERT INTO sessions(user_id, language, level, started_at) VALUES (?, ?, ?, ?)",
        (user_id, language, int(Level(level)), _now()),
    )
    conn.commit()
    return cur.lastrowid


def end_session(conn: sqlite3.Connection, session_id: int) -> None:
    """세션 종료 시각을 기록한다."""
    conn.execute("UPDATE sessions SET ended_at = ? WHERE id = ?", (_now(), session_id))
    conn.commit()


# ---------------- 숫자만 저장하는지 검사 ----------------

def _to_plain_numbers(value, counter: list[int]):
    """특징 값을 JSON용 숫자 구조로 바꾼다. 이미지처럼 보이면 ValueError."""
    if hasattr(value, "ndim") and hasattr(value, "tolist"):  # numpy 배열
        if value.ndim > 2:
            raise ValueError("3차원 이상 배열(이미지로 보임)은 저장할 수 없습니다")
        value = value.tolist()
    if isinstance(value, (bytes, bytearray, memoryview)):
        raise ValueError("바이트(이미지) 데이터는 저장할 수 없습니다")
    if isinstance(value, bool):
        return value
    if isinstance(value, Real):
        counter[0] += 1
        if counter[0] > MAX_FEATURE_VALUES:
            raise ValueError("특징 값이 너무 많습니다 (이미지 저장 금지)")
        return float(value)
    if isinstance(value, dict):
        return {str(k): _to_plain_numbers(v, counter) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain_numbers(v, counter) for v in value]
    if value is None:
        return None
    raise ValueError(f"숫자·좌표만 저장할 수 있습니다: {type(value).__name__}")


def _features_to_json(features) -> str | None:
    if features is None:
        return None
    return json.dumps(_to_plain_numbers(features, [0]), ensure_ascii=False)


# ---------------- 시도 기록과 진행도 ----------------

def record_attempt(conn: sqlite3.Connection, user_id: int, language: str, level: int,
                   item_id: str, score: float, wrong_segment: str | None = None,
                   features=None, session_id: int | None = None,
                   review_cleared: bool = False, today: date | None = None,
                   created_at: str | None = None) -> Attempt:
    """시도 한 번을 저장하고 XP·연속 학습을 갱신한다.

    features: 입술 좌표, 개구도 같은 숫자 특징만 허용 (이미지 금지).
    review_cleared: 이번 통과로 오답 큐에서 빠졌으면 True (보너스 XP).
    """
    check_language(language)
    lv = Level(level)
    value = check_score(score)
    grade = grade_score(value).value
    xp = xp_for_attempt(value, lv, review_cleared)
    features_json = _features_to_json(features)
    created = created_at or _now()

    cur = conn.execute(
        """INSERT INTO attempts(session_id, user_id, language, level, item_id, score,
                                grade, wrong_segment, features_json, xp, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (session_id, user_id, language, int(lv), item_id, value, grade,
         wrong_segment, features_json, xp, created),
    )
    _add_progress(conn, user_id, xp, today or date.today())
    conn.commit()
    return _get_attempt(conn, cur.lastrowid)


def _add_progress(conn: sqlite3.Connection, user_id: int, xp: int, today: date) -> None:
    conn.execute("INSERT OR IGNORE INTO progress(user_id) VALUES (?)", (user_id,))
    p = get_progress(conn, user_id)
    streak = next_streak(p.streak, p.last_active_day, today)
    conn.execute(
        """UPDATE progress SET xp = xp + ?, streak = ?, best_streak = MAX(best_streak, ?),
                               last_active_day = ? WHERE user_id = ?""",
        (xp, streak, streak, today.isoformat(), user_id),
    )


def get_progress(conn: sqlite3.Connection, user_id: int) -> Progress:
    """사용자의 누적 XP와 연속 학습 일수."""
    row = conn.execute("SELECT * FROM progress WHERE user_id = ?", (user_id,)).fetchone()
    if row is None:
        return Progress(user_id, 0, 0, 0, None)
    last = date.fromisoformat(row["last_active_day"]) if row["last_active_day"] else None
    return Progress(user_id, row["xp"], row["streak"], row["best_streak"], last)


def _row_to_attempt(row: sqlite3.Row) -> Attempt:
    features = json.loads(row["features_json"]) if row["features_json"] else None
    return Attempt(row["id"], row["session_id"], row["user_id"], row["language"],
                   row["level"], row["item_id"], row["score"], row["grade"],
                   row["wrong_segment"], features, row["xp"], row["created_at"])


def _get_attempt(conn: sqlite3.Connection, attempt_id: int) -> Attempt:
    row = conn.execute("SELECT * FROM attempts WHERE id = ?", (attempt_id,)).fetchone()
    return _row_to_attempt(row)


def get_attempts(conn: sqlite3.Connection, user_id: int | None = None,
                 language: str | None = None, level: int | None = None,
                 item_id: str | None = None) -> list[Attempt]:
    """조건에 맞는 시도를 오래된 순으로 돌려준다."""
    where, params = [], []
    for col, val in (("user_id", user_id), ("language", language),
                     ("level", level), ("item_id", item_id)):
        if val is not None:
            where.append(f"{col} = ?")
            params.append(val)
    sql = "SELECT * FROM attempts"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY created_at, id"
    return [_row_to_attempt(r) for r in conn.execute(sql, params).fetchall()]


# ---------------- 오답 큐 저장 ----------------

def save_review_queue(conn: sqlite3.Connection, user_id: int, language: str,
                      queue: ReviewQueue) -> None:
    """오답 큐 상태를 통째로 저장한다 (이전 상태는 덮어씀)."""
    check_language(language)
    with conn:
        conn.execute("DELETE FROM review_queue WHERE user_id = ? AND language = ?",
                     (user_id, language))
        conn.executemany(
            """INSERT INTO review_queue(user_id, language, item_id, due_turn,
                                        wrong_count, pass_streak) VALUES (?, ?, ?, ?, ?, ?)""",
            [(user_id, language, e.item_id, e.due_turn, e.wrong_count, e.pass_streak)
             for e in queue.entries()],
        )
        conn.execute(
            "INSERT OR REPLACE INTO review_state(user_id, language, turn) VALUES (?, ?, ?)",
            (user_id, language, queue.turn),
        )


def load_review_queue(conn: sqlite3.Connection, user_id: int, language: str,
                      **queue_options) -> ReviewQueue:
    """저장된 오답 큐를 불러온다. 없으면 빈 큐."""
    check_language(language)
    queue = ReviewQueue(**queue_options)
    rows = conn.execute(
        """SELECT item_id, due_turn, wrong_count, pass_streak FROM review_queue
           WHERE user_id = ? AND language = ?""", (user_id, language)).fetchall()
    state = conn.execute("SELECT turn FROM review_state WHERE user_id = ? AND language = ?",
                         (user_id, language)).fetchone()
    queue.load([ReviewEntry(**dict(r)) for r in rows], turn=state["turn"] if state else 0)
    return queue
