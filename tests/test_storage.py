"""storage 패키지 테스트 (메모리 DB 사용)."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from mouthlingo.learning import ReviewQueue
from mouthlingo.storage import (
    attempts_dataframe, connect, create_user, end_session, export_csv, get_attempts,
    get_or_create_user, get_progress, item_summary, list_users, load_review_queue,
    record_attempt, save_review_queue, start_session,
)
from mouthlingo.storage.db import init_schema


@pytest.fixture
def conn():
    c = connect(":memory:")
    yield c
    c.close()


@pytest.fixture
def user(conn):
    return create_user(conn, "정희", profile="토끼")


def test_schema_is_idempotent(conn):
    init_schema(conn)
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"users", "sessions", "attempts", "progress", "review_queue"} <= names


def test_user_create_and_select(conn, user):
    assert user.name == "정희" and user.profile == "토끼"
    assert get_or_create_user(conn, " 정희 ").id == user.id
    other = get_or_create_user(conn, "민수")
    assert [u.name for u in list_users(conn)] == sorted(["정희", "민수"])
    assert other.id != user.id


def test_user_name_rules(conn, user):
    with pytest.raises(ValueError):
        create_user(conn, "정희")
    with pytest.raises(ValueError):
        create_user(conn, "   ")


def test_session_and_attempt(conn, user):
    sid = start_session(conn, user.id, "en", 2)
    a = record_attempt(conn, user.id, "en", 2, "en-w-think", 62.5,
                       wrong_segment="th", session_id=sid, today=date(2026, 11, 29))
    end_session(conn, sid)
    assert a.grade == "almost" and a.xp == 4 and a.wrong_segment == "th"
    assert conn.execute("SELECT ended_at FROM sessions WHERE id=?", (sid,)).fetchone()[0]
    assert [x.id for x in get_attempts(conn, user_id=user.id, item_id="en-w-think")] == [a.id]


def test_attempt_validation(conn, user):
    with pytest.raises(ValueError):
        record_attempt(conn, user.id, "en", 2, "en-w-fan", 120)
    with pytest.raises(ValueError):
        record_attempt(conn, user.id, "fr", 2, "x", 50)
    with pytest.raises(ValueError):
        record_attempt(conn, user.id, "en", 4, "x", 50)
    with pytest.raises(ValueError):
        start_session(conn, user.id, "de", 1)


def test_features_numbers_only(conn, user):
    coords = np.array([[0.1, 0.2], [0.3, 0.4]])
    a = record_attempt(conn, user.id, "ko", 1, "ko-s-o", 80,
                       features={"lip": coords, "open_ratio": np.float32(0.25)})
    assert a.features["lip"] == [[0.1, 0.2], [0.3, 0.4]]
    assert a.features["open_ratio"] == pytest.approx(0.25)


@pytest.mark.parametrize("bad", [
    np.zeros((48, 64, 3), dtype=np.uint8),   # 컬러 이미지
    b"\x89PNG....",                          # 인코딩된 이미지
    np.zeros((100, 100)),                    # 큰 흑백 이미지
    {"frame": "base64..."},                  # 문자열 데이터
])
def test_images_are_rejected(conn, user, bad):
    with pytest.raises(ValueError):
        record_attempt(conn, user.id, "ko", 1, "ko-s-o", 80, features=bad)
    assert get_attempts(conn) == []


def test_xp_and_streak_accumulate(conn, user):
    record_attempt(conn, user.id, "en", 1, "en-s-f", 95, today=date(2026, 11, 27))
    record_attempt(conn, user.id, "en", 1, "en-s-p", 75, today=date(2026, 11, 27))
    record_attempt(conn, user.id, "en", 1, "en-s-f", 40, today=date(2026, 11, 28))
    p = get_progress(conn, user.id)
    assert (p.xp, p.streak, p.best_streak) == (15 + 10 + 1, 2, 2)
    record_attempt(conn, user.id, "en", 1, "en-s-f", 75, today=date(2026, 12, 1))
    p = get_progress(conn, user.id)
    assert (p.streak, p.best_streak, p.last_active_day) == (1, 2, date(2026, 12, 1))


def test_review_queue_persists(conn, user):
    q = ReviewQueue(gap=2)
    q.record("ko-w-oi", 30)
    q.record("ko-w-eoi", 55)
    save_review_queue(conn, user.id, "ko", q)
    loaded = load_review_queue(conn, user.id, "ko", gap=2)
    assert sorted(e.item_id for e in loaded.entries()) == ["ko-w-eoi", "ko-w-oi"]
    assert loaded.turn == 2
    loaded.record("ko-w-oi", 90)
    save_review_queue(conn, user.id, "ko", loaded)
    assert [e.item_id for e in load_review_queue(conn, user.id, "ko").entries()] == ["ko-w-eoi"]
    assert len(load_review_queue(conn, user.id, "en")) == 0


def _seed(conn, user):
    other = create_user(conn, "민수")
    for item, score, seg in [("en-w-think", 40, "th"), ("en-w-think", 65, "th"),
                             ("en-w-think", 85, None), ("en-w-fan", 72, None)]:
        record_attempt(conn, user.id, "en", 2, item, score, wrong_segment=seg)
    record_attempt(conn, other.id, "ja", 1, "ja-s-u", 50)
    return other


def test_dataframe_export(conn, user):
    _seed(conn, user)
    df = attempts_dataframe(conn, user_id=user.id)
    assert isinstance(df, pd.DataFrame) and len(df) == 4
    assert set(df["user"]) == {"정희"}
    assert "features_json" not in df.columns
    assert len(attempts_dataframe(conn, language="ja")) == 1


def test_item_summary(conn, user):
    _seed(conn, user)
    s = item_summary(conn, user_id=user.id).set_index("item_id")
    think = s.loc["en-w-think"]
    assert think["attempts"] == 3 and think["best_score"] == 85
    assert think["last_score"] == 85 and think["mean_score"] == pytest.approx(63.3)
    assert think["pass_rate"] == pytest.approx(1 / 3)
    assert think["top_wrong_segment"] == "th"
    assert item_summary(conn, user_id=9999).empty


def test_export_csv(conn, user, tmp_path):
    _seed(conn, user)
    path = export_csv(conn, tmp_path / "out" / "attempts.csv", user_id=user.id)
    back = pd.read_csv(path, encoding="utf-8-sig")
    assert len(back) == 4 and back["user"].iloc[0] == "정희"
    spath = export_csv(conn, tmp_path / "summary.csv", summary=True)
    assert len(pd.read_csv(spath, encoding="utf-8-sig")) == 3


def test_file_db_persists(tmp_path):
    path = tmp_path / "sub" / "m.db"
    c = connect(path)
    u = create_user(c, "정희")
    record_attempt(c, u.id, "ko", 1, "ko-s-a", 88)
    c.close()
    c2 = connect(path)
    assert len(get_attempts(c2)) == 1
    c2.close()
