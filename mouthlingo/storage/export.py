"""리포트용 내보내기: pandas DataFrame, CSV, 문항별 요약(히트맵 리포트용)."""
import sqlite3
from pathlib import Path

ATTEMPT_COLUMNS = ["attempt_id", "user", "session_id", "language", "level", "item_id",
                   "score", "grade", "wrong_segment", "xp", "created_at"]


def attempts_dataframe(conn: sqlite3.Connection, user_id: int | None = None,
                       language: str | None = None):
    """시도 기록을 pandas DataFrame으로 돌려준다 (좌표 JSON은 빼고 점수 위주)."""
    import pandas as pd  # 저장소만 쓸 때는 pandas가 없어도 되도록 지연 import

    where, params = [], []
    if user_id is not None:
        where.append("a.user_id = ?")
        params.append(user_id)
    if language is not None:
        where.append("a.language = ?")
        params.append(language)
    sql = """SELECT a.id AS attempt_id, u.name AS user, a.session_id, a.language, a.level,
                    a.item_id, a.score, a.grade, a.wrong_segment, a.xp, a.created_at
             FROM attempts a JOIN users u ON u.id = a.user_id"""
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY a.created_at, a.id"
    rows = [tuple(r) for r in conn.execute(sql, params).fetchall()]
    return pd.DataFrame(rows, columns=ATTEMPT_COLUMNS)


def item_summary(conn: sqlite3.Connection, user_id: int | None = None,
                 language: str | None = None):
    """문항별 시도 수, 평균·최고·최근 점수, 통과율, 자주 틀린 구간."""
    import pandas as pd

    df = attempts_dataframe(conn, user_id, language)
    cols = ["language", "level", "item_id", "attempts", "mean_score", "best_score",
            "last_score", "pass_rate", "top_wrong_segment"]
    if df.empty:
        return pd.DataFrame(columns=cols)

    def top_segment(s):
        s = s.dropna()
        return s.value_counts().index[0] if not s.empty else None

    g = df.groupby(["language", "level", "item_id"], sort=True)
    out = g.agg(attempts=("score", "size"), mean_score=("score", "mean"),
                best_score=("score", "max"), last_score=("score", "last"),
                pass_rate=("grade", lambda s: float((s == "pass").mean())),
                top_wrong_segment=("wrong_segment", top_segment)).reset_index()
    out["mean_score"] = out["mean_score"].round(1)
    return out[cols]


def export_csv(conn: sqlite3.Connection, path: str | Path, user_id: int | None = None,
               language: str | None = None, summary: bool = False) -> Path:
    """시도 기록(summary=True면 문항별 요약)을 CSV로 저장한다. 엑셀용 UTF-8 BOM."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = item_summary(conn, user_id, language) if summary else \
        attempts_dataframe(conn, user_id, language)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path
