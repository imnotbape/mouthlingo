"""오답 반복 큐.

통과하지 못한 문항(70점 미만)을 큐에 넣고, 다른 문항을 gap개 푼 뒤 다시 낸다.
다시 낸 문항을 연속 clear_after번 통과하면 큐에서 뺀다.
상태는 순수 파이썬 객체라 테스트가 쉽고, storage가 행 목록으로 저장·복원한다.
"""
from dataclasses import dataclass

from mouthlingo.learning.levels import PASS_SCORE, check_score


@dataclass
class ReviewEntry:
    """큐에 든 오답 문항 하나."""

    item_id: str
    due_turn: int        # 이 차례(turn) 이후에 다시 낼 수 있음
    wrong_count: int = 1
    pass_streak: int = 0


class ReviewQueue:
    """오답 문항을 간격을 두고 다시 내는 큐."""

    def __init__(self, gap: int = 2, clear_after: int = 1, pass_score: float = PASS_SCORE):
        if gap < 0 or clear_after < 1:
            raise ValueError("gap은 0 이상, clear_after는 1 이상이어야 합니다")
        self.gap = gap
        self.clear_after = clear_after
        self.pass_score = pass_score
        self.turn = 0
        self._entries: dict[str, ReviewEntry] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, item_id: str) -> bool:
        return item_id in self._entries

    def record(self, item_id: str, score: float) -> bool:
        """채점 결과를 반영한다. 이번 결과로 큐에서 빠졌으면 True."""
        value = check_score(score)
        self.turn += 1
        entry = self._entries.get(item_id)
        if value < self.pass_score:
            if entry is None:
                self._entries[item_id] = ReviewEntry(item_id, self.turn + self.gap)
            else:
                entry.wrong_count += 1
                entry.pass_streak = 0
                entry.due_turn = self.turn + self.gap
            return False
        if entry is None:
            return False
        entry.pass_streak += 1
        if entry.pass_streak >= self.clear_after:
            del self._entries[item_id]
            return True
        entry.due_turn = self.turn + self.gap
        return False

    def due(self) -> list[str]:
        """지금 다시 낼 차례가 된 문항 id. 오래 기다린 것, 많이 틀린 것 먼저."""
        ready = [e for e in self._entries.values() if e.due_turn <= self.turn]
        ready.sort(key=lambda e: (e.due_turn, -e.wrong_count, e.item_id))
        return [e.item_id for e in ready]

    def next_item(self, candidates: list[str], allowed=None) -> str | None:
        """다음 문항 id를 고른다. 복습할 차례인 오답이 있으면 먼저, 없으면 새 문항 순서대로.

        candidates: 이번 레슨에서 아직 풀지 않은 문항 id 순서 목록.
        allowed: 복습으로 낼 수 있는 문항 id (보통 이번 레슨의 문항 전체).
                 큐는 언어별로 저장되므로, 다른 레벨의 오답이 이번 레슨에 끼어들지 않게 거른다.
                 None 이면 거르지 않는다.
        """
        ok = (lambda i: True) if allowed is None else (lambda i: i in allowed)
        due = [i for i in self.due() if ok(i)]
        if due:
            return due[0]
        for item_id in candidates:
            if item_id not in self._entries:
                return item_id
        pending = sorted((e for e in self._entries.values() if ok(e.item_id)),
                         key=lambda e: (e.due_turn, e.item_id))
        return pending[0].item_id if pending else None

    def count_in(self, allowed) -> int:
        """allowed 안에 있는 오답 수."""
        return sum(1 for i in self._entries if i in allowed)

    def entries(self) -> list[ReviewEntry]:
        """저장용 항목 목록 (복사본)."""
        return [ReviewEntry(**vars(e)) for e in self._entries.values()]

    def load(self, entries, turn: int = 0) -> None:
        """저장해 둔 항목으로 상태를 복원한다."""
        self.turn = turn
        self._entries = {}
        for e in entries:
            entry = e if isinstance(e, ReviewEntry) else ReviewEntry(**dict(e))
            self._entries[entry.item_id] = ReviewEntry(**vars(entry))
