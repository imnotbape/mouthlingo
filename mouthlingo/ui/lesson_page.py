"""레슨 화면: 가운데 웹캠(목표 입모양 오버레이), 오른쪽 문항·점수·피드백, 아래 진행도/XP."""
from __future__ import annotations

import html
import re
import time
from datetime import date

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QPixmap
from PySide6.QtWidgets import (
    QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QProgressBar, QPushButton,
    QSizePolicy, QVBoxLayout, QWidget,
)

from mouthlingo import storage
from mouthlingo.learning import get_items
from mouthlingo.learning.personal import SHAPES, RegPhase, ShapeRegistration
from mouthlingo.learning.lesson import LessonRunner, Phase, summarize_live
from mouthlingo.learning.levels import LANGUAGES, Grade
from mouthlingo.learning.rewards import current_streak
from mouthlingo.services import gemini
from mouthlingo.ui.tasks import run_async, speak_async
from mouthlingo.vision.features import DEFAULT_NEUTRAL_WIDTH

LANG_LABELS = {"ko": "한국어", "ja": "일본어", "en": "영어"}
GRADE_TEXT = {Grade.PASS: ("통과!", "#1b9e48"), Grade.ALMOST: ("아쉬워요", "#d08a00"),
              Grade.RETRY: ("다시 해 봐요", "#d0342c")}
XP_PER_LEVEL = 100
DARK_MSG = "화면이 너무 어두워요. 조명을 켜거나 설정에서 조명 보정(CLAHE)을 켜 보세요."
BLUR_MSG = "화면이 흐려서 잠깐 채점하지 않아요. 움직임을 줄이거나 카메라 렌즈를 닦아 주세요."


def big_font(size: int, bold: bool = True) -> QFont:
    f = QFont()
    f.setPointSize(size)
    f.setBold(bold)
    return f


_TATOEBA_ID = re.compile(r"Tatoeba #(\d+)")


def source_html(item) -> str:
    """문항 출처 한 줄 (Tatoeba 문장은 문장 페이지 링크와 라이선스 링크 포함). 출처 없으면 빈 문자열."""
    if not item.source:
        return ""
    text = html.escape(item.source)
    m = _TATOEBA_ID.search(item.source)
    if m:
        url = f"https://tatoeba.org/sentences/show/{m.group(1)}"
        text = text.replace(f"Tatoeba #{m.group(1)}", f'<a href="{url}">Tatoeba #{m.group(1)}</a>', 1)
        text = text.replace("CC BY 2.0 FR",
                            '<a href="https://creativecommons.org/licenses/by/2.0/fr/">CC BY 2.0 FR</a>', 1)
    return f"출처: {text}"


class VideoLabel(QLabel):
    """비율을 유지하며 크기에 맞춰 영상을 보여 준다."""

    def __init__(self):
        super().__init__("카메라 준비 중…")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(480, 270)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background:#111; color:#ccc; border-radius:8px;")

    def show_image(self, img) -> None:
        pix = QPixmap.fromImage(img).scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                            Qt.TransformationMode.SmoothTransformation)
        self.setPixmap(pix)


class LessonPage(QWidget):
    progress_changed = Signal()  # XP·연속 학습이 바뀜 (다른 화면 갱신용)

    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.runner: LessonRunner | None = None
        self.reg: ShapeRegistration | None = None   # 내 입모양 등록 중이면 있음
        self._reg_then_lesson = False
        self.session_id: int | None = None
        self._feedback_token = 0
        self._audio_token = 0  # 예전 문항의 재생 끝 알림은 무시
        self._build()
        self.refresh_progress()

    # ------------------------------------------------------------ 화면 구성
    def _build(self):
        top = QHBoxLayout()
        self.lang_box = QComboBox()
        for code in LANGUAGES:
            self.lang_box.addItem(LANG_LABELS[code], code)
        self.lang_box.setCurrentIndex(LANGUAGES.index(self.ctx.settings.get("language", "ko")))
        self.level_box = QComboBox()
        for lv in self.ctx.levels():
            self.level_box.addItem(f"Lv{lv['id']} {lv['name']}", lv["id"])
        self.level_box.setCurrentIndex(max(0, int(self.ctx.settings.get("level", 1)) - 1))
        self.start_btn = QPushButton("레슨 시작")
        self.start_btn.clicked.connect(self.start_lesson)
        self.stop_btn = QPushButton("그만하기")
        self.stop_btn.clicked.connect(self.stop_lesson)
        self.calib_btn = QPushButton("무표정 다시 보정")
        self.calib_btn.clicked.connect(self.recalibrate)
        self.shapes_btn = QPushButton("내 입모양 등록")
        self.shapes_btn.setToolTip("아·이·우·오 등 기본 입모양을 2초씩 재서 내 얼굴 기준으로 채점해요")
        self.shapes_btn.clicked.connect(lambda: self.start_registration(then_lesson=False))
        for w in (QLabel("언어"), self.lang_box, QLabel("레벨"), self.level_box,
                  self.start_btn, self.stop_btn, self.calib_btn, self.shapes_btn):
            top.addWidget(w)
        top.addStretch(1)
        self.fps_label = QLabel("FPS -")
        top.addWidget(self.fps_label)

        self.video = VideoLabel()

        side = QVBoxLayout()
        self.phase_label = QLabel("‘레슨 시작’을 누르세요")
        self.phase_label.setWordWrap(True)
        self.item_label = QLabel("")
        self.item_label.setFont(big_font(30))
        self.item_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.item_label.setWordWrap(True)
        self.reading_label = QLabel("")
        self.reading_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hint_label = QLabel("")
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet("color:#555;")
        self.meaning_label = QLabel("")
        self.meaning_label.setWordWrap(True)
        self.meaning_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.meaning_label.setStyleSheet("color:#444;")
        # Tatoeba 문장(CC BY 2.0 FR)은 출처를 반드시 보여 준다
        self.source_label = QLabel("")
        self.source_label.setWordWrap(True)
        self.source_label.setStyleSheet("color:#888; font-size:11px;")
        self.source_label.setTextFormat(Qt.TextFormat.RichText)
        self.source_label.setOpenExternalLinks(True)
        self.timer_bar = QProgressBar()
        self.timer_bar.setTextVisible(False)
        self.timer_bar.setMaximumHeight(10)
        self.score_label = QLabel("--")
        self.score_label.setFont(big_font(40))
        self.score_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.grade_label = QLabel("")
        self.grade_label.setFont(big_font(16))
        self.grade_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # 연습 중 실시간 코칭 한 줄 ("입을 더 크게 벌려요" 등)
        self.coach_label = QLabel("")
        self.coach_label.setWordWrap(True)
        self.coach_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.coach_label.setFont(big_font(13))
        self.coach_label.setStyleSheet("color:#1565c0;")
        self.detail_label = QLabel("")
        self.detail_label.setWordWrap(True)
        self.detail_label.setStyleSheet("color:#666;")
        self.feedback_label = QLabel("")
        self.feedback_label.setWordWrap(True)
        self.feedback_label.setFrameShape(QFrame.Shape.StyledPanel)
        self.feedback_label.setMinimumHeight(70)
        self.feedback_label.setAlignment(Qt.AlignmentFlag.AlignTop)

        btns = QGridLayout()
        self.listen_btn = QPushButton("🔊 다시 듣기")
        self.listen_btn.clicked.connect(self.speak_item)
        self.go_btn = QPushButton("바로 시작")
        self.go_btn.clicked.connect(self.skip_prompt)
        self.retry_btn = QPushButton("다시 하기")
        self.retry_btn.clicked.connect(self.retry_item)
        self.next_btn = QPushButton("다음 ▶")
        self.next_btn.clicked.connect(self.next_item)
        # 듣기·시도 중에는 점수 없이 건너뛰기 (복습 대기열로)
        self.skip_btn = QPushButton("건너뛰기 ⏭")
        self.skip_btn.setToolTip("점수를 남기지 않고 다음 문제로 넘어가요. 이 문제는 복습으로 다시 나와요")
        self.skip_btn.clicked.connect(self.skip_item)
        # 레벨 통과 (pass_to_clear 문항 통과) 뒤에 보이는 버튼
        self.next_level_btn = QPushButton("다음 레벨로 ▶")
        self.next_level_btn.clicked.connect(self.go_next_level)
        self.more_btn = QPushButton("이 레벨 더 풀기")
        self.more_btn.clicked.connect(self.continue_level)
        btns.addWidget(self.listen_btn, 0, 0)
        btns.addWidget(self.go_btn, 0, 1)
        btns.addWidget(self.retry_btn, 1, 0)
        btns.addWidget(self.next_btn, 1, 1)
        btns.addWidget(self.skip_btn, 2, 0, 1, 2)
        btns.addWidget(self.next_level_btn, 3, 0)
        btns.addWidget(self.more_btn, 3, 1)

        for w in (self.phase_label, self.item_label, self.reading_label, self.meaning_label,
                  self.hint_label, self.source_label, self.timer_bar, self.score_label, self.grade_label, self.coach_label,
                  self.detail_label, self.feedback_label):
            side.addWidget(w)
        side.addLayout(btns)
        side.addStretch(1)
        side_w = QWidget()
        side_w.setLayout(side)
        side_w.setFixedWidth(340)

        self.legend_label = QLabel(
            '<span style="color:#e040e0; font-weight:bold">┅ 분홍 점선</span> 목표 입모양(가이드) &nbsp;&nbsp; '
            '<span style="color:#00b000; font-weight:bold">━ 초록 실선</span> 지금 내 입모양')
        video_col = QVBoxLayout()
        video_col.addWidget(self.video, 1)
        video_col.addWidget(self.legend_label)
        middle = QHBoxLayout()
        middle.addLayout(video_col, 1)
        middle.addWidget(side_w)

        bottom = QHBoxLayout()
        self.lesson_bar = QProgressBar()
        self.lesson_bar.setFormat("레슨 %p%")
        self.xp_bar = QProgressBar()
        self.xp_bar.setMaximum(XP_PER_LEVEL)
        self.xp_label = QLabel("")
        self.xp_label.setFont(big_font(11))
        bottom.addWidget(QLabel("진행"))
        bottom.addWidget(self.lesson_bar, 2)
        bottom.addWidget(self.xp_label)
        bottom.addWidget(self.xp_bar, 1)

        root = QVBoxLayout(self)
        root.addLayout(top)
        root.addLayout(middle, 1)
        root.addLayout(bottom)
        self._update_buttons()

    # ------------------------------------------------------------ 진행도
    def refresh_progress(self):
        p = storage.get_progress(self.ctx.conn, self.ctx.user.id)
        streak = current_streak(p.streak, p.last_active_day, date.today())
        self.xp_label.setText(f"{self.ctx.user.name} · Lv.{p.xp // XP_PER_LEVEL + 1} · "
                              f"XP {p.xp} · 🔥 {streak}일 연속")
        self.xp_bar.setValue(p.xp % XP_PER_LEVEL)
        self.xp_bar.setFormat(f"다음 레벨까지 {XP_PER_LEVEL - p.xp % XP_PER_LEVEL} XP")

    def _update_buttons(self):
        phase = self.runner.phase if self.runner else Phase.IDLE
        active = phase not in (Phase.IDLE, Phase.DONE) or self.reg is not None
        self.stop_btn.setText("등록 취소" if self.reg is not None else "그만하기")
        self.start_btn.setText("레슨 시작" if self.ctx.registration_done() else "입모양 등록하고 시작")
        self.shapes_btn.setEnabled(not active)
        self.calib_btn.setEnabled(self.reg is None)
        self.start_btn.setEnabled(not active)
        self.stop_btn.setEnabled(active)
        self.lang_box.setEnabled(not active)
        self.level_box.setEnabled(not active)
        self.listen_btn.setEnabled(self.runner is not None and self.runner.current is not None)
        self.go_btn.setEnabled(phase == Phase.PROMPT)
        self.retry_btn.setEnabled(phase == Phase.RESULT)
        self.next_btn.setEnabled(phase == Phase.RESULT)
        self.skip_btn.setEnabled(phase in (Phase.PROMPT, Phase.ATTEMPT))
        clear = phase == Phase.LEVEL_CLEAR
        last_level = self.level_box.currentIndex() >= self.level_box.count() - 1
        self.next_level_btn.setVisible(clear and not last_level)
        self.more_btn.setVisible(clear)

    # ------------------------------------------------------------ 레슨 조작
    def start_lesson(self):
        if not self.ctx.registration_done():
            # 입모양 등록(무표정 입 폭 포함)은 필수: 끝나야 레슨이 시작된다
            self.start_registration(then_lesson=True)
            return
        self._start_lesson_now()

    def require_registration(self) -> bool:
        """등록 안 한 프로필이면 레슨 화면에 들어오자마자 등록을 시작한다. 시작했으면 True."""
        if self.ctx.registration_done() or self.reg is not None or self.runner is not None:
            return False
        self.start_registration(then_lesson=True)
        return True

    # ------------------------------------------------------------ 내 입모양 등록
    def start_registration(self, then_lesson: bool = False):
        if self.runner is not None:
            self.stop_lesson_quiet()
            self.runner = None
        self.reg = ShapeRegistration(neutral_width=self.ctx.neutral_width())
        self._reg_then_lesson = then_lesson
        if self.ctx.pipeline is not None:
            self.ctx.pipeline.target_mean = None
        self._clear_result()
        for w in (self.reading_label, self.meaning_label, self.source_label):
            w.setText("")
        self._show_shape()
        if not self.ctx.registration_done():
            self.feedback_label.setText("📝 레슨 전에 한 번만 하는 입모양 등록이에요. 다문 입(무표정 입 폭)부터 "
                                        "입모양 7개를 2초씩 재서 내 얼굴 기준으로 채점해요 (약 25초).")
        self._update_buttons()

    def _show_shape(self):
        shape = self.reg.shape
        if shape is None:
            return
        n = len(SHAPES)
        self.item_label.setText(shape.label)
        self.hint_label.setText(f"💡 {shape.hint}")
        self.lesson_bar.setValue(int(100 * self.reg.index / n))
        self.phase_label.setText(f"내 입모양 등록 {self.reg.index + 1}/{n}: ‘{shape.label}’ 입모양을 만들어 주세요")

    def cancel_registration(self):
        self.reg = None
        self._reg_then_lesson = False
        self.item_label.setText("")
        self.hint_label.setText("")
        self.feedback_label.setText("")
        if self.ctx.registration_done():  # 다시 등록하다 취소: 예전 등록값 그대로
            self.phase_label.setText("등록을 취소했어요. 예전에 등록한 입모양으로 채점해요.")
        else:  # 등록은 필수라 레슨을 시작하지 않는다
            self.phase_label.setText("입모양 등록을 마쳐야 레슨을 시작할 수 있어요. "
                                     "‘입모양 등록하고 시작’을 눌러 주세요 (약 25초).")
        self._update_buttons()

    def _on_registration_frame(self, res, now: float):
        reg = self.reg
        event = reg.feed(res.lip, now)
        if event == "done":
            self.ctx.set_mouth_shapes(reg.results)
            if reg.neutral_width:
                self.ctx.set_neutral_width(reg.neutral_width)
                if self.ctx.pipeline is not None:
                    self.ctx.pipeline.neutral_width = reg.neutral_width
            then = self._reg_then_lesson
            self.reg = None
            self._reg_then_lesson = False
            self.item_label.setText("✅")
            self.hint_label.setText("")
            self.feedback_label.setText("")
            self.lesson_bar.setValue(100)
            self.progress_changed.emit()
            if then:
                self._start_lesson_now()
            else:
                self.phase_label.setText("내 입모양을 등록했어요! 이제 내 얼굴 기준으로 채점해요.")
                self._update_buttons()
            return
        if event in ("saved", "retry"):
            self._show_shape()
        self.timer_bar.setValue(int(reg.progress(now) * 100))
        shape = reg.shape
        if res.face_turned:
            self.phase_label.setText("고개를 돌리지 말고 카메라를 정면으로 봐 주세요.")
        elif res.lip is None:
            self.phase_label.setText("얼굴이 보이지 않아요. 카메라 정면에 앉아 주세요.")
        elif reg.phase == RegPhase.RECORD:
            self.phase_label.setText(f"‘{shape.label}’ 그대로 유지하세요! 재는 중… ({reg.index + 1}/{len(SHAPES)})")
        elif event == "retry" or reg.retries:
            self.phase_label.setText(f"얼굴이 잘 안 보여서 ‘{shape.label}’를 다시 잴게요. 정면을 봐 주세요.")
        else:
            self._show_shape()

    def _start_lesson_now(self):
        lang = self.lang_box.currentData()
        level = int(self.level_box.currentData())
        self.ctx.settings.update(language=lang, level=level)
        self.ctx.save_settings()
        items = get_items(lang, level)
        review = storage.load_review_queue(self.ctx.conn, self.ctx.user.id, lang)
        pass_to_clear = int((self.ctx.config.get("lesson") or {}).get("pass_to_clear", 2))
        self.runner = LessonRunner(items, self.ctx.targets, review,
                                   neutral_width=self.ctx.neutral_width(), prompt_seconds=2.5,
                                   pass_to_clear=pass_to_clear,
                                   **self.ctx.lesson_params.kwargs())
        self.session_id = storage.start_session(self.ctx.conn, self.ctx.user.id, lang, level)
        now = time.perf_counter()
        phase = self.runner.start(now)
        self._clear_result()
        if phase == Phase.PROMPT:
            self._apply_neutral()
            self._on_prompt()
        elif phase == Phase.DONE:  # 낼 문항이 없음: 세션을 열어 둔 채 버튼만 남지 않게 끝낸다
            self._on_done()
        self._update_buttons()

    def stop_lesson(self):
        if self.reg is not None:
            self.cancel_registration()
            return
        self.stop_lesson_quiet()
        self.runner = None
        self.phase_label.setText("레슨을 멈췄어요. ‘레슨 시작’으로 다시 시작해요.")
        self.item_label.setText("")
        self.reading_label.setText("")
        self.hint_label.setText("")
        self.meaning_label.setText("")
        self.source_label.setText("")
        self._update_buttons()

    def recalibrate(self):
        self.ctx.set_neutral_width(None)
        if self.runner is not None:
            self.runner.recalibrate(time.perf_counter())
        else:
            self.phase_label.setText("다음 레슨을 시작할 때 무표정 입 폭을 다시 잽니다.")
        self._update_buttons()

    def skip_prompt(self):
        if self.runner:
            self.runner.skip_prompt(time.perf_counter())
            self._update_buttons()

    def retry_item(self):
        if self.runner:
            self.runner.retry(time.perf_counter())
            self._clear_result()
            self._on_prompt()

    def next_item(self):
        if not self.runner:
            return
        phase = self.runner.next(time.perf_counter())
        self._after_move(phase)

    def _after_move(self, phase):
        self._clear_result()
        if phase == Phase.PROMPT:
            self._on_prompt()
        elif phase == Phase.LEVEL_CLEAR:
            self._on_level_clear()
        elif phase == Phase.DONE:
            self._on_done()
        self._update_buttons()

    def skip_item(self):
        """듣기·시도 중 건너뛰기: 점수 없이 복습 대기열로 보내고 다음 문제로."""
        if not self.runner or self.runner.current is None:
            return
        label = self.runner.current.text
        self._audio_token += 1  # 재생 중이던 예시 음성 끝 알림은 무시
        phase = self.runner.skip(time.perf_counter())
        storage.save_review_queue(self.ctx.conn, self.ctx.user.id,
                                  self.ctx.settings["language"], self.runner.review)
        self._after_move(phase)
        if phase == Phase.PROMPT:
            self.detail_label.setText(f"‘{label}’은(는) 건너뛰었어요. 나중에 복습으로 다시 나와요.")

    def _on_level_clear(self):
        level = int(self.level_box.currentData())
        last = self.level_box.currentIndex() >= self.level_box.count() - 1
        self.item_label.setText("🎉")
        for w in (self.reading_label, self.hint_label, self.meaning_label, self.source_label):
            w.setText("")
        if last:
            self.phase_label.setText(f"Lv{level} 완료! 모든 레벨을 마쳤어요. "
                                     "‘이 레벨 더 풀기’로 계속 연습할 수 있어요.")
        else:
            self.phase_label.setText(f"Lv{level} 완료! {self.runner.passed_count}문제를 통과했어요. "
                                     "‘다음 레벨로’ 또는 ‘이 레벨 더 풀기’를 고르세요.")
        self.lesson_bar.setValue(100)
        if self.ctx.pipeline is not None:
            self.ctx.pipeline.target_mean = None

    def go_next_level(self):
        """레벨 완료 → 다음 레벨로 새 레슨."""
        i = self.level_box.currentIndex()
        if i >= self.level_box.count() - 1:
            return
        self.stop_lesson_quiet()
        self.runner = None
        self.level_box.setCurrentIndex(i + 1)
        self._start_lesson_now()

    def continue_level(self):
        """레벨 완료 → 같은 레벨에서 안 푼 문제·복습 문제를 더 푼다."""
        if not self.runner:
            return
        self._after_move(self.runner.continue_level(time.perf_counter()))

    def speak_item(self):
        """예시 음성을 들려준다. 듣기 단계라면 재생이 끝날 때까지 채점을 시작하지 않는다."""
        r = self.runner
        if not (r and r.current and self.ctx.settings.get("use_tts", True)):
            return
        listening = r.phase == Phase.PROMPT
        self._audio_token += 1
        token = self._audio_token
        if listening:  # 재생 끝 알림보다 먼저 걸어 둔다
            r.hold_prompt = True
        started = speak_async(r.current.text, r.current.language,
                              on_done=lambda _res, t=token: self._on_audio_done(t))
        if not started:  # 이미 다른 소리를 읽는 중 → 기다리지 않음
            r.hold_prompt = False
        elif listening and r.hold_prompt:
            self.phase_label.setText("🔊 잘 들어 보세요. 소리가 끝나면 바로 시작해요")

    def _on_audio_done(self, token: int):
        r = self.runner
        if r is None or token != self._audio_token or r.phase != Phase.PROMPT or not r.hold_prompt:
            return
        r.release_prompt(time.perf_counter())
        self.phase_label.setText("시작! 화면의 점선 입모양을 따라 하세요")

    # ------------------------------------------------------------ 상태 변화
    def _apply_neutral(self):
        if self.ctx.pipeline is not None and self.runner and self.runner.neutral_width:
            self.ctx.pipeline.neutral_width = self.runner.neutral_width

    def _on_prompt(self):
        it = self.runner.current
        self.item_label.setText(it.text)
        self.reading_label.setText(it.reading)
        self.hint_label.setText(f"💡 {it.hint}" if it.hint else "")
        self.meaning_label.setText(f"뜻: {it.meaning}" if it.meaning else "")
        self.source_label.setText(source_html(it))
        self.phase_label.setText("잘 듣고 화면의 점선 입모양을 따라 할 준비를 하세요")
        self.lesson_bar.setValue(int(self.runner.progress * 100))
        self.speak_item()  # 소리를 켜 두었으면 재생이 끝난 뒤에 채점이 시작됨
        self._update_buttons()

    def _on_done(self):
        rs = self.runner.results
        avg = sum(r.score for r in rs) / len(rs) if rs else 0
        passed = sum(r.grade == Grade.PASS for r in rs)
        msg = f"레슨 완료! {len(rs)}문항, 통과 {passed}개, 평균 {avg:.0f}점"
        if self.runner.skipped:
            msg += f", 건너뜀 {len(self.runner.skipped)}개"
        self.phase_label.setText(msg)
        self.item_label.setText("🎉")
        self.reading_label.setText("")
        self.hint_label.setText("")
        self.meaning_label.setText("")
        self.source_label.setText("")
        self.lesson_bar.setValue(100)
        self.stop_lesson_quiet()

    def stop_lesson_quiet(self):
        if self.session_id is not None:
            storage.end_session(self.ctx.conn, self.session_id)
            self.session_id = None
        if self.runner is not None:
            storage.save_review_queue(self.ctx.conn, self.ctx.user.id,
                                      self.ctx.settings["language"], self.runner.review)
        if self.ctx.pipeline is not None:
            self.ctx.pipeline.target_mean = None

    def _clear_result(self):
        self.score_label.setText("--")
        self.score_label.setStyleSheet("")
        self.grade_label.setText("")
        self.coach_label.setText("")
        self.detail_label.setText("")
        self.feedback_label.setText("")

    def _on_result(self):
        r = self.runner.last_result
        lang = r.item.language
        attempt = storage.record_attempt(
            self.ctx.conn, self.ctx.user.id, lang, int(r.item.level), r.item.id, r.score,
            wrong_segment=r.wrong_segment, features=r.features, session_id=self.session_id,
            review_cleared=r.review_cleared)
        storage.save_review_queue(self.ctx.conn, self.ctx.user.id, lang, self.runner.review)
        text, color = GRADE_TEXT[r.grade]
        self.score_label.setText(f"{r.score:.0f}")
        self.score_label.setStyleSheet(f"color:{color};")
        self.grade_label.setText(f"{text}  +{attempt.xp} XP")
        self.grade_label.setStyleSheet(f"color:{color};")
        detail = r.detail
        if r.wrong_segment:
            detail += f"\n다시 볼 부분: {r.wrong_segment}"
        self.detail_label.setText(detail)
        self.phase_label.setText("‘다음’ 또는 ‘다시 하기’를 누르세요")
        self.lesson_bar.setValue(int(self.runner.progress * 100))
        # 소리별 고칠 점 (규칙 기반). Gemini 가 되면 이 내용을 말투만 다듬어 바꿔 보여 준다
        tips = r.coaching.lines() if r.coaching is not None and r.coaching.tips else None
        self.coach_label.setText("")
        offline = gemini.offline_feedback(r.item.text, r.score, r.wrong_segment, tips)
        if r.coaching is not None and r.coaching.personal and tips:
            offline += "\n(등록한 내 입모양 기준)"
        elif r.coaching is not None and not tips and r.coaching.praise and r.score < 70:
            offline += "\n" + r.coaching.praise
        self.feedback_label.setText(offline)
        if self.ctx.settings.get("use_gemini", True) and gemini.is_available():
            self._feedback_token += 1
            token = self._feedback_token
            self.feedback_label.setText(self.feedback_label.text() + "\n(Gemini 코칭 받는 중…)")
            run_async(gemini.feedback_text, r.item.text, r.score, r.wrong_segment, lang,
                      tips=tips,
                      callback=lambda res, t=token, fb=self.feedback_label.text(): self._on_feedback(t, res, fb))
        self.refresh_progress()
        self.progress_changed.emit()

    def _on_feedback(self, token, result, fallback):
        if token != self._feedback_token:
            return  # 이미 다른 문항으로 넘어감
        if isinstance(result, str) and result.strip():
            self.feedback_label.setText(result.strip())
        else:
            self.feedback_label.setText(fallback.split("\n(Gemini")[0])

    # ------------------------------------------------------------ 프레임
    def on_frame(self, img, res, fps: float):
        self.video.show_image(img)
        self.fps_label.setText(f"FPS {fps:.1f}" + ("  ⚠ 흐림" if res.blurry else "")
                               + ("  ⚠ 어두움" if res.dark else ""))
        now = time.perf_counter()
        if self.reg is not None:
            self._on_registration_frame(res, now)
            return
        if self.runner is None:
            return
        r = self.runner
        if self.ctx.pipeline is not None:
            self.ctx.pipeline.target_mean = r.current_target(now)
        event = r.feed(res.lip, res.mouth, now, blurry=res.blurry)  # 흐린 프레임은 채점 제외

        if event == "calibrated":
            self.ctx.set_neutral_width(r.neutral_width)
            self._apply_neutral()
            if r.phase == Phase.PROMPT:
                self._on_prompt()
            elif r.phase == Phase.DONE:
                self._on_done()
        elif event == "attempt":
            self._update_buttons()
        elif event == "result":
            self._on_result()
            self._update_buttons()

        if r.phase == Phase.CALIBRATING:
            msg = "입에 힘을 빼고 다문 채 정면을 봐 주세요 (무표정 기준 재는 중)"
            if res.face_turned:
                msg = "고개를 돌리지 말고 카메라를 정면으로 봐 주세요."
            elif res.lip is None:
                msg = DARK_MSG if res.dark else "얼굴이 보이지 않아요. 카메라 정면에 앉아 주세요."
            self.phase_label.setText(msg)
            self.item_label.setText("😐")
            self.timer_bar.setValue(int(r.calibration.progress(now) * 100))
        elif r.phase == Phase.PROMPT:
            self.timer_bar.setValue(int(100 * (1 - r.time_left(now) / r.prompt_seconds)))
        elif r.phase == Phase.ATTEMPT:
            left = r.time_left(now)
            dur = r.attempt_duration()
            self.timer_bar.setValue(int(100 * (1 - left / dur)))
            if r.is_word:
                k = r.current_index(now)
                target = self.ctx.targets[r.sounds[k]]
                live = summarize_live(res.mouth, target)
                self.phase_label.setText(f"지금 따라 하세요! ({k + 1}/{len(r.sounds)} "
                                         f"{target.label})  {left:.1f}초")
                self.score_label.setText(f"{live:.0f}")
            else:
                hold = int(r.hold_progress * 100)
                self.phase_label.setText(f"입모양을 맞추고 유지하세요! 유지 {hold}%  ({left:.0f}초)")
                self.score_label.setText(f"{r.live_score:.0f}")
            self.coach_label.setText(f"👄 {r.live_hint}" if r.live_hint else "")
            if res.face_turned:
                self.phase_label.setText("정면을 봐 주세요! 옆얼굴은 채점하지 않아요")
            elif res.lip is None:
                self.phase_label.setText(DARK_MSG if res.dark else "얼굴이 보이지 않아요!")
            elif res.blurry:
                self.phase_label.setText(BLUR_MSG)
        elif r.phase == Phase.RESULT:
            self.timer_bar.setValue(100)

    def neutral_text(self) -> str:
        v = self.ctx.neutral_width()
        return f"{v:.3f}" if v else f"보정 전 (기본값 {DEFAULT_NEUTRAL_WIDTH})"
