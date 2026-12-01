"""프로필, 리포트, 설정 화면."""
from __future__ import annotations

from datetime import date

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
    QPushButton, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from mouthlingo import storage
from mouthlingo.learning.items import get_item
from mouthlingo.learning.rewards import current_streak
from mouthlingo.services import gemini
from mouthlingo.ui.context import ROOT

LANG_LABELS = {"ko": "한국어", "ja": "일본어", "en": "영어"}


def _item_text(item_id: str) -> str:
    try:
        return get_item(item_id).text
    except KeyError:
        return item_id


def rhythm_of(attempt) -> float | None:
    """시도 기록의 리듬 점수 (features["rhythm"]["score"]). 없으면 None."""
    f = attempt.features
    if isinstance(f, dict) and isinstance(f.get("rhythm"), dict):
        score = f["rhythm"].get("score")
        return float(score) if score is not None else None
    return None


# ---------------------------------------------------------------- 프로필
class ProfilePage(QWidget):
    user_changed = Signal()

    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        root = QVBoxLayout(self)
        root.addWidget(QLabel("<h2>프로필</h2>이름으로 학습자를 고릅니다 (얼굴 로그인 없음)."))
        self.list = QListWidget()
        self.list.itemDoubleClicked.connect(lambda _i: self.select())
        root.addWidget(self.list, 1)
        row = QHBoxLayout()
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("새 이름")
        add_btn = QPushButton("새 프로필 만들기")
        add_btn.clicked.connect(self.add_user)
        sel_btn = QPushButton("이 프로필로 학습")
        sel_btn.clicked.connect(self.select)
        row.addWidget(self.name_edit)
        row.addWidget(add_btn)
        row.addWidget(sel_btn)
        root.addLayout(row)
        self.info = QLabel("")
        root.addWidget(self.info)
        self.refresh()

    def refresh(self):
        self.list.clear()
        for u in storage.list_users(self.ctx.conn):
            p = storage.get_progress(self.ctx.conn, u.id)
            streak = current_streak(p.streak, p.last_active_day, date.today())
            mark = "✔ " if u.id == self.ctx.user.id else ""
            it = QListWidgetItem(f"{mark}{u.name}   XP {p.xp} · 🔥 {streak}일 · 최고 {p.best_streak}일")
            it.setData(256, u.id)
            self.list.addItem(it)
        self.info.setText(f"현재 학습자: <b>{self.ctx.user.name}</b>")

    def add_user(self):
        try:
            user = storage.create_user(self.ctx.conn, self.name_edit.text())
        except ValueError as e:
            QMessageBox.warning(self, "프로필", str(e))
            return
        self.name_edit.clear()
        self.ctx.set_user(user)
        self.refresh()
        self.user_changed.emit()

    def select(self):
        it = self.list.currentItem()
        if it is None:
            return
        user = storage.get_user(self.ctx.conn, it.data(256))
        if user:
            self.ctx.set_user(user)
            self.refresh()
            self.user_changed.emit()


# ---------------------------------------------------------------- 리포트
class ReportPage(QWidget):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        root = QVBoxLayout(self)
        head = QHBoxLayout()
        head.addWidget(QLabel("<h2>리포트</h2>"))
        head.addStretch(1)
        self.lang_box = QComboBox()
        self.lang_box.addItem("전체 언어", None)
        for code, name in LANG_LABELS.items():
            self.lang_box.addItem(name, code)
        self.lang_box.currentIndexChanged.connect(self.refresh)
        export_btn = QPushButton("CSV 내보내기")
        export_btn.clicked.connect(self.export)
        head.addWidget(self.lang_box)
        head.addWidget(export_btn)
        root.addLayout(head)
        self.summary = QLabel("")
        root.addWidget(self.summary)

        root.addWidget(QLabel("<b>문항별 요약</b> (평균 점수가 낮은 순)"))
        self.table = self._table(["언어", "레벨", "문항", "시도", "평균", "최고", "최근",
                                  "통과율", "자주 틀린 곳"])
        root.addWidget(self.table, 2)
        root.addWidget(QLabel("<b>최근 시도</b> (리듬: Lv2·3 입 벌림 FFT 리듬 점수)"))
        self.recent = self._table(["시각", "문항", "점수", "리듬", "판정", "틀린 곳", "XP"])
        root.addWidget(self.recent, 1)

    @staticmethod
    def _table(headers):
        t = QTableWidget(0, len(headers))
        t.setHorizontalHeaderLabels(headers)
        t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        t.verticalHeader().setVisible(False)
        return t

    @staticmethod
    def _fill(table, rows):
        table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, v in enumerate(row):
                table.setItem(r, c, QTableWidgetItem("" if v is None else str(v)))

    def refresh(self):
        lang = self.lang_box.currentData()
        uid = self.ctx.user.id
        df = storage.item_summary(self.ctx.conn, uid, lang)
        attempts = storage.get_attempts(self.ctx.conn, uid, lang)
        p = storage.get_progress(self.ctx.conn, uid)
        if attempts:
            avg = sum(a.score for a in attempts) / len(attempts)
            rate = sum(a.grade == "pass" for a in attempts) / len(attempts)
            rhythms = [r for r in (rhythm_of(a) for a in attempts) if r is not None]
            rtext = f" · 리듬 평균 {sum(rhythms) / len(rhythms):.0f}점" if rhythms else ""
            self.summary.setText(f"{self.ctx.user.name}: 시도 {len(attempts)}회 · 평균 {avg:.1f}점 · "
                                 f"통과율 {rate:.0%}{rtext} · 누적 XP {p.xp} · 최고 연속 {p.best_streak}일")
        else:
            self.summary.setText("아직 기록이 없어요. 레슨을 해 보세요!")
        rows = []
        if not df.empty:
            df = df.sort_values("mean_score")
            for _, r in df.iterrows():
                rows.append([LANG_LABELS.get(r.language, r.language), int(r.level),
                             _item_text(r.item_id), int(r.attempts), r.mean_score,
                             round(r.best_score), round(r.last_score),
                             f"{r.pass_rate:.0%}", r.top_wrong_segment])
        self._fill(self.table, rows)
        recent = []
        for a in reversed(attempts[-30:]):
            r = rhythm_of(a)
            recent.append([a.created_at.replace("T", " "), _item_text(a.item_id), round(a.score),
                           "" if r is None else round(r), a.grade, a.wrong_segment, a.xp])
        self._fill(self.recent, recent)

    def export(self):
        lang = self.lang_box.currentData()
        path = ROOT / "results" / f"attempts_{self.ctx.user.id}.csv"
        storage.export_csv(self.ctx.conn, path, self.ctx.user.id, lang)
        storage.export_csv(self.ctx.conn, path.with_name(f"summary_{self.ctx.user.id}.csv"),
                           self.ctx.user.id, lang, summary=True)
        QMessageBox.information(self, "내보내기", f"저장했어요:\n{path}\n{path.with_name(f'summary_{self.ctx.user.id}.csv')}")


# ---------------------------------------------------------------- 설정
class SettingsPage(QWidget):
    camera_restart = Signal(int)
    recalibrate = Signal()
    register_shapes = Signal()
    dev_mode = Signal(bool)

    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        cfg = ctx.config
        root = QVBoxLayout(self)
        root.addWidget(QLabel("<h2>설정</h2>"))

        cam = QGroupBox("카메라 · 전처리")
        f = QFormLayout(cam)
        self.cam_index = QSpinBox()
        self.cam_index.setRange(0, 9)
        self.cam_index.setValue(int(cfg["camera"]["index"]))
        cam_btn = QPushButton("카메라 다시 연결")
        cam_btn.clicked.connect(lambda: self.camera_restart.emit(self.cam_index.value()))
        row = QHBoxLayout()
        row.addWidget(self.cam_index)
        row.addWidget(cam_btn)
        f.addRow("카메라 번호", row)
        self.lighting = QComboBox()
        for label, val in (("보정 안 함 (기본, 밝은 방)", "none"), ("CLAHE (어둡거나 한쪽 그늘)", "clahe"),
                           ("전역 평활화", "global")):
            self.lighting.addItem(label, val)
        k = self.lighting.findData(cfg.get("preprocess", {}).get("method", "none"))
        self.lighting.setCurrentIndex(max(k, 0))  # 설정 파일 값으로 시작
        self.lighting.currentIndexChanged.connect(self.apply)
        f.addRow("조명 보정", self.lighting)
        self.clip = QDoubleSpinBox()
        self.clip.setRange(0.5, 8.0)
        self.clip.setSingleStep(0.5)
        self.clip.setValue(float(cfg["preprocess"]["clahe_clip"]))
        self.clip.valueChanged.connect(self.apply)
        f.addRow("CLAHE clip", self.clip)
        self.blur = QDoubleSpinBox()
        self.blur.setRange(0.0, 50.0)
        self.blur.setValue(float(cfg["preprocess"]["blur_threshold"]))
        self.blur.valueChanged.connect(self.apply)
        f.addRow("흐림 기준 (FFT 고주파 %)", self.blur)
        self.landmarks = QCheckBox("입술 윤곽 표시")
        self.landmarks.setChecked(bool(ctx.settings.get("show_landmarks", True)))
        self.landmarks.toggled.connect(self.apply)
        f.addRow(self.landmarks)
        self.neutral = QLabel("")
        calib_btn = QPushButton("무표정 다시 보정")
        calib_btn.clicked.connect(self.recalibrate.emit)
        row2 = QHBoxLayout()
        row2.addWidget(self.neutral)
        row2.addWidget(calib_btn)
        f.addRow("무표정 입 폭", row2)
        self.shapes = QLabel("")
        shapes_btn = QPushButton("내 입모양 다시 등록")
        shapes_btn.clicked.connect(self.register_shapes.emit)
        row3 = QHBoxLayout()
        row3.addWidget(self.shapes)
        row3.addWidget(shapes_btn)
        f.addRow("내 입모양", row3)
        self.dev = QCheckBox("개발 모드 (임계값·CLAHE 슬라이더 창, F12)")
        self.dev.toggled.connect(self.dev_mode.emit)
        f.addRow(self.dev)
        root.addWidget(cam)

        svc = QGroupBox("음성 · 피드백")
        f2 = QFormLayout(svc)
        self.tts = QCheckBox("문항을 소리로 들려주기 (Gemini TTS, 안 되면 오프라인 음성)")
        self.tts.setChecked(bool(ctx.settings.get("use_tts", True)))
        self.tts.toggled.connect(self.apply)
        self.use_gemini = QCheckBox("Gemini 코칭 피드백 사용 (점수·틀린 곳 텍스트만 전송)")
        self.use_gemini.setChecked(bool(ctx.settings.get("use_gemini", True)))
        self.use_gemini.toggled.connect(self.apply)
        f2.addRow(self.tts)
        f2.addRow(self.use_gemini)
        self.gemini_status = QLabel("")
        f2.addRow("Gemini 상태", self.gemini_status)
        root.addWidget(svc)
        root.addStretch(1)
        self.refresh()

    def set_dev_checked(self, on: bool):
        self.dev.blockSignals(True)
        self.dev.setChecked(bool(on))
        self.dev.blockSignals(False)

    def refresh(self):
        p = self.ctx.pipeline
        if p is not None:  # 개발 모드에서 바꾼 값과 맞춘다
            for box, val in ((self.clip, p.clahe_clip), (self.blur, p.blur_threshold)):
                box.blockSignals(True)
                box.setValue(float(val))
                box.blockSignals(False)
        v = self.ctx.neutral_width()
        self.neutral.setText(f"{v:.3f}" if v else "보정 전 (레슨 시작 때 잽니다)")
        n = len(self.ctx.mouth_shapes())
        self.shapes.setText(f"{n}개 등록됨 (내 얼굴 기준으로 채점)" if n
                            else "등록 전 (첫 레슨 때 등록, 기본 입모양으로 채점)")
        if gemini.is_available():
            self.gemini_status.setText("✅ GEMINI_API_KEY 확인됨")
        else:
            self.gemini_status.setText("오프라인 (.env 에 GEMINI_API_KEY 를 넣으면 사용)")

    def apply(self):
        s = self.ctx.settings
        s["use_tts"] = self.tts.isChecked()
        s["use_gemini"] = self.use_gemini.isChecked()
        s["show_landmarks"] = self.landmarks.isChecked()
        self.ctx.save_settings()
        p = self.ctx.pipeline
        if p is not None:
            p.lighting = self.lighting.currentData()
            p.clahe_clip = self.clip.value()
            p.blur_threshold = self.blur.value()
            p.show_landmarks = self.landmarks.isChecked()
