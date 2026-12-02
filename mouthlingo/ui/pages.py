"""프로필, 리포트, 설정 화면."""
from __future__ import annotations

import time
from datetime import date

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
    QProgressBar, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from mouthlingo import storage
from mouthlingo.learning.items import get_item
from mouthlingo.learning.rewards import current_streak
from mouthlingo.services import gemini
from mouthlingo.ui.context import ROOT
from mouthlingo.ui.lesson_page import VideoLabel
from mouthlingo.vision.features import DEFAULT_NEUTRAL_WIDTH
from mouthlingo.vision.face_id import DEFAULT_SAMPLES, FaceCapture, FaceLogin, has_lbph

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
FACE_CONSENT = (
    "얼굴 로그인을 위해 이 프로필의 얼굴 사진 {n}장(200×200 흑백)을 찍어요.\n\n"
    "• 사진과 학습한 인식 모델은 이 PC의 cache/faces 폴더에만 저장돼요.\n"
    "• Gemini 등 외부 서비스로는 보내지 않아요 (코칭에는 점수·틀린 곳 텍스트만 가요).\n"
    "• 설정 화면에서 언제든 이 프로필의 얼굴 데이터를 지울 수 있어요.\n"
    "• 사진이나 닮은 사람에게 속을 수 있어서, 보안 로그인이 아니라 프로필을 빨리 고르는 기능이에요.\n\n"
    "얼굴을 등록할까요?"
)


class ProfilePage(QWidget):
    """프로필 고르기. 이름으로 고르거나, 얼굴을 등록해 두면 얼굴로 고른다 (LBPH)."""

    user_changed = Signal()
    face_logged_in = Signal()   # 얼굴로 프로필을 골랐음 → 메인 창이 레슨 화면으로
    faces_changed = Signal()

    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.mode: str | None = None      # None | "capture" | "login"
        self.capture: FaceCapture | None = None
        self.login: FaceLogin | None = None
        self._auto_login = False
        face_cfg = ctx.config.get("face", {}) or {}
        self.n_samples = int(face_cfg.get("samples", DEFAULT_SAMPLES))
        self.login_timeout = float(face_cfg.get("login_timeout", 8))

        outer = QHBoxLayout(self)
        left = QVBoxLayout()
        left.addWidget(QLabel("<h2>프로필</h2>이름으로 고르거나, 얼굴을 등록해 두면 얼굴로 고를 수 있어요."))
        self.list = QListWidget()
        self.list.itemDoubleClicked.connect(lambda _i: self.select())
        left.addWidget(self.list, 1)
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
        left.addLayout(row)
        self.info = QLabel("")
        left.addWidget(self.info)
        outer.addLayout(left, 1)

        face = QGroupBox("얼굴 로그인")
        fl = QVBoxLayout(face)
        self.video = VideoLabel()
        self.video.setMinimumSize(360, 270)
        fl.addWidget(self.video, 1)
        self.face_status = QLabel("")
        self.face_status.setWordWrap(True)
        fl.addWidget(self.face_status)
        self.face_bar = QProgressBar()
        self.face_bar.setRange(0, 100)
        fl.addWidget(self.face_bar)
        btns = QHBoxLayout()
        self.reg_btn = QPushButton("현재 프로필 얼굴 등록")
        self.reg_btn.clicked.connect(lambda: self.start_capture())
        self.login_btn = QPushButton("얼굴로 로그인")
        self.login_btn.clicked.connect(lambda: self.start_login())
        self.cancel_btn = QPushButton("그만하고 이름으로 고르기")
        self.cancel_btn.clicked.connect(self.cancel_face)
        for b in (self.reg_btn, self.login_btn, self.cancel_btn):
            btns.addWidget(b)
        fl.addLayout(btns)
        fl.addWidget(QLabel("<small>얼굴 사진은 이 PC에만 저장되고 외부로 보내지 않아요. "
                            "지우기: 설정 → 개인정보</small>"))
        outer.addWidget(face, 1)
        self.refresh()

    # ---------------- 목록
    def refresh(self):
        self.list.clear()
        for u in storage.list_users(self.ctx.conn):
            p = storage.get_progress(self.ctx.conn, u.id)
            streak = current_streak(p.streak, p.last_active_day, date.today())
            mark = "✔ " if u.id == self.ctx.user.id else ""
            cam = " · 🙂 얼굴 등록" if self.ctx.face_count(u.id) else ""
            it = QListWidgetItem(f"{mark}{u.name}   XP {p.xp} · 🔥 {streak}일 · 최고 {p.best_streak}일{cam}")
            it.setData(256, u.id)
            self.list.addItem(it)
        self.info.setText(f"현재 학습자: <b>{self.ctx.user.name}</b>")
        self._update_face_ui()

    def _update_face_ui(self):
        busy = self.mode is not None
        self.reg_btn.setEnabled(not busy)
        self.login_btn.setEnabled(not busy and self.ctx.faces.ready)
        self.cancel_btn.setEnabled(busy)
        if self.ctx.pipeline is not None:
            self.ctx.pipeline.collect_face = busy
        if not busy:
            n = self.ctx.face_count()
            self.reg_btn.setText("현재 프로필 얼굴 다시 등록" if n else "현재 프로필 얼굴 등록")

    def add_user(self):
        try:
            user = storage.create_user(self.ctx.conn, self.name_edit.text())
        except ValueError as e:
            QMessageBox.warning(self, "프로필", str(e))
            return
        self.name_edit.clear()
        self.cancel_face(quiet=True)
        self.ctx.set_user(user)
        self.refresh()
        self.user_changed.emit()
        self.start_capture()  # 새 프로필: 동의하면 바로 얼굴 등록

    def select(self):
        it = self.list.currentItem()
        if it is None:
            return
        user = storage.get_user(self.ctx.conn, it.data(256))
        if user:
            self.cancel_face(quiet=True)
            self.ctx.set_user(user)
            self.refresh()
            self.user_changed.emit()

    # ---------------- 얼굴 등록 (05a 촬영 → 05b 학습)
    def start_capture(self, confirm: bool = True) -> bool:
        if not has_lbph():
            QMessageBox.warning(self, "얼굴 등록", "얼굴 인식에는 opencv-contrib-python 이 필요해요.")
            return False
        if confirm:
            ans = QMessageBox.question(self, f"{self.ctx.user.name} 님 얼굴 등록",
                                       FACE_CONSENT.format(n=self.n_samples))
            if ans != QMessageBox.StandardButton.Yes:
                self.face_status.setText("얼굴 등록을 건너뛰었어요. 이름으로 고르면 돼요.")
                return False
        self.login = None
        self.capture = FaceCapture(self.n_samples)
        self.mode = "capture"
        self.face_bar.setValue(0)
        self.face_status.setText(f"{self.ctx.user.name} 님, 카메라를 정면으로 보고 고개를 살짝씩 움직여 주세요.")
        self._update_face_ui()
        return True

    def _finish_capture(self):
        faces = self.capture.faces
        self.capture, self.mode = None, None
        n = self.ctx.faces.save_samples(self.ctx.user.id, faces)
        self.face_bar.setValue(100)
        self.face_status.setText(f"✅ {self.ctx.user.name} 님 얼굴 {n}장을 등록했어요. "
                                 "다음에 앱을 켜면 얼굴로 프로필을 골라요.")
        self.refresh()
        self.faces_changed.emit()

    # ---------------- 얼굴 로그인 (05c 인식)
    def start_login(self, auto: bool = False) -> bool:
        if not self.ctx.faces.ready:
            self.face_status.setText("등록된 얼굴이 없어요. 이름으로 고르거나 얼굴을 먼저 등록해 주세요.")
            return False
        self.capture = None
        self.login = FaceLogin(self.ctx.faces, timeout=self.login_timeout)
        self.mode = "login"
        self._auto_login = auto
        self.face_bar.setValue(0)
        self.face_status.setText("얼굴을 확인하는 중이에요… 카메라를 정면으로 봐 주세요.")
        self._update_face_ui()
        return True

    def _finish_login(self, result):
        self.login, self.mode = None, None
        self.face_bar.setValue(100)
        user = storage.get_user(self.ctx.conn, result.user_id) if result.user_id is not None else None
        if user is None:
            why = ("얼굴이 보이지 않았어요" if result.reason == "no_face"
                   else "등록된 얼굴과 충분히 닮지 않았어요")
            self.face_status.setText(f"{why}. 목록에서 이름을 골라 주세요.")
            self._update_face_ui()
            return
        self.ctx.set_user(user)
        self.face_status.setText(f"🙂 {user.name} 님으로 로그인했어요 (LBPH 거리 {result.distance:.0f}).")
        self.refresh()
        self.user_changed.emit()
        self.face_logged_in.emit()

    def cancel_face(self, quiet: bool = False):
        was = self.mode
        self.mode, self.capture, self.login = None, None, None
        if was and not quiet:
            self.face_status.setText("얼굴 인식을 멈췄어요. 목록에서 이름을 골라 주세요."
                                     if was == "login" else "얼굴 등록을 취소했어요.")
        self._update_face_ui()

    @property
    def face_active(self) -> bool:
        return self.mode is not None

    def on_frame(self, img, res):
        if img is not None:
            self.video.show_image(img)
        now = time.perf_counter()
        if self.mode == "capture":
            self.capture.feed(res.face, now)
            self.face_bar.setValue(int(self.capture.progress * 100))
            if self.capture.done:
                self._finish_capture()
            elif res.face_turned:
                self.face_status.setText("고개를 너무 돌리지 말고 정면을 봐 주세요.")
            elif res.landmarks is None:
                self.face_status.setText("얼굴이 보이지 않아요. 카메라 정면에 앉아 주세요.")
            else:
                self.face_status.setText(f"찍는 중… {len(self.capture.faces)}/{self.capture.n}장 "
                                         "(고개를 살짝씩 위아래·좌우로)")
        elif self.mode == "login":
            result = self.login.feed(res.face, now)
            self.face_bar.setValue(int(self.login.progress(now) * 100))
            if result is not None:
                self._finish_login(result)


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
        path = ROOT / "results" / "exports" / f"attempts_{self.ctx.user.id}.csv"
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
    faces_changed = Signal()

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

        priv = QGroupBox("개인정보 · 얼굴 데이터 (현재 프로필)")
        f3 = QFormLayout(priv)
        note = QLabel("얼굴 사진·인식 모델과 입모양 등록값은 이 PC(cache 폴더)에만 저장되고 Gemini 등 외부로 "
                      "보내지 않아요. 얼굴 로그인은 사진이나 닮은 사람에게 속을 수 있어 보안 기능이 아니에요.")
        note.setWordWrap(True)
        f3.addRow(note)
        self.face_login = QCheckBox("앱을 켤 때 얼굴로 프로필 고르기 (등록된 얼굴이 있을 때)")
        self.face_login.setChecked(bool(ctx.settings.get("face_login", False)))
        self.face_login.toggled.connect(self.apply)
        f3.addRow(self.face_login)
        self.face_info = QLabel("")
        face_del = QPushButton("얼굴 데이터 삭제")
        face_del.clicked.connect(self.delete_face)
        row4 = QHBoxLayout()
        row4.addWidget(self.face_info)
        row4.addWidget(face_del)
        f3.addRow("얼굴 사진", row4)
        self.mouth_info = QLabel("")
        mouth_del = QPushButton("입모양 등록 삭제")
        mouth_del.clicked.connect(self.delete_mouth)
        row5 = QHBoxLayout()
        row5.addWidget(self.mouth_info)
        row5.addWidget(mouth_del)
        f3.addRow("입모양·무표정 값", row5)
        root.addWidget(priv)
        root.addStretch(1)
        self.refresh()

    def delete_face(self, confirm: bool = True):
        name = self.ctx.user.name
        if not self.ctx.face_count():
            QMessageBox.information(self, "얼굴 데이터", f"{name} 님은 등록된 얼굴이 없어요.")
            return
        if confirm and QMessageBox.question(
                self, "얼굴 데이터 삭제",
                f"{name} 님의 얼굴 사진과 인식 모델 속 데이터를 지울까요? 되돌릴 수 없어요."
        ) != QMessageBox.StandardButton.Yes:
            return
        self.ctx.faces.delete(self.ctx.user.id)
        self.refresh()
        self.faces_changed.emit()

    def delete_mouth(self, confirm: bool = True):
        name = self.ctx.user.name
        if confirm and QMessageBox.question(
                self, "입모양 등록 삭제",
                f"{name} 님의 내 입모양 등록값과 무표정 입 폭을 지울까요? 기본 입모양으로 채점하고, "
                "다음 레슨 때 다시 등록하게 해요."
        ) != QMessageBox.StandardButton.Yes:
            return
        self.ctx.clear_mouth_data()
        if self.ctx.pipeline is not None:
            self.ctx.pipeline.neutral_width = DEFAULT_NEUTRAL_WIDTH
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
        self.neutral.setText(f"{v:.3f}" if v else "보정 전 (입모양 등록 첫 단계나 레슨 시작 때 잽니다)")
        n = len(self.ctx.mouth_shapes())
        if self.ctx.registration_done():
            self.shapes.setText(f"{n}개 등록됨 (내 얼굴 기준으로 채점)")
        elif n:
            self.shapes.setText(f"{n}개만 등록됨 (다시 등록해야 레슨을 시작할 수 있어요)")
        else:
            self.shapes.setText("등록 전 (레슨 전에 꼭 등록해야 해요)")
        nf = self.ctx.face_count()
        self.face_info.setText(f"{self.ctx.user.name}: {nf}장 저장됨" if nf
                               else f"{self.ctx.user.name}: 없음")
        has_mouth = self.ctx.has_mouth_shapes() or self.ctx.neutral_width() is not None
        self.mouth_info.setText(f"{self.ctx.user.name}: " + ("저장됨" if has_mouth else "없음"))
        if gemini.is_available():
            self.gemini_status.setText("✅ GEMINI_API_KEY 확인됨")
        else:
            self.gemini_status.setText("오프라인 (.env 에 GEMINI_API_KEY 를 넣으면 사용)")

    def apply(self):
        s = self.ctx.settings
        s["use_tts"] = self.tts.isChecked()
        s["use_gemini"] = self.use_gemini.isChecked()
        s["show_landmarks"] = self.landmarks.isChecked()
        s["face_login"] = self.face_login.isChecked()
        self.ctx.save_settings()
        p = self.ctx.pipeline
        if p is not None:
            p.lighting = self.lighting.currentData()
            p.clahe_clip = self.clip.value()
            p.blur_threshold = self.blur.value()
            p.show_landmarks = self.landmarks.isChecked()
