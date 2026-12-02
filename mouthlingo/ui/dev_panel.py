"""개발 모드 패널 (4장 트랙바를 앱 안의 슬라이더로): 임계값·CLAHE 값을 실시간으로 바꾼다.

* 전처리 값(CLAHE clip·타일, 감마, 흐림·어두움 기준)은 파이프라인에 바로 써서 다음 프레임부터 반영된다.
* 판정 값(진입/이탈 점수, EMA α, 유지 시간, 개별 소리 최대 시간, 음절당 시간)은 ctx.lesson_params 에 두고
  진행 중인 레슨에도 써서 다음 시도부터 반영된다. 레슨을 새로 시작해도 유지된다(앱을 끄면 초기화).
* 아래에는 측정값(FPS, 흐림 점수, 밝기, 입모양 특징)과 마지막 리듬 FFT 스펙트럼을 보여 준다.
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QGridLayout, QHBoxLayout, QLabel, QMessageBox, QPushButton, QSlider, QVBoxLayout, QWidget,
)

from mouthlingo.ui.context import ROOT
from mouthlingo.vision import tuning

DEV_PARAMS_PATH = ROOT / "results" / "dev" / "dev_params.yaml"


class RhythmPlot(QWidget):
    """리듬 대역(0.2~8 Hz) 크기 스펙트럼: 기준(회색)과 내 입 벌림(파랑)."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(110)
        self.rhythm = None

    def set_rhythm(self, rhythm) -> None:
        self.rhythm = rhythm
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#fafafa"))
        p.setPen(QColor("#888"))
        r = self.rhythm
        if r is None or len(r.freqs) < 2:
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "리듬 스펙트럼 (Lv2·3 시도 후)")
            return
        f0, f1 = float(r.freqs[0]), float(r.freqs[-1])
        top = max(float(r.user_spectrum.max()), float(r.ref_spectrum.max()), 1e-9)
        pad = 18

        def poly(mag):
            pts = [QPointF(pad + (w - 2 * pad) * (f - f0) / (f1 - f0),
                           h - pad - (h - 2 * pad) * m / top) for f, m in zip(r.freqs, mag)]
            return QPolygonF(pts)

        p.drawLine(pad, h - pad, w - pad, h - pad)
        p.drawText(pad, h - 3, f"{f0:.1f}Hz")
        p.drawText(w - pad - 40, h - 3, f"{f1:.0f}Hz")
        p.setPen(QPen(QColor("#999"), 2, Qt.PenStyle.DashLine))
        p.drawPolyline(poly(r.ref_spectrum))
        p.setPen(QPen(QColor("#1f6fd1"), 2))
        p.drawPolyline(poly(r.user_spectrum))
        p.setPen(QColor("#333"))
        p.drawText(pad, 14, f"{r.summary()}  (점선 기준 · 파랑 나)")


class DevPanel(QWidget):
    def __init__(self, ctx, lesson_page=None):
        super().__init__()
        self.ctx = ctx
        self.lesson_page = lesson_page
        self.active = True  # 꺼져 있으면 측정값 갱신을 건너뜀 (MainWindow.set_dev_mode)
        self.sliders: dict[str, QSlider] = {}
        self.value_labels: dict[str, QLabel] = {}

        root = QVBoxLayout(self)
        root.addWidget(QLabel("<b>개발 모드</b> · 슬라이더를 움직이면 바로 반영돼요"))
        grid = QGridLayout()
        for row, t in enumerate(tuning.TUNABLES):
            s = QSlider(Qt.Orientation.Horizontal)
            s.setRange(0, t.ticks)
            s.setValue(t.to_tick(self._current(t)))
            s.valueChanged.connect(lambda tick, t=t: self._on_slider(t, tick))
            val = QLabel(t.fmt(self._current(t)))
            val.setMinimumWidth(44)
            owner = "판정" if t.owner == "lesson" else "전처리"
            grid.addWidget(QLabel(f"{t.label} <span style='color:#999'>({owner})</span>"), row, 0)
            grid.addWidget(s, row, 1)
            grid.addWidget(val, row, 2)
            self.sliders[t.key], self.value_labels[t.key] = s, val
        root.addLayout(grid)

        btns = QHBoxLayout()
        reset_btn = QPushButton("기본값으로")
        reset_btn.clicked.connect(self.reset)
        save_btn = QPushButton("값 저장 (YAML)")
        save_btn.clicked.connect(self.save)
        btns.addWidget(reset_btn)
        btns.addWidget(save_btn)
        root.addLayout(btns)

        self.readout = QLabel("측정값: -")
        self.readout.setStyleSheet("font-family:Consolas,monospace; color:#333;")
        self.readout.setWordWrap(True)
        root.addWidget(self.readout)
        self.plot = RhythmPlot()
        root.addWidget(self.plot)
        root.addStretch(1)

    # ------------------------------------------------------------ 값
    def _current(self, t: tuning.Tunable) -> float:
        if t.owner == "pipeline":
            return tuning.read_value(self.ctx.pipeline, t)
        return tuning.read_value(self.ctx.lesson_params, t)

    def _runner(self):
        return getattr(self.lesson_page, "runner", None) if self.lesson_page else None

    def set_value(self, key: str, value: float) -> float:
        """한 값을 바꾼다 (슬라이더도 맞춘다). 실제로 쓴 값을 돌려준다."""
        t = tuning.get_tunable(key)
        if t.owner == "pipeline":
            v = tuning.write_value(self.ctx.pipeline, t, value)
        else:
            v = tuning.write_value(self.ctx.lesson_params, t, value)
            runner = self._runner()
            if runner is not None:
                tuning.write_value(runner, t, v)
        self._sync(t)
        if key == "judge_enter":  # 이탈 점수가 같이 내려갔을 수 있음
            self._sync(tuning.get_tunable("judge_exit"))
        return v

    def _sync(self, t: tuning.Tunable) -> None:
        v = self._current(t)
        s = self.sliders[t.key]
        if s.value() != t.to_tick(v):
            s.blockSignals(True)
            s.setValue(t.to_tick(v))
            s.blockSignals(False)
        self.value_labels[t.key].setText(t.fmt(v))

    def _on_slider(self, t: tuning.Tunable, tick: int) -> None:
        self.set_value(t.key, t.from_tick(tick))

    def values(self) -> dict:
        return {t.key: self._current(t) for t in tuning.TUNABLES}

    def reset(self) -> None:
        for t in tuning.TUNABLES:
            self.set_value(t.key, t.default)

    def save(self, path=None, quiet: bool = False):
        out = tuning.save_yaml(self.values(), path or DEV_PARAMS_PATH)
        if not quiet:
            QMessageBox.information(self, "개발 모드", f"저장했어요:\n{out}")
        return out

    # ------------------------------------------------------------ 측정값
    def on_frame(self, res, fps: float) -> None:
        if not self.active:
            return
        lines = [f"FPS {fps:5.1f}   흐림 {res.blur_score:5.1f}{' (흐림)' if res.blurry else ''}"
                 f"   밝기 {res.brightness:5.1f}{' (어두움)' if getattr(res, 'dark', False) else ''}"]
        if res.mouth is not None:
            m = res.mouth
            lines.append(f"벌림 {m.opening:.3f}  폭 {m.width:.3f}  둥글기 {m.roundness:.3f}  "
                         f"치아 {m.teeth:.3f}")
        else:
            lines.append("얼굴 없음")
        runner = self._runner()
        if runner is not None:
            lines.append(f"단계 {runner.phase.value}  실시간 점수 {runner.live_score:.0f}  "
                         f"유지 {runner.hold_progress:.0%}")
            last = runner.last_result
            if last is not None and last.rhythm is not self.plot.rhythm:
                self.plot.set_rhythm(last.rhythm)
        self.readout.setText("\n".join(lines))
