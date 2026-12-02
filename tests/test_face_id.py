"""얼굴 등록·로그인 (LBPH) 테스트: 합성 얼굴 무늬로 학습·인식·삭제를 확인한다."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from mouthlingo.vision.face_id import (
    FACE_SIZE, FaceCapture, FaceLogin, FaceStore, crop_face, has_lbph,
)

pytestmark = pytest.mark.skipif(not has_lbph(), reason="opencv-contrib-python 필요")
# 합성 무늬는 실제 얼굴보다 서로 가까워서(같은 사람 ~20, 다른 사람 ~45) 임계값을 낮춰 쓴다.
# 실제 앱은 수업 예제처럼 75.
T = 35.0


def person(seed: int):
    """사람마다 다른 무늬 + 찍을 때마다 조금씩 다른 잡음."""
    base = np.random.default_rng(seed).integers(0, 256, (25, 25)).astype(np.float32)
    import cv2
    base = cv2.resize(base, FACE_SIZE, interpolation=cv2.INTER_CUBIC)
    rng = np.random.default_rng(seed + 1000)

    def shot():
        return np.clip(base + rng.normal(0, 6, base.shape), 0, 255).astype(np.uint8)
    return shot


def test_crop_face_from_landmarks():
    frame = np.full((480, 640, 3), 128, np.uint8)
    pts = np.array([[200, 100, 0], [400, 100, 0], [300, 380, 0]], np.float32)
    face = crop_face(frame, pts)
    assert face.shape == (FACE_SIZE[1], FACE_SIZE[0]) and face.dtype == np.uint8
    assert crop_face(frame, None) is None
    assert crop_face(frame, np.array([[10, 10, 0], [12, 12, 0]], np.float32)) is None  # 너무 작음


def test_train_predict_delete(tmp_path):
    a, b = person(1), person(2)
    store = FaceStore(tmp_path / "faces", T)
    assert not store.ready and store.predict(a()) == (None, float("inf"))
    store.save_samples(1, [a() for _ in range(10)])
    store.save_samples(2, [b() for _ in range(10)])
    assert store.registered_users() == [1, 2] and store.count(1) == 10
    assert (tmp_path / "faces" / "lbph.yml").exists()
    assert store.predict(a())[0] == 1
    assert store.predict(b())[0] == 2
    stranger = person(3)()
    assert store.predict(stranger)[0] is None  # 임계값보다 멀면 모르는 얼굴

    # 다시 열면 저장된 모델을 읽는다
    again = FaceStore(tmp_path / "faces", T)
    assert again.predict(b())[0] == 2

    store.delete(2)
    assert store.count(2) == 0 and store.registered_users() == [1]
    assert store.predict(b())[0] != 2
    store.delete(1)
    assert not store.ready and not (tmp_path / "faces" / "lbph.yml").exists()


def test_capture_and_login_vote(tmp_path):
    a = person(1)
    cap = FaceCapture(n=5, interval=0.1)
    t = 0.0
    while not cap.done:
        cap.feed(a(), t)
        cap.feed(a(), t + 0.01)  # 간격보다 짧으면 안 찍음
        t += 0.2
    assert len(cap.faces) == 5 and cap.progress == 1.0

    store = FaceStore(tmp_path, T)
    store.save_samples(7, cap.faces)
    login = FaceLogin(store, need=4, window=6, timeout=5)
    res = None
    for k in range(10):
        res = login.feed(a(), k * 0.1)
        if res:
            break
    assert res.user_id == 7 and res.reason == "ok"

    unknown = FaceLogin(store, need=4, timeout=1.0)
    assert unknown.feed(person(9)(), 0.0) is None
    assert unknown.feed(person(9)(), 1.5).reason == "unknown"
    nobody = FaceLogin(store, timeout=1.0)
    nobody.feed(None, 0.0)
    assert nobody.feed(None, 2.0).user_id is None and nobody.result.reason == "no_face"


def test_profile_page_face_register_login_delete(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    from mouthlingo import storage
    from mouthlingo.ui.context import AppContext, load_config
    from mouthlingo.ui.main_window import LESSON_TAB, PROFILE_TAB, MainWindow
    from mouthlingo.vision.pipeline import Pipeline

    ctx = AppContext(load_config(), db_path=":memory:", settings_path=tmp_path / "s.json")
    assert ctx.faces.root == tmp_path / "faces"  # 테스트도 실제 cache 를 건드리지 않음
    assert ctx.settings["face_login"] is False  # 기본은 이름으로 고르기 (얼굴 로그인은 설정에서 켬)
    pipe = Pipeline(ctx.config, analyzer=SimpleNamespace(close=lambda: None))
    win = MainWindow(ctx, start_camera=False, pipeline=pipe)
    assert win.nav.currentRow() == LESSON_TAB  # 등록된 얼굴이 없으면 그대로 레슨부터

    page = win.profile
    page.n_samples = 6
    win.nav.setCurrentRow(PROFILE_TAB)
    assert page.start_capture(confirm=False) and pipe.collect_face
    a = person(1)
    for k in range(40):
        if not page.face_active:
            break
        win._on_frame(None, SimpleNamespace(face=a(), face_turned=False, landmarks=1))
        page.capture and setattr(page.capture, "_last", -1e9)  # 촬영 간격 건너뛰기
    me = ctx.user
    assert ctx.face_count() == 6 and not pipe.collect_face

    # 다른 프로필로 바꿨다가 얼굴로 다시 로그인
    other = storage.create_user(ctx.conn, "친구")
    ctx.set_user(other)
    assert page.start_login()
    for _ in range(20):
        if not page.face_active:
            break
        win._on_frame(None, SimpleNamespace(face=a(), face_turned=False, landmarks=1))
    assert ctx.user.id == me.id and win.nav.currentRow() == LESSON_TAB

    # 다음 실행: 기본은 얼굴 로그인 꺼짐 → 이름으로 고르고 레슨 화면부터
    win1 = MainWindow(ctx, start_camera=False, pipeline=pipe)
    assert win1.nav.currentRow() == LESSON_TAB and win1.profile.mode is None
    win1.close()
    # 설정에서 얼굴 로그인을 켜 두면 프로필 화면에서 얼굴 로그인부터
    ctx.settings["face_login"] = True
    win2 = MainWindow(ctx, start_camera=False, pipeline=pipe)
    assert win2.nav.currentRow() == PROFILE_TAB and win2.profile.mode == "login"
    win2.nav.setCurrentRow(LESSON_TAB)  # 다른 화면으로 가면 멈춤
    assert win2.profile.mode is None and not pipe.collect_face
    win2.close()

    # 설정 → 삭제
    ctx.set_mouth_shapes({"a": {"mean": [0.5, 1.0, 0.5, 0.1], "std": [0.1, 0.1, 0.1, 0.1]}})
    ctx.set_neutral_width(0.3)
    win.settings_page.refresh()
    win.settings_page.delete_face(confirm=False)
    win.settings_page.delete_mouth(confirm=False)
    assert ctx.face_count() == 0 and not ctx.faces.ready
    assert not ctx.has_mouth_shapes() and ctx.neutral_width() is None
    ctx.settings["face_login"] = True
    assert not ctx.face_login_ready()
    win.close()
