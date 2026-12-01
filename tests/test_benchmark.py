"""벤치마크 도구 테스트. 카메라·모델 없이 작은 크기로 돌려 결과의 방향이 맞는지 확인한다."""
import numpy as np
import pandas as pd
import pytest

from mouthlingo.benchmark import blur, judge, latency, lighting, report, synth
from mouthlingo.vision import preprocess
from mouthlingo.vision.analysis import compute_lip_features
from mouthlingo.vision.decision import load_targets, score_sound


# ---------------------------------------------------------------- 합성 데이터
def test_scene_is_deterministic():
    a, fa = synth.textured_scene(120, 160, seed=3)
    b, fb = synth.textured_scene(120, 160, seed=3)
    assert a.dtype == np.uint8 and a.shape == (120, 160)
    assert np.array_equal(a, b) and np.array_equal(fa, fb)
    assert fa.any()


def test_illumination_darkens_right_side():
    img, _ = synth.textured_scene(120, 160)
    dark = synth.apply_illumination(img, 0.7, noise_sigma=0)
    assert lighting.lr_ratio(dark) < 0.6 * lighting.lr_ratio(img)
    with pytest.raises(ValueError):
        synth.illumination_field(10, 10, 1.0)


@pytest.mark.parametrize("s", [100.0, 85.0, 70.0, 55.0, 20.0])
def test_features_for_score_hits_target(s):
    t = load_targets()["ko:a"]
    assert score_sound(synth.features_for_score(t, s), t).score == pytest.approx(s, abs=1e-6)


def test_score_stream_statistics():
    x = synth.score_stream(5000, 70.0, 5.0, np.random.default_rng(0))
    assert abs(x.mean() - 70.0) < 0.5
    assert 4.0 < x.std() < 6.0


def test_synthetic_landmarks_feed_feature_extractor():
    pts = synth.synthetic_landmarks(640, 360, opening=0.3)
    f = compute_lip_features(pts)
    assert f.opening == pytest.approx(0.3, rel=1e-3)
    assert f.width > 0 and f.roundness > 0


def test_simulate_attempt_shape():
    targets = load_targets()
    seq = synth.simulate_attempt(["ko:a", "ko:i"], targets, np.random.default_rng(0))
    assert seq.ndim == 2 and seq.shape[1] == 4 and len(seq) >= 8


# ---------------------------------------------------------------- 조명
def test_clahe_evens_out_lighting_better_than_global():
    df = lighting.run_lighting_benchmark(strengths=(0.8,), seeds=(0,), size=(180, 240), repeats=1)
    m = df.set_index("method")
    # CLAHE 는 어두운 쪽을 끌어올려 좌우 밝기 비가 1 에 더 가깝다
    assert m.loc["clahe", "lr_ratio"] > m.loc["none", "lr_ratio"]
    assert m.loc["clahe", "lr_ratio"] > m.loc["global", "lr_ratio"]
    # 전역 평활화는 블록 간 밝기 차를 오히려 키운다
    assert m.loc["global", "block_std"] > m.loc["clahe", "block_std"]
    assert m.loc["none", "noise_gain"] == pytest.approx(1.0)


def test_clip_limit_trades_uniformity_for_noise():
    sw = lighting.clip_limit_sweep(clips=(1.0, 4.0), seeds=(0,), size=(180, 240))
    lo, hi = sw.iloc[0], sw.iloc[1]
    assert hi.block_std < lo.block_std
    assert hi.noise_gain > lo.noise_gain


def test_entropy_bounds():
    assert lighting.entropy(np.zeros((10, 10), np.uint8)) == 0.0
    flat = np.arange(256, dtype=np.uint8).reshape(16, 16)
    assert lighting.entropy(flat) == pytest.approx(8.0)


# ---------------------------------------------------------------- 흐림
@pytest.fixture(scope="module")
def blur_df():
    return blur.run_blur_benchmark(sigmas=(0.0, 0.5, 2.0, 4.0), gains=(0.5, 1.0),
                                   noises=(0.0, 5.0), seeds=(0, 1), size=(120, 160), repeats=1)


def test_both_blur_scores_drop_with_sigma(blur_df):
    s = blur.summarize_blur(blur_df).set_index("method")
    assert (s["spearman"] < -0.8).all()
    assert (s["auc"] > 0.9).all()


def test_fft_less_sensitive_to_brightness(blur_df):
    s = blur.summarize_blur(blur_df).set_index("method")
    assert s.loc["fft", "brightness_cv"] < s.loc["laplacian", "brightness_cv"]


def test_roc_auc():
    assert blur.roc_auc(np.array([3, 4]), np.array([1, 2])) == 1.0
    assert blur.roc_auc(np.array([1, 2]), np.array([3, 4])) == 0.0
    assert blur.roc_auc(np.array([1]), np.array([1])) == 0.5


def test_normalized_curves_start_at_one(blur_df):
    c = blur.normalized_curves(blur_df)
    assert np.allclose(c[c.sigma == 0.0]["norm_mean"], 1.0)


# ---------------------------------------------------------------- DTW · 히스테리시스
def test_dtw_correct_scores_higher_than_wrong():
    df = judge.run_dtw_distribution(trials=3, noises=(0.3,))
    s = judge.summarize_dtw(df).iloc[0]
    assert s.correct_mean > s.wrong_mean + 15
    assert s.true_pass_rate > 0.9
    assert s.false_pass_rate < 0.2


def test_window_sweep_reports_each_window():
    w = judge.dtw_window_sweep(windows=(None, 4), trials=4)
    assert list(w["window"]) == ["없음", "4"]
    assert w.loc[w.window == "없음", "mean_abs_diff"].iloc[0] == 0


def test_flips_counter():
    assert judge.flips_per_100(np.array([0, 1, 0, 1, 0], bool)) == pytest.approx(100.0)
    assert judge.flips_per_100(np.ones(10, bool)) == 0.0


def test_hysteresis_reduces_flicker_near_threshold():
    rng = np.random.default_rng(0)
    scores = synth.score_stream(800, 67.0, 6.0, rng)
    single = judge.run_judge(scores, judge.JUDGE_CONFIGS[0])[0]
    hyst = judge.run_judge(scores, judge.JUDGE_CONFIGS[2])[0]
    both = judge.run_judge(scores, judge.JUDGE_CONFIGS[3])[0]
    assert judge.flips_per_100(hyst) < judge.flips_per_100(single)
    assert judge.flips_per_100(both) <= judge.flips_per_100(hyst)


def test_hysteresis_benchmark_summary():
    df = judge.run_hysteresis_benchmark(levels=(55, 66, 85), noise_sds=(6.0,), n_frames=200, runs=2)
    s = judge.summarize_hysteresis(df).set_index("config")
    assert s.loc["단일 임계 70", "flips_per_100_near"] > s.loc["히스테리시스+EMA (앱 기본)", "flips_per_100_near"]
    assert (s["holding_when_good"] > 0.9).all()
    # EMA 는 진입을 늦춘다 (반응 지연이라는 대가)
    assert s.loc["EMA 만", "frames_to_enter_good"] >= s.loc["단일 임계 70", "frames_to_enter_good"]


# ---------------------------------------------------------------- 지연
class FakeLandmarker:
    def __init__(self, pts):
        self.pts = pts
        self.calls = 0

    def detect(self, frame, ts):
        self.calls += 1
        return self.pts


def test_latency_with_fake_landmarker():
    frames = latency.synthetic_frames(8, size=(180, 320))
    fake = FakeLandmarker(synth.synthetic_landmarks(320, 180))
    df = latency.run_latency(frames, fake, warmup=2)
    assert len(df) == 6 and fake.calls == 8
    assert df["face"].all()
    assert (df[list(latency.STAGES)] >= 0).all().all()
    assert np.allclose(df["total"], df[list(latency.STAGES)].sum(axis=1))
    sub = df[list(latency.PRE_SUBSTAGES)].sum(axis=1)
    assert (sub <= df["preprocess"] + 1e-6).all()


def test_latency_without_landmarker_still_scores():
    df = latency.run_latency(latency.synthetic_frames(4, size=(90, 160)), None, warmup=0)
    assert df["landmark"].isna().all()
    assert (~df["face"]).all() and df["score"].notna().all()
    s = latency.summarize_latency(df)
    fps = s[s.stage == "fps(처리)"]["mean_ms"].iloc[0]
    assert fps == pytest.approx(1000 / df["total"].mean())


class LateFace(FakeLandmarker):
    """처음 k 번은 얼굴 없음, 그다음부터 얼굴."""

    def __init__(self, pts, k):
        super().__init__(pts)
        self.k = k

    def detect(self, frame, ts):
        self.calls += 1
        return self.pts if self.calls > self.k else None


def test_latency_waits_for_face_and_stops_at_limit():
    pts = synth.synthetic_landmarks(320, 180)
    fake = LateFace(pts, k=4)
    seen = []
    df = latency.run_latency(latency.synthetic_frames(50, size=(180, 320)), fake, warmup=0,
                             limit=10, wait_face=30.0,
                             on_frame=lambda f, r, info: seen.append(info["waiting"]) or True)
    assert len(df) == 10 and df["face"].all()  # 얼굴 기다린 4장은 빠짐
    assert seen[:4] == [True] * 4 and not seen[4]
    assert fake.calls == 14


def test_latency_preview_can_stop():
    df = latency.run_latency(latency.synthetic_frames(50, size=(90, 160)), None, warmup=0,
                             on_frame=lambda f, r, info: info["measured"] < 3)
    assert len(df) == 3


def test_latency_blank_camera_aborts():
    black = (np.zeros((90, 160, 3), np.uint8) for _ in range(100))
    with pytest.raises(latency.BlankCameraError):
        latency.run_latency(black, None, warmup=0, blank_abort=10)
    assert latency.is_blank(np.full((90, 160, 3), 128, np.uint8))  # 한 가지 색
    assert not latency.is_blank(next(latency.synthetic_frames(1, size=(90, 160))))


# ---------------------------------------------------------------- 저장 · 스크립트
def test_md_table():
    t = report.md_table(pd.DataFrame({"a": [1.23456, np.nan], "b": ["x", "y"]}))
    lines = t.splitlines()
    assert lines[0] == "| a | b |" and lines[2] == "| 1.23 | x |" and lines[3] == "|  | y |"


def test_run_benchmark_script_writes_outputs(tmp_path):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_benchmark.py"
    spec = importlib.util.spec_from_file_location("run_benchmark", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.main(["--quick", "--only", "latency", "dtw", "--no-landmark", "--frames", "8",
                    "--out", str(tmp_path)])
    lat, dtw = out / "latency" / "synthetic_fast", out / "dtw"  # 실험별 하위 폴더
    for f in ("latency_frames.csv", "latency_summary.csv", "latency_stages.png", "summary.md"):
        assert (lat / f).exists(), f
    for f in ("dtw_scores.csv", "dtw_summary.csv", "dtw_distribution.png", "summary.md"):
        assert (dtw / f).exists(), f
    assert "DTW" in (dtw / "summary.md").read_text(encoding="utf-8")
    assert "![](latency_stages.png)" in (lat / "summary.md").read_text(encoding="utf-8")
    assert not (out / "summary.md").exists()  # 일부만 돌리면 전체 요약은 안 만듦
    assert mod.result_dir(out, "latency", mod.parse_args(["--source", "camera:0"])) == out / "latency" / "camera0_fast"
    assert mod._relink(["![](a.png)"], "blur") == ["![](blur/a.png)"]
    # 개선 전(full)도 돌리면 전후 비교표가 생긴다
    mod.main(["--quick", "--only", "latency", "--no-landmark", "--frames", "8", "--mode", "full",
              "--out", str(tmp_path)])
    cmp = (out / "latency" / "compare_synthetic.md").read_text(encoding="utf-8")
    assert "개선 전" in cmp and "pre_blur_fft" in cmp


def test_fast_mode_checks_blur_every_10_frames_on_small_image():
    from mouthlingo.vision.pipeline import BLUR_EVERY
    frames = list(latency.synthetic_frames(25, size=(720, 1280)))
    full = latency.run_latency(iter(frames), None, warmup=0, mode="full")
    fast = latency.run_latency(iter(frames), None, warmup=0, mode="fast")
    # 흐림 점수는 10프레임마다만 새로 계산 (그 사이에는 앞 값 유지)
    assert fast["blur_score"].iloc[1:BLUR_EVERY].eq(fast["blur_score"].iloc[0]).all()
    assert fast["pre_blur_fft"].mean() < full["pre_blur_fft"].mean() / 5
    assert fast["preprocess"].mean() < full["preprocess"].mean()
    with pytest.raises(ValueError):
        latency.LatencyProbe(mode="slow")


def test_preprocess_blur_score_is_brightness_invariant_ish():
    """FFT 점수는 직류 제거 덕분에 밝기 배율에 거의 안 변한다 (보고서 주장의 근거)."""
    img, _ = synth.textured_scene(120, 160)
    a = preprocess.blur_score(synth.scale_brightness(img, 0.6))
    b = preprocess.blur_score(img)
    assert abs(a - b) / b < 0.1
