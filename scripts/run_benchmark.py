"""마우스링고 실험·평가 벤치마크 실행 스크립트.

사용 예 (프로젝트 폴더에서)
    python scripts/run_benchmark.py                    # 전체 실험, 합성 프레임
    python scripts/run_benchmark.py --only latency --source camera:0 --frames 300   (미리보기 창, q 로 멈춤)
    python scripts/run_benchmark.py --only latency --source data/sample.mp4
    python scripts/run_benchmark.py --quick            # 빠른 확인용 (적은 반복)

결과는 실험마다 하위 폴더에 CSV, PNG, summary.md 로 저장된다 (같은 실험을 다시 돌리면 그 폴더만 바뀜).

    results/benchmark/
      summary.md                 전체 실험을 돌렸을 때만 (모든 실험 요약)
      latency/<입력>/            FPS·단계별 지연 (camera0, synthetic, 영상 이름 ...)
      lighting/  blur/  dtw/  hysteresis/
"""
from __future__ import annotations

import argparse
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):  # 윈도우 콘솔에서 한글이 깨지지 않게
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from mouthlingo.benchmark import blur, judge, latency, lighting, report  # noqa: E402

EXPERIMENTS = ("latency", "lighting", "blur", "dtw", "hysteresis")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", choices=EXPERIMENTS, help="일부 실험만 실행")
    p.add_argument("--out", default=str(ROOT / "results" / "benchmark"), help="결과 폴더")
    p.add_argument("--source", default="synthetic",
                   help="지연 측정 입력: synthetic | camera:<번호> | 영상 파일 | 이미지 폴더")
    p.add_argument("--frames", type=int, default=150, help="지연 측정 프레임 수")
    p.add_argument("--backend", default="auto", choices=("auto", "msmf", "dshow", "any"),
                   help="카메라 백엔드 (앱과 같은 기본값 auto: MSMF 먼저, 안 되면 DirectShow)")
    p.add_argument("--mode", default="fast", choices=latency.MODES,
                   help="전처리 방식: fast = 앱과 같음(흐림 검사를 320×180·10프레임마다, 개선 후), "
                        "full = 원본 해상도 매 프레임 CLAHE·FFT(개선 전)")
    p.add_argument("--no-preview", action="store_true", help="카메라 미리보기 창을 띄우지 않음")
    p.add_argument("--wait-face", type=float, default=10.0,
                   help="카메라 입력일 때 얼굴이 잡힐 때까지 기다리는 최대 초 (0 이면 바로 측정)")
    p.add_argument("--model", default=str(ROOT / "models" / "face_landmarker.task"),
                   help="FaceLandmarker 모델 경로 (없으면 랜드마크 단계 생략)")
    p.add_argument("--no-landmark", action="store_true", help="랜드마크 단계 생략")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quick", action="store_true", help="반복 수를 줄여 빠르게 실행")
    return p.parse_args(argv)


def _frames_for(source: str, n: int, size, backend: str = "auto"):
    if source == "synthetic":
        return latency.synthetic_frames(n, size), "synthetic"
    if source.startswith("camera:"):
        cam = latency.CameraFrames(int(source.split(":", 1)[1]), backend=backend)
        print(f"[latency] 웹캠 {source} 연결 ({cam.backend})", flush=True)
        return cam.frames(None), source
    path = Path(source)
    if path.is_dir():
        return latency.image_frames(path, n), path.name
    return latency.video_frames(path, n), path.name


def run_latency(args, out: Path, md: list[str]):
    lm = None if args.no_landmark else latency.load_landmarker(args.model)
    dfs = []
    sizes = [(720, 1280), (360, 640)] if args.source == "synthetic" else [None]
    for size in sizes:
        frames, name = _frames_for(args.source, args.frames, size or (720, 1280), args.backend)
        if lm is not None:  # VIDEO 모드 타임스탬프를 새로 시작하려고 해상도마다 새로 만든다
            lm.close()
            lm = latency.load_landmarker(args.model)
        if args.source.startswith("camera:"):
            preview = None if args.no_preview else _CameraPreview()
            try:
                dfs.append(latency.run_latency(
                    frames, lm, source=name, limit=args.frames,
                    wait_face=args.wait_face if lm is not None else 0.0,
                    on_frame=_progress(args.frames, preview), blank_abort=60,
                    mode=args.mode, lighting=_app_lighting()))
            except latency.BlankCameraError as e:
                print(f"[latency] 중단: {e}", flush=True)
                raise SystemExit(1)
            finally:
                if preview is not None:
                    preview.close()
        else:
            dfs.append(latency.run_latency(frames, lm, source=name, mode=args.mode,
                                           lighting=_app_lighting()))
    if lm is not None:
        lm.close()
    import pandas as pd
    df = pd.concat(dfs, ignore_index=True)
    summ = latency.summarize_latency(df)
    report.save_csv(df, out, "latency_frames.csv")
    report.save_csv(summ, out, "latency_summary.csv")
    report.plot_latency(df, summ, out)
    md += ["## 1. FPS 와 단계별 지연", "",
           f"입력: `{args.source}`, 프레임 {args.frames}장 (앞 5장 워밍업 제외). "
           f"전처리 방식: {MODE_LABELS[args.mode]}. "
           f"랜드마크 단계: {'MediaPipe FaceLandmarker' if lm is not None else '생략(모델 없음)'}.", "",
           report.md_table(summ.rename(columns={"mean_ms": "mean", "median_ms": "median",
                                                "p95_ms": "p95", "max_ms": "max"})), "",
           "fps 행의 값은 ms 가 아니라 초당 프레임, face_rate 행은 얼굴 검출 비율이다. "
           + (_face_note(summ) if args.source.startswith("camera:") else
              "합성 프레임에는 얼굴이 없어서 랜드마크 시간은 검출 실패 경로의 시간이며, "
              "채점 단계는 합성 랜드마크로 대신 측정했다. 실제 수치는 `--source camera:0` 으로 다시 잰다."), "",
           "전처리 세부 시간 (pre_* 행, preprocess 에 포함): " + ", ".join(
               f"{r.resolution} 조명 {r.l:.1f} ms · FFT 흐림 {r.f:.1f} ms"
               for r in _pre_breakdown(summ).itertuples()) + ".", "",
           "![](latency_stages.png)", "", "![](latency_timeline.png)", ""]
    _write_compare(out)


MODE_LABELS = {"full": "개선 전 (원본 해상도 매 프레임 CLAHE·FFT)",
               "fast": "개선 후 (앱과 같음: FFT 흐림 검사를 320×180·10프레임마다, 조명 보정은 설정값)"}
COMPARE_STAGES = ("preprocess", "pre_lighting", "pre_blur_fft", "landmark", "scoring", "total",
                  "fps(처리)", "fps(실측)", "face_rate")


def _write_compare(out: Path) -> Path | None:
    """같은 입력의 개선 전(_full)·후(_fast) 결과가 둘 다 있으면 비교표 compare_<입력>.md 를 만든다."""
    import pandas as pd
    slug = out.name.rsplit("_", 1)[0]
    full, fast = out.parent / f"{slug}_full", out.parent / f"{slug}_fast"
    if not ((full / "latency_summary.csv").exists() and (fast / "latency_summary.csv").exists()):
        return None
    def load(folder):  # 해상도가 여럿이면(합성) 첫 해상도(1280x720)끼리 비교
        d = pd.read_csv(folder / "latency_summary.csv", encoding="utf-8-sig")
        return d[d.resolution == d.resolution.iloc[0]].set_index("stage")["mean_ms"]
    a, b = load(full), load(fast)
    rows = [{"stage": st, "개선 전": round(a[st], 2), "개선 후": round(b[st], 2),
             "배율": (round(a[st] / b[st], 1) if b[st] and not st.startswith(("fps", "face"))
                    else round(b[st] / a[st], 1) if a[st] and st.startswith("fps") else "")}
            for st in COMPARE_STAGES if st in a and st in b]
    table = pd.DataFrame(rows)
    path = out.parent / f"compare_{slug}.md"
    path.write_text("\n".join([
        f"# 지연 개선 전후 비교 ({slug})", "",
        f"* 개선 전: {MODE_LABELS['full']}", f"* 개선 후: {MODE_LABELS['fast']}", "",
        "단계 값은 평균 ms, fps 는 초당 프레임. 배율은 시간은 '전/후', fps 는 '후/전'.", "",
        report.md_table(table), ""]), encoding="utf-8")
    print(f"[latency] 개선 전후 비교: {path}", flush=True)
    return path


def _face_note(summ) -> str:
    rate = float(summ[summ.stage == "face_rate"]["mean_ms"].iloc[0])
    print(f"[latency] 얼굴 검출 비율 {rate:.0%}", flush=True)
    if rate < 0.8:
        print("[latency] 경고: 얼굴이 잘 안 잡혀서 랜드마크·채점 시간이 실제와 다를 수 있어요. 다시 재 보세요.",
              flush=True)
        return (f"얼굴 검출 비율이 {rate:.0%} 라서 얼굴이 없던 프레임의 랜드마크 시간은 검출 실패 경로의 시간이다 "
                "(채점은 합성 랜드마크로 대신 측정).")
    return (f"웹캠 실측: 얼굴 검출 비율 {rate:.0%}. 미리보기 창을 그리는 시간은 실측 FPS 에서 뺐다.")


class _CameraPreview:
    """측정 중 작은 미리보기 창 (거울 화면, 얼굴 검출 여부, 프레임 수). q 로 멈춤."""

    WIN = "Mouthlingo benchmark (q: stop)"

    def show(self, frame, row, info) -> bool:
        h, w = frame.shape[:2]
        img = cv2.resize(frame, (640, int(640 * h / w)))
        if info["blank"]:
            msg, color = "BLANK CAMERA", (0, 0, 255)
        elif info["waiting"]:
            msg, color = ("FACE OK - starting" if row["face"] else "WAITING FOR FACE"), (0, 200, 255)
        else:
            msg, color = ("FACE OK" if row["face"] else "NO FACE"), ((0, 200, 0) if row["face"] else (0, 0, 255))
        n = f"{info['measured']}/{info['limit']}" if info["limit"] else str(info["measured"])
        cv2.rectangle(img, (0, 0), (640, 34), (0, 0, 0), -1)
        cv2.putText(img, f"{msg}   frame {n}   face {info['face_rate']:.0%}", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        cv2.imshow(self.WIN, img)
        return (cv2.waitKey(1) & 0xFF) not in (ord("q"), ord("Q"))

    def close(self):
        try:
            cv2.destroyWindow(self.WIN)
            cv2.waitKey(1)
        except cv2.error:
            pass


def _progress(limit: int, preview):
    """콘솔에 진행률·얼굴 비율을 찍고 미리보기를 갱신한다."""
    state = {"last": -1, "waiting_said": False}

    def cb(frame, row, info):
        if info["waiting"] and not state["waiting_said"]:
            print("[latency] 카메라에 얼굴이 보이게 정면을 봐 주세요. 얼굴이 잡히면 측정을 시작해요.", flush=True)
            state["waiting_said"] = True
        k = info["measured"]
        if k and k % 30 == 0 and k != state["last"]:
            state["last"] = k
            print(f"[latency] {k}/{limit} 프레임, 얼굴 검출 {info['face_rate']:.0%}", flush=True)
        return preview.show(frame, row, info) if preview is not None else True

    return cb


def _pre_breakdown(summ):
    import pandas as pd
    piv = summ.pivot_table(index="resolution", columns="stage", values="mean_ms", sort=False)
    return pd.DataFrame({"resolution": piv.index, "l": piv["pre_lighting"].to_numpy(),
                         "f": piv["pre_blur_fft"].to_numpy()})


def run_lighting(args, out: Path, md: list[str]):
    seeds = (0,) if args.quick else (0, 1, 2)
    df = lighting.run_lighting_benchmark(seeds=seeds, repeats=2 if args.quick else 5)
    summ = lighting.summarize_lighting(df)
    sweep = lighting.clip_limit_sweep(seeds=seeds)
    report.save_csv(df, out, "lighting_raw.csv")
    report.save_csv(summ, out, "lighting_summary.csv")
    report.save_csv(sweep, out, "lighting_clahe_clip.csv")
    report.plot_lighting(summ, sweep, out)
    strong = summ[summ.strength == summ.strength.max()].copy()
    strong["method"] = strong["method"].map(lighting.METHOD_LABELS)
    md += ["## 2. 조명 보정: CLAHE vs 전역 히스토그램 평활화", "",
           f"합성 장면 {len(seeds)}개에 오른쪽이 어두운 조명(세기 0~0.85)과 센서 잡음 σ=3 을 입혔다. "
           "지표 정의는 `mouthlingo/benchmark/lighting.py` 머리말 참고.", "",
           f"가장 강한 조명 불균일(세기 {summ.strength.max():g}) 결과:", "",
           report.md_table(strong.drop(columns=["strength"])), "",
           "CLAHE clipLimit 조정 (세기 0.7):", "", report.md_table(sweep), "",
           "![](lighting_examples.png)", "", "![](lighting_metrics.png)", "",
           "![](lighting_clahe_clip.png)", ""]


def run_blur(args, out: Path, md: list[str]):
    seeds = (0, 1) if args.quick else (0, 1, 2, 3)
    df = blur.run_blur_benchmark(seeds=seeds, repeats=1 if args.quick else 3)
    summ = blur.summarize_blur(df)
    curves = blur.normalized_curves(df)
    report.save_csv(df, out, "blur_raw.csv")
    report.save_csv(summ, out, "blur_summary.csv")
    report.plot_blur(df, curves, out)
    s = summ.copy()
    s["method"] = s["method"].map(blur.METHOD_LABELS)
    md += ["## 3. 흐림 감지: FFT 고주파 비율 vs Laplacian 분산", "",
           f"합성 장면 {len(seeds)}개 × 가우시안 흐림 σ 8단계 × 밝기 배율 4단계 × 잡음 2단계.", "",
           report.md_table(s), "",
           "* spearman: σ 와의 순위 상관 (−1 이 이상적), auc: 선명(σ≤0.5)/흐림(σ≥2) 분리도",
           "* brightness_cv: 밝기만 바꿨을 때 점수 변동계수 (작을수록 조명에 둔감)",
           "* noise_shift: 흐린 영상에 잡음을 더했을 때 '선명' 쪽으로 착각한 정도 (0 이 이상적)",
           "* threshold_acc: 장면 0 에서 고른 임계값을 다른 장면에 썼을 때 정확도", "",
           "![](blur_curves.png)", "", "![](blur_brightness.png)", ""]


def run_dtw(args, out: Path, md: list[str]):
    trials = 6 if args.quick else 20
    df = judge.run_dtw_distribution(trials=trials, seed=args.seed)
    summ = judge.summarize_dtw(df)
    win = judge.dtw_window_sweep(trials=10 if args.quick else 30)
    report.save_csv(df, out, "dtw_scores.csv")
    report.save_csv(summ, out, "dtw_summary.csv")
    report.save_csv(win, out, "dtw_window.csv")
    report.plot_dtw(df, out)
    md += ["## 4. DTW 단어 점수 분포", "",
           f"data/words.json 단어마다 잡음 세기별 {trials}회씩, 맞게 발음한 시퀀스와 "
           "같은 언어의 다른 단어를 발음한 시퀀스를 만들어 `score_word` 로 채점했다. "
           "말 빠르기는 소리마다 4~14 프레임 유지로 무작위.", "",
           report.md_table(summ), "",
           "* true_pass_rate: 맞게 발음했을 때 통과율, false_pass_rate: 틀렸는데 통과한 비율", "",
           "Sakoe-Chiba 창 크기별 (창 없음 대비 점수 차이와 계산 시간):", "",
           report.md_table(win), "", "![](dtw_distribution.png)", ""]


def run_hysteresis(args, out: Path, md: list[str]):
    runs = 2 if args.quick else 5
    df = judge.run_hysteresis_benchmark(runs=runs, n_frames=300 if args.quick else 600, seed=args.seed)
    summ = judge.summarize_hysteresis(df)
    report.save_csv(df, out, "hysteresis_raw.csv")
    report.save_csv(summ, out, "hysteresis_summary.csv")
    report.plot_hysteresis(df, out)
    md += ["## 5. 70/60 히스테리시스 판정 안정성", "",
           "`SoundJudge` 에 평균 50~90점, AR(1) 잡음(표준편차 4, 8)을 가진 점수열을 넣고 "
           "searching ↔ holding 전환 횟수를 셌다.", "",
           report.md_table(summ), "",
           "* flips_per_100_near: 평균 점수 60~74 구간의 100 프레임당 전환 수 (작을수록 안정)",
           "* holding_when_good / bad: 평균 ≥80 / ≤55 일 때 holding 비율 (1 / 0 이 이상적)",
           "* frames_to_enter_good: 평균 ≥80 일 때 처음 holding 에 들어가기까지 프레임 수 (반응 지연)", "",
           "![](hysteresis_flips.png)", "", "![](hysteresis_trace.png)", ""]


def _app_lighting() -> str:
    """앱 설정(configs/default.yaml)의 조명 보정 방법."""
    import yaml
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8")) or {}
    return (cfg.get("preprocess") or {}).get("method", "none")


def result_dir(out: Path, name: str, args) -> Path:
    """실험별 하위 폴더. 지연은 입력·방식마다 따로 (camera:0, fast → latency/camera0_fast)."""
    if name != "latency":
        return out / name
    src = args.source
    slug = src.replace(":", "") if src.startswith("camera:") or src == "synthetic" else Path(src).stem
    return out / "latency" / f"{slug}_{getattr(args, 'mode', 'fast')}"


def _relink(lines: list[str], prefix: str) -> list[str]:
    """하위 폴더 기준 그림 링크 ![](x.png) 를 상위 폴더 기준 ![](prefix/x.png) 로."""
    return [ln.replace("![](", f"![]({prefix}/") for ln in lines]


RUNNERS = {"latency": run_latency, "lighting": run_lighting, "blur": run_blur,
           "dtw": run_dtw, "hysteresis": run_hysteresis}


def main(argv=None) -> Path:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report.setup_style()
    np.random.seed(args.seed)

    md = ["# 마우스링고 벤치마크 결과", "",
          f"* 실행 시각: {datetime.now():%Y-%m-%d %H:%M}",
          f"* 환경: Python {platform.python_version()}, OpenCV {cv2.__version__}, "
          f"{platform.system()} {platform.release()}, {platform.processor() or platform.machine()}",
          f"* 명령: `python scripts/run_benchmark.py {' '.join(argv if argv is not None else sys.argv[1:])}`",
          ""]
    header = list(md)
    for name in args.only or EXPERIMENTS:
        t0 = time.perf_counter()
        print(f"[{name}] 실행 중...", flush=True)
        sub = result_dir(out, name, args)
        sub.mkdir(parents=True, exist_ok=True)
        part: list[str] = []
        RUNNERS[name](args, sub, part)
        (sub / "summary.md").write_text("\n".join(header + part), encoding="utf-8")
        md += _relink(part, sub.relative_to(out).as_posix())
        print(f"[{name}] 완료 ({time.perf_counter() - t0:.1f}s) → {sub}", flush=True)

    if not args.only:  # 전체를 돌렸을 때만 모든 실험 요약을 위에 둔다
        (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"결과: {out}")
    return out


if __name__ == "__main__":
    main()
