"""마우스링고 실험·평가 벤치마크 실행 스크립트.

사용 예 (프로젝트 폴더에서)
    python scripts/run_benchmark.py                    # 전체 실험, 합성 프레임
    python scripts/run_benchmark.py --only latency --source camera:0 --frames 300
    python scripts/run_benchmark.py --only latency --source data/sample.mp4
    python scripts/run_benchmark.py --quick            # 빠른 확인용 (적은 반복)

결과는 results/benchmark/ 에 CSV, PNG, summary.md 로 저장된다.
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
    p.add_argument("--model", default=str(ROOT / "models" / "face_landmarker.task"),
                   help="FaceLandmarker 모델 경로 (없으면 랜드마크 단계 생략)")
    p.add_argument("--no-landmark", action="store_true", help="랜드마크 단계 생략")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quick", action="store_true", help="반복 수를 줄여 빠르게 실행")
    return p.parse_args(argv)


def _frames_for(source: str, n: int, size):
    if source == "synthetic":
        return latency.synthetic_frames(n, size), f"synthetic"
    if source.startswith("camera:"):
        return latency.CameraFrames(int(source.split(":", 1)[1])).frames(n), source
    path = Path(source)
    if path.is_dir():
        return latency.image_frames(path, n), path.name
    return latency.video_frames(path, n), path.name


def run_latency(args, out: Path, md: list[str]):
    lm = None if args.no_landmark else latency.load_landmarker(args.model)
    dfs = []
    sizes = [(720, 1280), (360, 640)] if args.source == "synthetic" else [None]
    for size in sizes:
        frames, name = _frames_for(args.source, args.frames, size or (720, 1280))
        if lm is not None:  # VIDEO 모드 타임스탬프를 새로 시작하려고 해상도마다 새로 만든다
            lm.close()
            lm = latency.load_landmarker(args.model)
        dfs.append(latency.run_latency(frames, lm, source=name))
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
           f"랜드마크 단계: {'MediaPipe FaceLandmarker' if lm is not None else '생략(모델 없음)'}.", "",
           report.md_table(summ.rename(columns={"mean_ms": "mean", "median_ms": "median",
                                                "p95_ms": "p95", "max_ms": "max"})), "",
           "fps 행의 값은 ms 가 아니라 초당 프레임, face_rate 행은 얼굴 검출 비율이다. "
           "합성 프레임에는 얼굴이 없어서 랜드마크 시간은 검출 실패 경로의 시간이며, "
           "채점 단계는 합성 랜드마크로 대신 측정했다. 실제 수치는 `--source camera:0` 으로 다시 잰다.", "",
           "전처리 세부 시간 (pre_* 행, preprocess 에 포함): " + ", ".join(
               f"{r.resolution} 조명 {r.l:.1f} ms · FFT 흐림 {r.f:.1f} ms"
               for r in _pre_breakdown(summ).itertuples()) + ".", "",
           "![](latency_stages.png)", "", "![](latency_timeline.png)", ""]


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
    for name in args.only or EXPERIMENTS:
        t0 = time.perf_counter()
        print(f"[{name}] 실행 중...", flush=True)
        RUNNERS[name](args, out, md)
        print(f"[{name}] 완료 ({time.perf_counter() - t0:.1f}s)", flush=True)

    summary = out / ("summary.md" if not args.only else f"summary_{'_'.join(args.only)}.md")
    summary.write_text("\n".join(md), encoding="utf-8")
    print(f"결과: {out}")
    return out


if __name__ == "__main__":
    main()
