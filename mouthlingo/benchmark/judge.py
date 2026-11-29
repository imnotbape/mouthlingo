"""판정 실험: DTW 단어 점수 분포와 70/60 히스테리시스 안정성.

1. DTW 점수 분포
   data/words.json 의 단어마다 합성 사용자 시퀀스를 만든다.
   * 정답 시도: 그 단어의 viseme 를 말 빠르기를 바꿔 가며 발음 (잡음 세기 여러 단계)
   * 오답 시도: 같은 언어의 다른 단어를 발음한 시퀀스로 이 단어를 채점
   score_word 점수의 분포, 70점 통과율, 정답·오답 분리도(AUC)를 낸다.
   Sakoe-Chiba 창 크기별 계산 시간과 점수 차이도 함께 잰다.

2. 히스테리시스 안정성
   decision.SoundJudge 를 그대로 쓰고, 원하는 점수가 나오도록 만든 특징을 넣는다
   (synth.features_for_score). 판정 설정 네 가지를 비교한다.
       단일 임계 70     : enter=exit=70, EMA 없음
       EMA 만           : enter=exit=70, EMA α=0.4
       히스테리시스     : enter=70, exit=60, EMA 없음
       히스테리시스+EMA : enter=70, exit=60, α=0.4  (앱 기본값)
   지표: 100 프레임당 상태 전환(깜빡임) 횟수, holding 비율, 진입까지 걸린 프레임.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from mouthlingo.vision.decision import (
    PASS_SCORE,
    SoundJudge,
    SoundTarget,
    load_targets,
    load_words,
    score_word,
)

from . import synth
from .blur import roc_auc


# ---------------------------------------------------------------------------
# 1. DTW 점수 분포
# ---------------------------------------------------------------------------
def run_dtw_distribution(
    trials: int = 20,
    noises=(0.2, 0.5, 0.8),
    seed: int = 0,
    targets: dict[str, SoundTarget] | None = None,
    words: dict[str, dict] | None = None,
) -> pd.DataFrame:
    targets = targets or load_targets()
    words = words or load_words()
    rng = np.random.default_rng(seed)
    by_lang: dict[str, list[str]] = {}
    for wid in words:
        by_lang.setdefault(wid.split(":")[0], []).append(wid)

    rows = []
    for wid, w in words.items():
        lang = wid.split(":")[0]
        others = [o for o in by_lang[lang] if o != wid and words[o]["visemes"] != w["visemes"]]
        for nz in noises:
            for k in range(trials):
                cases = [("correct", w["visemes"])]
                if others:
                    cases.append(("wrong", words[others[k % len(others)]]["visemes"]))
                for kind, spoken in cases:
                    seq = synth.simulate_attempt(spoken, targets, rng, noise=nz)
                    t0 = time.perf_counter()
                    res = score_word(seq, w["visemes"], targets, key=w.get("key"), word=wid)
                    ms = (time.perf_counter() - t0) * 1000
                    rows.append({"word": wid, "lang": lang, "kind": kind, "noise": nz,
                                 "trial": k, "frames": len(seq), "score": res.score,
                                 "grade": res.grade, "key_ok": res.key_ok,
                                 "passed": res.passed, "time_ms": ms})
    return pd.DataFrame(rows)


def summarize_dtw(df: pd.DataFrame) -> pd.DataFrame:
    """잡음 세기별 정답/오답 점수 통계와 통과율, 분리도."""
    rows = []
    for nz, d in df.groupby("noise"):
        c = d[d.kind == "correct"]
        wr = d[d.kind == "wrong"]
        rows.append({
            "noise": nz,
            "correct_mean": c.score.mean(), "correct_std": c.score.std(),
            "correct_p10": c.score.quantile(0.1),
            "wrong_mean": wr.score.mean(), "wrong_std": wr.score.std(),
            "wrong_p90": wr.score.quantile(0.9),
            "true_pass_rate": c.passed.mean(),      # 맞게 발음했을 때 통과한 비율
            "false_pass_rate": wr.passed.mean(),    # 틀리게 발음했는데 통과한 비율
            "auc": roc_auc(c.score.to_numpy(), wr.score.to_numpy()),
            "time_ms": d.time_ms.mean(),
        })
    return pd.DataFrame(rows)


def dtw_window_sweep(
    windows=(None, 8, 4, 2), trials: int = 30, seed: int = 1, noise: float = 0.4
) -> pd.DataFrame:
    """창 크기별 계산 시간과, 창 없음(None) 대비 점수 차이."""
    targets, words = load_targets(), load_words()
    rng = np.random.default_rng(seed)
    wids = list(words)
    rows = []
    for k in range(trials):
        wid = wids[k % len(wids)]
        w = words[wid]
        seq = synth.simulate_attempt(w["visemes"], targets, rng, noise=noise)
        base = None
        for win in windows:
            t0 = time.perf_counter()
            try:
                s = score_word(seq, w["visemes"], targets, key=w.get("key"), window=win).score
                ok = True
            except ValueError:  # 창이 너무 좁아 경로 없음
                s, ok = float("nan"), False
            ms = (time.perf_counter() - t0) * 1000
            if win is None:
                base = s
            rows.append({"window": "없음" if win is None else str(win), "trial": k,
                         "frames": len(seq), "score": s, "abs_diff": abs(s - base) if ok else np.nan,
                         "feasible": ok, "time_ms": ms})
    df = pd.DataFrame(rows)
    return df.groupby("window", sort=False).agg(
        time_ms=("time_ms", "mean"), mean_abs_diff=("abs_diff", "mean"),
        max_abs_diff=("abs_diff", "max"), feasible_rate=("feasible", "mean"),
        frames=("frames", "mean"),
    ).reset_index()


# ---------------------------------------------------------------------------
# 2. 히스테리시스 안정성
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class JudgeConfig:
    name: str
    enter: float
    exit: float
    alpha: float


JUDGE_CONFIGS = (
    JudgeConfig("단일 임계 70", PASS_SCORE, PASS_SCORE, 1.0),
    JudgeConfig("EMA 만", PASS_SCORE, PASS_SCORE, 0.4),
    JudgeConfig("히스테리시스 70/60", PASS_SCORE, 60.0, 1.0),
    JudgeConfig("히스테리시스+EMA (앱 기본)", PASS_SCORE, 60.0, 0.4),
)


def _demo_target() -> SoundTarget:
    """판정 실험은 핵심 차원 검사를 빼고 점수만 보도록 key 없는 목표를 쓴다."""
    t = load_targets()["ko:a"]
    return SoundTarget(t.sound_id, t.label, t.mean, t.tol, key=(), note=t.note)


def run_judge(scores: np.ndarray, cfg: JudgeConfig, target: SoundTarget | None = None):
    """점수열을 SoundJudge 에 넣고 (상태열, EMA 점수열) 을 돌려준다.

    hold_frames 를 아주 크게 두어 passed 로 고정되지 않게 하고, searching ↔ holding 만 본다.
    """
    target = target or _demo_target()
    judge = SoundJudge(target, enter=cfg.enter, exit=cfg.exit, hold_frames=10**9, alpha=cfg.alpha)
    states, smooth = [], []
    for s in scores:
        st = judge.update(synth.features_for_score(target, s))
        states.append(st.state == "holding")
        smooth.append(st.score)
    return np.array(states, bool), np.array(smooth)


def flips_per_100(states: np.ndarray) -> float:
    if len(states) < 2:
        return 0.0
    return float(np.count_nonzero(states[1:] != states[:-1]) * 100.0 / (len(states) - 1))


def run_hysteresis_benchmark(
    levels=tuple(range(50, 91, 2)),
    noise_sds=(4.0, 8.0),
    n_frames: int = 600,
    runs: int = 5,
    seed: int = 0,
    configs=JUDGE_CONFIGS,
) -> pd.DataFrame:
    """평균 점수(level) × 잡음 × 설정 마다 깜빡임 · holding 비율 · 진입 지연.

    점수열 앞에 lead_in 프레임 동안 40점(입모양을 아직 안 만든 상태)을 두고,
    그 뒤 level 로 바뀐 시점부터 지표를 잰다. 진입 지연은 바뀐 시점부터 첫 holding 까지 프레임 수.
    """
    target = _demo_target()
    rows = []
    lead_in = 30
    for nz in noise_sds:
        for lv in levels:
            for r in range(runs):
                rng = np.random.default_rng(seed + 1000 * r + int(lv) + int(nz * 100))
                scores = np.concatenate([synth.score_stream(lead_in, 40.0, nz, rng),
                                         synth.score_stream(n_frames, lv, nz, rng)])
                for cfg in configs:
                    states, _ = run_judge(scores, cfg, target)
                    states = states[lead_in:]
                    first = int(np.argmax(states)) if states.any() else np.nan
                    rows.append({"config": cfg.name, "level": lv, "noise_sd": nz, "run": r,
                                 "flips_per_100": flips_per_100(states),
                                 "holding_ratio": float(states.mean()),
                                 "frames_to_enter": first})
    return pd.DataFrame(rows)


def summarize_hysteresis(df: pd.DataFrame, band: tuple[float, float] = (60.0, 74.0)) -> pd.DataFrame:
    """경계 근처(점수 평균 60~74) 깜빡임과, 확실한 성공(≥80)·실패(≤55) 상황의 판정."""
    rows = []
    for (cfg, nz), d in df.groupby(["config", "noise_sd"], sort=False):
        near = d[(d.level >= band[0]) & (d.level <= band[1])]
        good = d[d.level >= 80]
        bad = d[d.level <= 55]
        rows.append({
            "config": cfg, "noise_sd": nz,
            "flips_per_100_near": near.flips_per_100.mean(),
            "flips_per_100_max": d.groupby("level").flips_per_100.mean().max(),
            "holding_when_good": good.holding_ratio.mean(),
            "holding_when_bad": bad.holding_ratio.mean(),
            "frames_to_enter_good": good.frames_to_enter.mean(),
        })
    return pd.DataFrame(rows)


def example_trace(level: float = 68.0, noise_sd: float = 8.0, n: int = 200, seed: int = 3):
    """그림용 점수 궤적 하나: (raw 점수, {설정 이름: (holding 상태열, EMA 점수열)})."""
    scores = synth.score_stream(n, level, noise_sd, np.random.default_rng(seed))
    return scores, {cfg.name: run_judge(scores, cfg) for cfg in JUDGE_CONFIGS}
