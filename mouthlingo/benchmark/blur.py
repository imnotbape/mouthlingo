"""흐림 점수 비교: FFT 고주파 에너지 비율 vs Laplacian 분산.

합성 장면에 가우시안 흐림(sigma)을 단계별로 주고, 밝기 배율과 잡음을 바꿔 가며 두 점수를 잰다.

요약 지표 (방법별)
    spearman      : 흐림 sigma 와 점수의 스피어만 순위 상관. -1 에 가까울수록 흐림을 순서대로 잘 구분
    auc           : 선명(sigma ≤ 0.5) 과 흐림(sigma ≥ 2) 을 점수 하나로 가르는 ROC AUC (1 이 완벽)
    brightness_cv : 같은 장면·흐림에서 밝기만 바꿨을 때 점수의 변동계수 평균. 작을수록 조명에 둔감
    noise_shift   : 흐린 영상(sigma=2)에 잡음 σ=5 를 더했을 때 점수가 선명 쪽으로 이동한 비율
    threshold_acc : 장면 0 에서 정한 임계값을 다른 장면에 그대로 썼을 때 선명/흐림 판정 정확도
    time_ms       : 1 장 계산 시간
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from mouthlingo.vision import preprocess

from . import synth

METHODS = ("fft", "laplacian")
METHOD_LABELS = {"fft": "FFT 고주파 비율", "laplacian": "Laplacian 분산"}
SHARP_MAX_SIGMA = 0.5
BLURRY_MIN_SIGMA = 2.0


def score(gray: np.ndarray, method: str) -> float:
    if method == "fft":
        return preprocess.blur_score(gray)
    if method == "laplacian":
        return preprocess.laplacian_variance(gray)
    raise ValueError(method)


def run_blur_benchmark(
    sigmas=(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0),
    gains=(0.5, 0.75, 1.0, 1.25),
    noises=(0.0, 5.0),
    seeds=(0, 1, 2, 3),
    size: tuple[int, int] = (240, 320),
    repeats: int = 3,
) -> pd.DataFrame:
    rows = []
    h, w = size
    for seed in seeds:
        base, _ = synth.textured_scene(h, w, seed)
        for sigma in sigmas:
            blurred = synth.gaussian_blur(base, sigma)
            for gain in gains:
                lit = synth.scale_brightness(blurred, gain)
                for nz in noises:
                    img = synth.add_noise(lit, nz, seed)
                    for m in METHODS:
                        t0 = time.perf_counter()
                        for _ in range(repeats):
                            v = score(img, m)
                        ms = (time.perf_counter() - t0) * 1000 / repeats
                        rows.append({"seed": seed, "sigma": sigma, "gain": gain, "noise": nz,
                                     "method": m, "score": v, "time_ms": ms})
    return pd.DataFrame(rows)


def roc_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney U 로 계산한 AUC. pos 가 neg 보다 클 확률 (동점은 0.5)."""
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def best_threshold(sharp: np.ndarray, blurry: np.ndarray) -> float:
    """선명 ≥ t, 흐림 < t 정확도가 가장 높은 t."""
    cand = np.unique(np.concatenate([sharp, blurry]))
    best, best_acc = cand[0], -1.0
    n = len(sharp) + len(blurry)
    for t in cand:
        acc = ((sharp >= t).sum() + (blurry < t).sum()) / n
        if acc > best_acc:
            best, best_acc = t, acc
    return float(best)


def summarize_blur(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in METHODS:
        d = df[df.method == m]
        clean = d[d.noise == 0]
        rho = clean["sigma"].rank().corr(clean["score"].rank())

        base = clean[clean.gain == 1.0]
        sharp = base[base.sigma <= SHARP_MAX_SIGMA]["score"].to_numpy()
        blurry = base[base.sigma >= BLURRY_MIN_SIGMA]["score"].to_numpy()
        auc = roc_auc(sharp, blurry)

        g = clean.groupby(["seed", "sigma"])["score"]
        cv = float((g.std() / g.mean().abs().clip(lower=1e-9)).mean())

        b2 = d[(d.sigma == 2.0) & (d.gain == 1.0)]
        sharp0 = clean[(clean.sigma == 0.0) & (clean.gain == 1.0)].set_index("seed")["score"]
        clean2 = b2[b2.noise == 0].set_index("seed")["score"]
        noisy2 = b2[b2.noise > 0].groupby("seed")["score"].mean()
        # (잡음 영상 - 흐린 영상) / (선명 영상 - 흐린 영상): 0 이면 잡음 영향 없음, 1 이면 선명하다고 착각
        shift = float(((noisy2 - clean2) / (sharp0 - clean2)).mean()) if len(noisy2) else float("nan")

        # 장면 0 에서 정한 임계값을 다른 장면(밝기 변화 포함)에 적용
        s0 = clean[clean.seed == clean.seed.min()]
        t = best_threshold(s0[s0.sigma <= SHARP_MAX_SIGMA]["score"].to_numpy(),
                           s0[s0.sigma >= BLURRY_MIN_SIGMA]["score"].to_numpy())
        rest = clean[clean.seed != clean.seed.min()]
        rs = rest[rest.sigma <= SHARP_MAX_SIGMA]["score"]
        rb = rest[rest.sigma >= BLURRY_MIN_SIGMA]["score"]
        acc = float(((rs >= t).sum() + (rb < t).sum()) / max(len(rs) + len(rb), 1))

        rows.append({"method": m, "spearman": float(rho), "auc": auc, "brightness_cv": cv,
                     "noise_shift": shift, "threshold": t, "threshold_acc": acc,
                     "time_ms": float(d["time_ms"].mean())})
    return pd.DataFrame(rows)


def normalized_curves(df: pd.DataFrame) -> pd.DataFrame:
    """그림용: 잡음 없음·밝기 1.0 에서 sigma 별 평균 점수를 sigma=0 값으로 나눈 곡선."""
    d = df[(df.noise == 0) & (df.gain == 1.0)]
    g = d.groupby(["method", "sigma"])["score"].agg(["mean", "std"]).reset_index()
    base = g[g.sigma == g.sigma.min()].set_index("method")["mean"]
    g["norm_mean"] = g["mean"] / g["method"].map(base)
    g["norm_std"] = g["std"] / g["method"].map(base)
    return g
