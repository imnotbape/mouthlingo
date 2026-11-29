"""조명 보정 비교: 보정 없음 · 전역 히스토그램 평활화 · CLAHE.

합성 장면에 한쪽이 어두운 조명을 입히고, 세 방법으로 보정한 뒤 아래 지표를 잰다.

    mean, std        : 밝기 평균·표준편차 (대비)
    entropy          : 밝기 히스토그램 엔트로피 (bit). 클수록 계조를 넓게 씀
    block_std        : 8×8 블록 평균 밝기의 표준편차. 작을수록 조명이 고르게 펴짐
    lr_ratio         : 어두운 오른쪽 절반 평균 / 밝은 왼쪽 절반 평균. 1 에 가까울수록 좋음
    edge_corr        : 보정 영상과 정답(조명 왜곡 전) 영상의 Sobel 경계 크기 상관계수.
                       어두운 곳의 경계를 얼마나 되살렸는지
    dark_detail      : 어두운 오른쪽 1/4 의 평균 경계 세기 / 정답 영상 같은 영역의 값.
                       1 이면 그림자 속 경계 대비를 원래만큼 되살린 것 (보정 없음은 조명 배율만큼 작음)
    noise_gain       : 평평한 영역의 고주파 잡음 표준편차 / 입력의 값. 1 보다 크면 잡음 증폭
    time_ms          : 1 장 처리 시간
"""
from __future__ import annotations

import time

import cv2
import numpy as np
import pandas as pd

from mouthlingo.vision import preprocess

from . import synth

METHODS = ("none", "global", "clahe")
METHOD_LABELS = {"none": "보정 없음", "global": "전역 평활화", "clahe": "CLAHE"}


def entropy(gray: np.ndarray) -> float:
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def block_std(gray: np.ndarray, blocks: int = 8) -> float:
    h, w = gray.shape
    small = cv2.resize(gray.astype(np.float32), (blocks, blocks), interpolation=cv2.INTER_AREA)
    return float(small.std())


def lr_ratio(gray: np.ndarray) -> float:
    w = gray.shape[1]
    left = float(gray[:, : w // 2].mean())
    right = float(gray[:, w // 2:].mean())
    return right / max(left, 1e-6)


def edge_magnitude(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def edge_corr(gray: np.ndarray, reference: np.ndarray) -> float:
    a = edge_magnitude(gray).ravel()
    b = edge_magnitude(reference).ravel()
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def dark_detail(gray: np.ndarray, reference: np.ndarray) -> float:
    """오른쪽(어두운) 1/4 의 평균 경계 세기를 정답 영상 같은 영역과 비교한 비율."""
    q = gray.shape[1] // 4
    e = edge_magnitude(gray)[:, -q:].mean()
    r = edge_magnitude(reference)[:, -q:].mean()
    return float(e / max(r, 1e-6))


def flat_noise(gray: np.ndarray, mask: np.ndarray) -> float:
    """평평한 영역에서 (영상 - 가우시안 흐림) 의 표준편차 = 고주파 잡음 세기."""
    g = gray.astype(np.float32)
    hp = g - cv2.GaussianBlur(g, (0, 0), 2.0)
    # 마스크 경계 효과를 피하려고 안쪽으로 줄인다
    inner = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    return float(hp[inner].std())


def lighting_metrics(
    corrected: np.ndarray, reference: np.ndarray, flat_mask: np.ndarray, input_noise: float
) -> dict[str, float]:
    g = preprocess.to_gray(corrected)
    stats = preprocess.brightness_stats(g)
    noise = flat_noise(g, flat_mask)
    return {
        "mean": stats["mean"],
        "std": stats["std"],
        "entropy": entropy(g),
        "block_std": block_std(g),
        "lr_ratio": lr_ratio(g),
        "edge_corr": edge_corr(g, reference),
        "dark_detail": dark_detail(g, reference),
        "noise_gain": noise / max(input_noise, 1e-6),
    }


def run_lighting_benchmark(
    strengths=(0.0, 0.3, 0.5, 0.7, 0.85),
    seeds=(0, 1, 2),
    size: tuple[int, int] = (360, 480),
    noise_sigma: float = 3.0,
    clip_limit: float = preprocess.DEFAULT_CLAHE_CLIP,
    repeats: int = 5,
) -> pd.DataFrame:
    """조명 세기 × 장면 × 방법마다 지표 한 행. 컬러(BGR) 경로로 실제 파이프라인과 같게 처리."""
    rows = []
    h, w = size
    for seed in seeds:
        ref, flat = synth.textured_scene(h, w, seed)
        for s in strengths:
            dark = synth.apply_illumination(ref, s, noise_sigma, seed)
            dark_bgr = synth.to_bgr(dark)
            in_noise = flat_noise(dark, flat)
            for m in METHODS:
                t0 = time.perf_counter()
                for _ in range(repeats):
                    out = preprocess.correct_lighting(dark_bgr, method=m, clip_limit=clip_limit)
                ms = (time.perf_counter() - t0) * 1000 / repeats
                row = {"seed": seed, "strength": s, "method": m}
                row.update(lighting_metrics(out, ref, flat, in_noise))
                row["time_ms"] = ms
                rows.append(row)
    return pd.DataFrame(rows)


def summarize_lighting(df: pd.DataFrame) -> pd.DataFrame:
    """조명 세기·방법별 평균."""
    cols = ["mean", "std", "entropy", "block_std", "lr_ratio", "edge_corr", "dark_detail",
            "noise_gain", "time_ms"]
    out = df.groupby(["strength", "method"], sort=False)[cols].mean().reset_index()
    return out


def clip_limit_sweep(
    clips=(1.0, 2.0, 3.0, 4.0, 6.0), strength: float = 0.7, seeds=(0, 1, 2),
    size: tuple[int, int] = (360, 480), noise_sigma: float = 3.0,
) -> pd.DataFrame:
    """CLAHE clipLimit 에 따른 균일도 · 경계 복원 · 잡음 증폭 균형."""
    rows = []
    h, w = size
    for seed in seeds:
        ref, flat = synth.textured_scene(h, w, seed)
        dark = synth.apply_illumination(ref, strength, noise_sigma, seed)
        in_noise = flat_noise(dark, flat)
        for c in clips:
            out = preprocess.apply_clahe(dark, clip_limit=c)
            row = {"seed": seed, "clip_limit": c}
            row.update(lighting_metrics(out, ref, flat, in_noise))
            rows.append(row)
    return pd.DataFrame(rows).groupby("clip_limit").mean(numeric_only=True).drop(columns="seed").reset_index()


def example_images(strength: float = 0.7, seed: int = 0, size=(360, 480), noise_sigma: float = 3.0):
    """보고서 그림용 (정답, 입력, 전역, CLAHE) 흑백 영상."""
    ref, _ = synth.textured_scene(*size, seed)
    dark = synth.apply_illumination(ref, strength, noise_sigma, seed)
    return {
        "정답 (조명 왜곡 전)": ref,
        "입력 (한쪽 어두움)": dark,
        "전역 평활화": preprocess.apply_global_equalize(dark),
        "CLAHE": preprocess.apply_clahe(dark),
    }
