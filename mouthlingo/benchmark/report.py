"""결과 저장: CSV, matplotlib 그림(PNG), 보고서용 요약 표(summary.md)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import blur, judge, latency, lighting  # noqa: E402

# 범주 색 (고정 순서, 색각이상 검증된 팔레트 앞쪽 슬롯)
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GRAY = "#8a8984"
INK, INK2 = "#0b0b0b", "#52514e"

LIGHT_COLORS = {"none": GRAY, "global": C2, "clahe": C1}
BLUR_COLORS = {"fft": C1, "laplacian": C2}
JUDGE_COLORS = dict(zip([c.name for c in judge.JUDGE_CONFIGS], [C2, C4, C3, C1]))
STAGE_COLORS = {"capture": GRAY, "preprocess": C1, "landmark": C2, "scoring": C3}


def setup_style() -> None:
    """한글 글꼴과 차분한 축 스타일."""
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"):
        if cand in names:
            plt.rcParams["font.family"] = cand
            break
    plt.rcParams.update({
        "axes.unicode_minus": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#b5b4ae", "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.8,
        "axes.titleweight": "bold", "axes.titlesize": 12, "font.size": 10,
        "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
        "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def _save(fig, out: Path, name: str) -> Path:
    p = out / name
    fig.savefig(p)
    plt.close(fig)
    return p


def save_csv(df: pd.DataFrame, out: Path, name: str) -> Path:
    p = out / name
    df.to_csv(p, index=False, encoding="utf-8-sig")  # 엑셀에서 한글이 깨지지 않게 BOM
    return p


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3g}") -> str:
    """pandas 의 tabulate 의존 없이 마크다운 표 만들기."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 그림
# ---------------------------------------------------------------------------
def plot_latency(df: pd.DataFrame, summary: pd.DataFrame, out: Path) -> list[Path]:
    paths = []
    groups = list(df.groupby(["source", "width", "height"], sort=False))
    fig, ax = plt.subplots(figsize=(7, 1.1 + 0.7 * len(groups)))
    labels = []
    xmax = max(d["total"].mean() + (0 if d["capture"].isna().all() else d["capture"].mean())
               for _, d in groups)
    for k, ((src, w, h), d) in enumerate(groups):
        left = 0.0
        for st in ("capture",) + latency.STAGES:
            m = d[st].mean()
            if np.isnan(m) or m <= 0:
                continue
            ax.barh(k, m, left=left, color=STAGE_COLORS[st], edgecolor="white", linewidth=2,
                    height=0.55, label=latency.STAGE_LABELS[st] if k == 0 else None)
            if m > 0.07 * xmax:
                ax.text(left + m / 2, k, f"{m:.1f}", ha="center", va="center", color="white",
                        fontsize=9, fontweight="bold")
            left += m
        ax.text(left, k, f"  {left:.1f} ms · {1000 / d['total'].mean():.0f} FPS", va="center",
                color=INK2, fontsize=9)
        labels.append(f"{src}\n{w}x{h}")
    ax.set_yticks(range(len(groups)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("프레임당 평균 지연 (ms)")
    ax.set_title("단계별 처리 지연", pad=26, loc="left")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, xmax * 1.35)
    ax.legend(loc="lower left", ncol=4, fontsize=8, bbox_to_anchor=(0, 1.0))
    paths.append(_save(fig, out, "latency_stages.png"))

    fig, ax = plt.subplots(figsize=(7, 3.2))
    for k, ((src, w, h), d) in enumerate(groups):
        ax.plot(d["frame"], d["total"], lw=1.2, color=[C1, C2, C3, C4][k % 4],
                label=f"{src} {w}x{h}")
    ax.axhline(1000 / 30, color=INK2, lw=1, ls="--")
    ax.text(ax.get_xlim()[1], 1000 / 30, " 30 FPS", va="center", color=INK2, fontsize=8)
    ax.set_xlabel("프레임 번호")
    ax.set_ylabel("처리 시간 (ms)")
    ax.set_title("프레임별 처리 시간")
    ax.set_ylim(bottom=0)
    if len(groups) > 1:
        ax.legend(fontsize=8)
    paths.append(_save(fig, out, "latency_timeline.png"))
    return paths


def plot_lighting(summary: pd.DataFrame, sweep: pd.DataFrame, out: Path) -> list[Path]:
    paths = []
    imgs = lighting.example_images()
    fig, axes = plt.subplots(1, 4, figsize=(13, 2.9))
    for ax, (title, im) in zip(axes, imgs.items()):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle("조명 보정 예시 (오른쪽이 원래 밝기의 30%)", fontweight="bold")
    paths.append(_save(fig, out, "lighting_examples.png"))

    metrics = [("block_std", "블록 밝기 편차 (낮을수록 고름)"),
               ("dark_detail", "그림자 속 경계 복원율 (1 = 원래만큼)"),
               ("noise_gain", "평평한 영역 잡음 증폭 (배)"),
               ("entropy", "엔트로피 (bit)")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.3))
    for ax, (col, title) in zip(axes, metrics):
        for m in lighting.METHODS:
            d = summary[summary.method == m]
            ax.plot(d["strength"], d[col], marker="o", color=LIGHT_COLORS[m],
                    label=lighting.METHOD_LABELS[m])
        if col == "dark_detail":
            ax.axhline(1.0, color=INK2, lw=1, ls="--")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("조명 불균일 세기")
    axes[0].legend(fontsize=8)
    fig.suptitle("조명 불균일 세기에 따른 보정 방법 비교", fontweight="bold")
    fig.tight_layout()
    paths.append(_save(fig, out, "lighting_metrics.png"))

    fig, ax1 = plt.subplots(1, 2, figsize=(9, 3.2))
    ax1[0].plot(sweep["clip_limit"], sweep["block_std"], marker="o", color=C1)
    ax1[0].set_title("균일도 (블록 밝기 편차)", fontsize=10)
    ax1[1].plot(sweep["clip_limit"], sweep["noise_gain"], marker="o", color=C1)
    ax1[1].set_title("잡음 증폭 (배)", fontsize=10)
    for a in ax1:
        a.set_xlabel("CLAHE clipLimit")
    fig.suptitle("CLAHE clipLimit 조정 (조명 세기 0.7)", fontweight="bold")
    fig.tight_layout()
    paths.append(_save(fig, out, "lighting_clahe_clip.png"))
    return paths


def plot_blur(df: pd.DataFrame, curves: pd.DataFrame, out: Path) -> list[Path]:
    paths = []
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for m in blur.METHODS:
        d = curves[curves.method == m]
        ax.plot(d["sigma"], d["norm_mean"], marker="o", color=BLUR_COLORS[m],
                label=blur.METHOD_LABELS[m])
        ax.fill_between(d["sigma"], d["norm_mean"] - d["norm_std"], d["norm_mean"] + d["norm_std"],
                        color=BLUR_COLORS[m], alpha=0.12, lw=0)
    ax.set_xlabel("가우시안 흐림 σ (px)")
    ax.set_ylabel("선명한 영상 대비 점수 (σ=0 → 1)")
    ax.set_title("흐림 정도에 따른 점수 감소")
    ax.set_ylim(bottom=0)
    ax.legend()
    paths.append(_save(fig, out, "blur_curves.png"))

    # 밝기 민감도: 같은 영상, 밝기만 바꿨을 때 (sigma=0, 1, 3)
    d = df[(df.noise == 0) & (df.sigma.isin([0.0, 1.0, 3.0]))]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True)
    for ax, m in zip(axes, blur.METHODS):
        g = d[d.method == m].groupby(["sigma", "gain"])["score"].mean().reset_index()
        for k, (sg, gg) in enumerate(g.groupby("sigma")):
            base = gg[gg.gain == 1.0]["score"].iloc[0]
            ax.plot(gg["gain"], gg["score"] / base, marker="o", color=[C1, C3, C4][k],
                    label=f"σ={sg:g}")
        ax.axhline(1.0, color=INK2, lw=1, ls="--")
        ax.set_title(f"{blur.METHOD_LABELS[m]}", fontsize=10)
        ax.set_xlabel("밝기 배율")
        ax.set_ylabel("밝기 1.0 대비 점수")
        ax.legend(fontsize=8)
    fig.suptitle("밝기만 바꿨을 때 흐림 점수 변화 (1 이면 밝기에 둔감)", fontweight="bold")
    fig.tight_layout()
    paths.append(_save(fig, out, "blur_brightness.png"))
    return paths


def plot_dtw(df: pd.DataFrame, out: Path) -> list[Path]:
    paths = []
    noises = sorted(df.noise.unique())
    fig, axes = plt.subplots(1, len(noises), figsize=(4.2 * len(noises), 3.3), sharey=True)
    axes = np.atleast_1d(axes)
    bins = np.linspace(0, 100, 26)
    for ax, nz in zip(axes, noises):
        d = df[df.noise == nz]
        ax.hist(d[d.kind == "correct"].score, bins=bins, color=C1, alpha=0.75,
                label="맞게 발음", edgecolor="white", linewidth=1)
        ax.hist(d[d.kind == "wrong"].score, bins=bins, color=C2, alpha=0.75,
                label="다른 단어 발음", edgecolor="white", linewidth=1)
        ax.axvline(judge.PASS_SCORE, color=INK, lw=1, ls="--")
        ax.text(judge.PASS_SCORE, ax.get_ylim()[1] * 0.95, " 통과선 70", fontsize=8, color=INK2)
        ax.set_title(f"잡음 {nz:g} × 허용오차", fontsize=10)
        ax.set_xlabel("DTW 단어 점수")
    axes[0].set_ylabel("시도 수")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("DTW 단어 점수 분포", fontweight="bold")
    fig.tight_layout()
    paths.append(_save(fig, out, "dtw_distribution.png"))
    return paths


def plot_hysteresis(df: pd.DataFrame, out: Path) -> list[Path]:
    paths = []
    noises = sorted(df.noise_sd.unique())
    fig, axes = plt.subplots(1, len(noises), figsize=(5.5 * len(noises), 3.5), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, nz in zip(axes, noises):
        d = df[df.noise_sd == nz].groupby(["config", "level"], sort=False).flips_per_100.mean().reset_index()
        for cfg in judge.JUDGE_CONFIGS:
            g = d[d.config == cfg.name]
            ax.plot(g["level"], g["flips_per_100"], marker="o", markersize=4,
                    color=JUDGE_COLORS[cfg.name], label=cfg.name)
        ax.axvspan(60, 70, color="#e6e5e0", alpha=0.6, lw=0)
        ax.set_title(f"점수 잡음 표준편차 {nz:g}", fontsize=10)
        ax.set_xlabel("실제 평균 점수")
    axes[0].set_ylabel("100 프레임당 상태 전환 수")
    axes[0].legend(fontsize=8)
    fig.suptitle("판정 깜빡임: 단일 임계값 vs 70/60 히스테리시스", fontweight="bold")
    fig.tight_layout()
    paths.append(_save(fig, out, "hysteresis_flips.png"))

    scores, traces = judge.example_trace()
    fig, axes = plt.subplots(len(traces), 1, figsize=(9, 1.5 * len(traces) + 0.8), sharex=True)
    x = np.arange(len(scores))
    for ax, (name, (states, smooth)) in zip(axes, traces.items()):
        ax.fill_between(x, 0, 100, where=states, color=JUDGE_COLORS[name], alpha=0.18, lw=0,
                        step="mid")
        ax.plot(x, scores, color=GRAY, lw=1, label="프레임 점수")
        ax.plot(x, smooth, color=JUDGE_COLORS[name], lw=1.8, label="판정에 쓰는 점수")
        ax.axhline(70, color=INK, lw=0.8, ls="--")
        ax.axhline(60, color=INK2, lw=0.8, ls=":")
        ax.set_ylim(35, 100)
        ax.set_ylabel("점수")
        ax.set_title(f"{name}  · 전환 {judge.flips_per_100(states):.1f}회/100프레임", fontsize=9,
                     loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].legend(fontsize=8, ncol=2, loc="upper right")
    axes[-1].set_xlabel("프레임 (색 칠한 구간 = holding 상태)")
    fig.suptitle("경계 근처(평균 68점) 점수 궤적과 판정 상태", fontweight="bold")
    fig.tight_layout()
    paths.append(_save(fig, out, "hysteresis_trace.png"))
    return paths
