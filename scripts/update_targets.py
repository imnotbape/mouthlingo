"""레슨 영상 요약(extract_video_features.py 결과)으로 data/targets.json 수정안을 만든다.

사용 예
    python scripts/update_targets.py results/video/lesson01_summary.json
    python scripts/update_targets.py results/video/a_summary.json results/video/b_summary.json --prior-frames 60

원본 data/targets.json 은 절대 덮어쓰지 않는다. 수정안은 새 파일
(기본 results/video/targets_proposed.json)에 쓰고 원본과의 diff 를 화면에 보여 준다.
확인한 뒤 마음에 들면 직접 data/targets.json 에 옮긴다.

계산 방법 (소리 · 특징 차원마다)
    1. 여러 요약 파일의 같은 소리는 프레임 수로 가중해 합친다 (합동 평균 · 합동 표준편차).
    2. 측정 허용오차 = max(k × 표준편차, min_tol)
    3. 기존 값과 섞기: w = n / (n + prior_frames)
           새 mean = w × 측정 평균 + (1 - w) × 기존 mean
           새 tol  = w × 측정 허용오차 + (1 - w) × 기존 tol
       prior_frames 가 0 이면 측정값으로 바꾼다. 프레임이 적을수록 기존 값이 유지된다.
    4. 프레임 수가 min_frames 미만인 소리는 건너뛴다.
    targets.json 에 없는 소리는 --add-new 를 줄 때만 새로 넣는다 (key 는 비워 둠).
"""
from __future__ import annotations

import argparse
import copy
import difflib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ("opening", "width", "roundness", "teeth")
DEFAULT_TARGETS = ROOT / "data" / "targets.json"
DEFAULT_OUT = ROOT / "results" / "video" / "targets_proposed.json"


def load_summaries(paths: list[str | Path]) -> dict[str, dict]:
    """요약 JSON 여러 개를 소리별로 합친다. {sound: {n_frames, mean, std}}."""
    acc: dict[str, list[tuple[int, np.ndarray, np.ndarray]]] = {}
    for p in paths:
        doc = json.loads(Path(p).read_text(encoding="utf-8"))
        if tuple(doc.get("features", FEATURES)) != FEATURES:
            raise ValueError(f"{p}: 특징 순서가 다릅니다: {doc.get('features')}")
        for sid, s in doc["sounds"].items():
            acc.setdefault(sid, []).append(
                (int(s["n_frames"]), np.asarray(s["mean"], float), np.asarray(s["std"], float)))

    out = {}
    for sid, parts in acc.items():
        n = np.array([p[0] for p in parts], float)
        means = np.stack([p[1] for p in parts])
        stds = np.stack([p[2] for p in parts])
        total = n.sum()
        if total <= 0:
            continue
        mean = (n[:, None] * means).sum(0) / total
        # 합동 분산 = E[분산] + 평균들의 분산 (모집단 분산 기준)
        var = (n[:, None] * (stds ** 2 + (means - mean) ** 2)).sum(0) / total
        out[sid] = {"n_frames": int(total), "mean": mean, "std": np.sqrt(var)}
    return out


def propose(
    targets_doc: dict,
    summaries: dict[str, dict],
    k: float = 2.0,
    min_tol: float = 0.05,
    prior_frames: float = 30.0,
    min_frames: int = 5,
    add_new: bool = False,
) -> tuple[dict, list[dict]]:
    """수정된 targets 문서와 변경 내역 목록을 반환. 입력 문서는 바꾸지 않는다."""
    if tuple(targets_doc.get("features", FEATURES)) != FEATURES:
        raise ValueError(f"targets 특징 순서가 다릅니다: {targets_doc.get('features')}")
    new = copy.deepcopy(targets_doc)
    sounds = new.setdefault("sounds", {})
    changes = []
    for sid, s in sorted(summaries.items()):
        n = s["n_frames"]
        if n < min_frames:
            changes.append({"sound": sid, "status": "skip", "reason": f"프레임 {n}개 < {min_frames}"})
            continue
        meas_mean = np.asarray(s["mean"], float)
        meas_tol = np.maximum(k * np.asarray(s["std"], float), min_tol)
        if sid in sounds:
            old_mean = np.asarray(sounds[sid]["mean"], float)
            old_tol = np.asarray(sounds[sid]["tol"], float)
            w = n / (n + prior_frames) if prior_frames > 0 else 1.0
            status = "update"
        elif add_new:
            old_mean = old_tol = None
            w = 1.0
            lang = sid.split(":", 1)[0] if ":" in sid else ""
            sounds[sid] = {"lang": lang, "label": sid.split(":", 1)[-1],
                           "mean": [], "tol": [], "key": [], "note": "레슨 영상에서 추가"}
            status = "new"
        else:
            changes.append({"sound": sid, "status": "skip", "reason": "targets.json 에 없음 (--add-new)"})
            continue

        mean = meas_mean if old_mean is None else w * meas_mean + (1 - w) * old_mean
        tol = meas_tol if old_tol is None else w * meas_tol + (1 - w) * old_tol
        sounds[sid]["mean"] = [round(float(v), 3) for v in mean]
        sounds[sid]["tol"] = [round(float(v), 3) for v in np.maximum(tol, min_tol)]
        changes.append({
            "sound": sid, "status": status, "n_frames": n, "weight": round(w, 3),
            "old_mean": None if old_mean is None else old_mean.tolist(),
            "new_mean": sounds[sid]["mean"],
            "old_tol": None if old_tol is None else old_tol.tolist(),
            "new_tol": sounds[sid]["tol"],
        })
    return new, changes


def dumps(doc: dict) -> str:
    return json.dumps(doc, ensure_ascii=False, indent=2) + "\n"


def unified_diff(old_doc: dict, new_doc: dict, old_name: str, new_name: str) -> str:
    return "".join(difflib.unified_diff(
        dumps(old_doc).splitlines(keepends=True), dumps(new_doc).splitlines(keepends=True),
        fromfile=old_name, tofile=new_name))


def format_changes(changes: list[dict]) -> str:
    lines = []
    for c in changes:
        if c["status"] == "skip":
            lines.append(f"  {c['sound']:8s} 건너뜀: {c['reason']}")
            continue
        lines.append(f"  {c['sound']:8s} {c['status']:6s} n={c['n_frames']} w={c['weight']}")
        for i, f in enumerate(FEATURES):
            om = "-" if c["old_mean"] is None else f"{c['old_mean'][i]:.3f}"
            ot = "-" if c["old_tol"] is None else f"{c['old_tol'][i]:.3f}"
            lines.append(f"      {f:9s} mean {om:>6s} → {c['new_mean'][i]:.3f}"
                         f"   tol {ot:>6s} → {c['new_tol'][i]:.3f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="영상 요약으로 targets.json 수정안 만들기 (원본은 그대로)")
    ap.add_argument("summaries", nargs="+", help="*_summary.json 파일들")
    ap.add_argument("--targets", default=str(DEFAULT_TARGETS))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--k", type=float, default=2.0, help="허용오차 = k × 표준편차")
    ap.add_argument("--min-tol", type=float, default=0.05)
    ap.add_argument("--prior-frames", type=float, default=30.0,
                    help="기존 값의 무게(프레임 수 단위). 0 이면 측정값으로 교체")
    ap.add_argument("--min-frames", type=int, default=5)
    ap.add_argument("--add-new", action="store_true", help="targets.json 에 없는 소리도 추가")
    args = ap.parse_args(argv)

    targets_path, out_path = Path(args.targets), Path(args.out)
    if out_path.resolve() == targets_path.resolve():
        print("원본 targets.json 은 덮어쓰지 않습니다. --out 에 다른 경로를 주세요.", file=sys.stderr)
        return 2

    old = json.loads(targets_path.read_text(encoding="utf-8"))
    new, changes = propose(old, load_summaries(args.summaries), k=args.k, min_tol=args.min_tol,
                           prior_frames=args.prior_frames, min_frames=args.min_frames,
                           add_new=args.add_new)
    print(format_changes(changes) or "  바뀐 소리 없음")
    diff = unified_diff(old, new, str(targets_path), str(out_path))
    print(diff or "(diff 없음)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(dumps(new), encoding="utf-8")
    print(f"수정안 저장: {out_path}  (원본 {targets_path} 은 그대로)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
