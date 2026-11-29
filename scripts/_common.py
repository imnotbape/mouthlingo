"""데이터 받기 스크립트 공통: 경로와 내려받기."""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = ROOT / "cache" / "raw"   # 원본은 여기 (git에 올리지 않음)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def download(url: str, dest: Path, force: bool = False) -> Path:
    """url을 dest로 받는다. 이미 있으면 건너뛴다."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"  있음: {dest.relative_to(ROOT)}")
        return dest
    print(f"  받는 중: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "mouthlingo-data-fetch"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
        while chunk := resp.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)
    print(f"  저장: {dest.relative_to(ROOT)} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest
