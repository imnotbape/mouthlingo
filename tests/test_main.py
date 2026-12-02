"""main.py 진입점이 문법 오류 없이 불러와지고 크래시 기록을 켤 수 있는지 확인."""
import faulthandler
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_main():
    spec = importlib.util.spec_from_file_location("mouthlingo_main", ROOT / "main.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_main_imports():
    mod = _load_main()
    assert callable(mod.main) and callable(mod.run_cv)


def test_enable_crash_log_writes_header(tmp_path):
    mod = _load_main()
    assert mod.CRASH_LOG == ROOT / "results" / "logs" / "crash.log"   # 기본 경로
    real = mod.CRASH_LOG.read_bytes() if mod.CRASH_LOG.is_file() else None
    log = tmp_path / "logs" / "crash.log"
    f = mod.enable_crash_log(log)
    try:
        f.flush()
        text = log.read_text(encoding="utf-8")
        assert "실행 ===" in text.splitlines()[-1]
        # 테스트는 실제 실행 기록(results/logs/crash.log)을 건드리지 않는다
        assert (mod.CRASH_LOG.read_bytes() if mod.CRASH_LOG.is_file() else None) == real
    finally:
        faulthandler.disable()
        f.close()
