# 마우스링고 (Mouthlingo)

웹캠으로 입모양을 보고 한국어·일본어·영어 발음을 코칭하는 영상처리프로그래밍 과제 프로젝트입니다.
MediaPipe 입술 랜드마크로 특징을 뽑고, 채점과 DTW 비교는 직접 구현합니다.
피드백·레슨 문장은 Gemini API, 음성은 Gemini TTS(오프라인일 때 pyttsx3)를 씁니다. 기록은 SQLite에 저장합니다.

## 폴더 구조

```
main.py                 실행 진입점 (PySide6 앱, --cv 는 OpenCV 창)
configs/default.yaml    임계값, 카메라 번호, 레벨
mouthlingo/
  vision/               input → preprocess → analysis → decision → output, pipeline.py가 연결
  learning/             언어별 소리·레벨·레슨
  services/             gemini.py, tts.py, mic.py
  storage/              SQLite
  ui/                   PySide6 화면 (프로필, 레슨, 리포트, 설정)
models/                 face_landmarker.task
data/ scripts/ notebooks/ tests/ cache/ results/
```

## 설치

Python 3.11 이상 (현재 3.14에서 확인).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env    # GEMINI_API_KEY 입력
```

`opencv-python`은 같이 설치하지 마세요. `opencv-contrib-python`과 충돌합니다.

얼굴 모델이 없으면 받기:

```powershell
Invoke-WebRequest https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task -OutFile models\face_landmarker.task
```

## 실행

```powershell
python main.py
```

왼쪽 메뉴에서 프로필·레슨·리포트·설정을 고릅니다.

1. **레슨**에서 언어와 레벨(Lv1 개별 소리, Lv2 단어, Lv3 짧은 문장)을 고르고 `레슨 시작`
2. 처음 한 번은 입에 힘을 빼고 다문 채 1~2초 정면을 보면 무표정 입 폭을 잽니다 (프로필마다 저장)
3. 문항을 소리로 들려준 뒤 화면의 점선(목표 입모양)을 따라 합니다
   - Lv1: 목표 입모양을 잠깐 유지하면 통과, 8초가 지나면 최고 점수로 끝
   - Lv2·3: 정해진 시간 동안 따라 하면 DTW로 소리별 점수를 냅니다
4. 점수·판정·XP·코칭 문장이 나오고 `다음` / `다시 하기`로 진행합니다

`.env`에 `GEMINI_API_KEY`가 있으면 Gemini 코칭과 TTS를 쓰고, 없으면 오프라인 문장과 pyttsx3 음성을 씁니다.
기록은 `data/mouthlingo.db`(SQLite, 숫자만 저장)에 남고, 리포트에서 CSV로 내보낼 수 있습니다.
예전 OpenCV 창으로 파이프라인만 보려면 `python main.py --cv` (q로 종료).

## 테스트

```powershell
pip install pytest
pytest
```

PR을 올리거나 main에 push하면 GitHub Actions가 Windows·Python 3.14에서 같은 테스트를 자동으로 돌립니다 (`.github/workflows/tests.yml`). 웹캠·마이크·모델 파일이 필요한 테스트는 건너뜁니다.

## 레슨 영상으로 목표 입모양 보정

정면 발음 레슨 영상과 구간 주석(CSV/JSON: `start,end,language,sound`, 초 단위)으로
소리별 입모양 특징을 뽑고, `data/targets.json` 수정안을 만듭니다.
`sound`가 `neutral`인 구간은 무표정 입 폭 기준으로만 씁니다.

```powershell
python scripts/extract_video_features.py lesson.mp4 lesson_segments.csv
```

```powershell
python scripts/update_targets.py results/lesson_summary.json
```

- 결과는 `results/`(git 제외)에 숫자만 저장합니다: `*_frames.csv`(프레임별), `*_summary.csv/json`(소리별 평균·표준편차). 영상 프레임·이미지는 저장하지 않습니다.
- `update_targets.py`는 원본을 덮어쓰지 않고 `results/targets_proposed.json`에 쓰고 diff를 보여 줍니다. 확인 후 직접 옮깁니다.
- 허용오차 = max(2σ, 0.05), 기존 값과는 `n / (n + 30)` 비율로 섞습니다 (`--k`, `--min-tol`, `--prior-frames`로 조정).

## 실험·평가 벤치마크

```powershell
python scripts/run_benchmark.py                          # 전체 실험 (합성 데이터, 약 30초)
python scripts/run_benchmark.py --only latency --source camera:0 --frames 300   # 웹캠으로 실제 FPS
python scripts/run_benchmark.py --quick                  # 빠른 확인
```

결과는 `results/benchmark/`에 CSV, PNG 그림, 보고서용 표가 담긴 `summary.md`로 저장됩니다.

| 실험 | 내용 | 주요 파일 |
|---|---|---|
| latency | FPS, 단계별 지연(전처리·랜드마크·채점), 해상도별 | `latency_*.csv`, `latency_stages.png` |
| lighting | CLAHE vs 전역 히스토그램 평활화, clipLimit 조정 | `lighting_*.csv`, `lighting_metrics.png` |
| blur | FFT 고주파 비율 vs Laplacian 분산 (흐림·밝기·잡음) | `blur_*.csv`, `blur_curves.png` |
| dtw | DTW 단어 점수 분포, 정답·오답 분리도, 창 크기 | `dtw_*.csv`, `dtw_distribution.png` |
| hysteresis | 단일 임계 70 vs 70/60 히스테리시스(+EMA) 깜빡임 | `hysteresis_*.csv`, `hysteresis_flips.png` |

코드는 `mouthlingo/benchmark/`, 테스트는 `tests/test_benchmark.py`에 있습니다.

