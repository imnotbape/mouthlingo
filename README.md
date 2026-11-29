# 마우스링고 (Mouthlingo)

웹캠으로 입모양을 보고 한국어·일본어·영어 발음을 코칭하는 영상처리프로그래밍 과제 프로젝트입니다.
MediaPipe 입술 랜드마크로 특징을 뽑고, 채점과 DTW 비교는 직접 구현합니다.
피드백·레슨 문장은 Gemini API, 음성은 Gemini TTS(오프라인일 때 pyttsx3)를 씁니다. 기록은 SQLite에 저장합니다.

## 폴더 구조

```
main.py                 실행 진입점 (웹캠 + FPS, q로 종료)
configs/default.yaml    임계값, 카메라 번호, 레벨
mouthlingo/
  vision/               input → preprocess → analysis → decision → output, pipeline.py가 연결
  learning/             언어별 소리·레벨·레슨
  services/             gemini.py, tts.py, mic.py
  storage/              SQLite
  ui/                   화면 (라이브러리 미정)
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

웹캠 창이 뜨고 왼쪽 위에 FPS가 나옵니다. `q`를 누르면 종료합니다.
PyCharm에서는 폴더를 열고 `main.py`의 ▶ 버튼으로 실행합니다 (인터프리터: `.venv`).

## 테스트

```powershell
pip install pytest
pytest
```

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

