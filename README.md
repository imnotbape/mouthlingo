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
