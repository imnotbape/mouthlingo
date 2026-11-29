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
