# 마우스링고 (Mouthlingo)

웹캠으로 입모양을 보고 한국어·일본어·영어 발음을 코칭하는 영상처리프로그래밍 과제 프로젝트입니다.
MediaPipe 입술 랜드마크로 특징을 뽑고, 채점과 DTW 비교는 직접 구현합니다.
피드백·레슨 문장은 Gemini API, 음성은 Gemini TTS(오프라인일 때 pyttsx3)를 씁니다. 기록은 SQLite에 저장합니다.

- 기획서 (프로젝트명, 문제·사용자, 사용 시나리오, 핵심 기능, 처리·판단, 성공 기준, 역할·일정, 승인 기준): [docs/기획서.md](docs/기획서.md)
- 판정 기준: 70점 이상 통과, 50~70 아쉬움, 50 미만 다시. Lv1은 목표 입모양 0.2초 유지(최대 10초), Lv2·3은 음절당 3초

## 폴더 구조

```
main.py                 실행 진입점 (PySide6 앱, --cv 는 OpenCV 창)
configs/default.yaml    임계값, 카메라 번호, 레벨
mouthlingo/
  vision/               input → preprocess → analysis → decision → output, pipeline.py가 연결 (face_id.py: 얼굴 로그인)
  learning/             언어별 소리·레벨·레슨
  services/             gemini.py, tts.py, mic.py (마이크 녹음 도우미, 앱 화면에서는 아직 쓰지 않음)
  storage/              SQLite
  ui/                   PySide6 화면 (프로필·얼굴 로그인, 레슨, 리포트, 설정)
models/                 face_landmarker.task
data/ scripts/ tests/
cache/ results/         실행하면 자동으로 생김 (git에 올리지 않음)
                        results/ 안: benchmark/ (실험별), video/ (영상 특징), dev/ (개발 모드 값), exports/ (CSV 내보내기), logs/ (크래시 기록)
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

얼굴 모델이 없으면 받기 (제출용 zip에는 `models/face_landmarker.task`가 이미 들어 있어 건너뛰어도 됩니다):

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
   - 프로필마다 첫 레슨 때 **내 입모양 등록**을 합니다: 음(다문 입)·아·이·우·오·에·으를 2초씩 유지하면 (약 25초) 그 소리들은 내 얼굴 기준으로 채점합니다. 등록은 레슨 전에 꼭 해야 하며, `등록 취소`를 누르면 레슨이 시작되지 않아요. 레슨 화면이나 설정에서 언제든 다시 등록할 수 있어요. 영어 f·v·th·s·l·r 처럼 등록하지 않는 소리는 기본값을 씁니다.
3. 문항을 소리로 들려준 뒤 화면의 분홍 점선(목표 입모양)을 따라 합니다. 초록 실선은 지금 내 입모양이에요
   - 예시 음성이 나오는 동안은 채점하지 않고, 소리가 끝나고 0.6초 뒤에 시작합니다 (소리를 끈 설정이면 2.5초 뒤)
   - Lv1: 목표 입모양을 0.2초 유지하면 통과, 10초가 지나면 최고 점수로 끝
   - Lv2·3: 음절당 3초씩 따라 하면 DTW로 소리별 점수를 냅니다
   - 시간은 `configs/default.yaml` 의 `lesson` 항목(`hold_seconds`, `sound_timeout`, `seconds_per_syllable`)에서 바꿉니다
4. 점수·판정·XP·코칭 문장이 나오고 `다음` / `다시 하기`로 진행합니다
   - 점수가 안 나오거나 넘기고 싶으면 듣기·시도 중에 `건너뛰기 ⏭`: 점수는 남기지 않고 복습 대기열로 보냅니다
5. 한 레슨에서 2문제를 통과하면 **Lv 완료**: `다음 레벨로 ▶` 또는 `이 레벨 더 풀기`(안 푼 문제 → 복습 문제 순서)를 고릅니다
   - 통과 못 한 문제는 복습 대기열에 들어가 같은 레벨에서 다시 나옵니다. 통과 문제 수는 `configs/default.yaml` 의 `lesson.pass_to_clear`

Lv2·3 결과에는 DTW 점수와 별도로 **말 리듬 점수**가 붙습니다 (`mouthlingo/vision/rhythm.py`, 9장 FFT).
시도 동안 모은 입 벌림 시계열을 30 Hz로 재표본화하고 해닝 창을 씌워 FFT한 뒤, 0.2~8 Hz 음절 대역의
스펙트럼 유사도(60%)와 주 리듬 주파수 일치도(40%)로 문항의 기준 리듬(viseme 시간표로 만든 목표 입 벌림)과 비교합니다.
입을 거의 움직이지 않으면 감점되고, 리포트의 최근 시도 표와 요약에 리듬 점수가 나옵니다.

### 개발 모드 (임계값 실시간 조정)

`python main.py --dev`로 켜거나, 앱에서 `F12` 또는 설정 화면의 `개발 모드`를 누르면 오른쪽에 슬라이더 창이 열립니다 (4장 트랙바).
CLAHE clip·타일 수, 감마, 흐림·어두움 기준은 다음 프레임부터, 판정 진입/이탈 점수·EMA α·유지 시간·개별 소리 최대 시간·음절당 시간은 다음 시도부터 반영됩니다.
아래에는 FPS·흐림 점수·밝기·입모양 특징과 마지막 시도의 리듬 스펙트럼(기준 점선, 나 파랑)이 보입니다.
`값 저장`은 `results/dev/dev_params.yaml`에 쓰며, 원본 `configs/default.yaml`은 직접 옮겨 적습니다.
OpenCV 창에서 트랙바로 보려면 `python main.py --cv --dev` (`s` 저장, `q` 종료).

### 소리별 코칭

`mouthlingo/learning/coaching.py`가 특징마다 `(내 값 - 목표) / 허용오차`의 부호를 보고, 소리에 맞는 고칠 말을 고릅니다.
예) 아에서 입 벌림이 모자라면 "턱을 아래로 내려 입을 위아래로 더 크게 벌려요", 우에서 둥글기가 모자라면
"입술을 더 동그랗게 모아 앞으로 내밀어요", f·v에서 치아가 모자라면 "윗니를 아랫입술에 살짝 대요".
연습 중에는 점수 아래 파란 글씨로 한 줄 힌트가 나오고(같은 힌트가 0.2초쯤 이어질 때만 바뀜),
끝나면 가장 잘 한 순간 기준으로 고칠 점을 최대 2개 보여 줍니다. 단어·문장은 틀린 소리 구간을 짚어 줍니다.
내 입모양을 등록했으면 등록한 내 입모양이 기준입니다. Gemini가 켜져 있으면 이 고칠 점을 바꾸지 않고 말투만 다듬습니다.

`.env`에 `GEMINI_API_KEY`가 있으면 Gemini 코칭과 TTS를 쓰고, 없으면 오프라인 문장과 pyttsx3 음성을 씁니다.
기록은 `data/mouthlingo.db`(SQLite, 숫자만 저장)에 남고, 리포트에서 CSV로 내보낼 수 있습니다.
예전 OpenCV 창으로 파이프라인만 보려면 `python main.py --cv` (q로 종료). OpenCV 창은 X 버튼이 아니라 q 로 닫아요.

## 키 조작

| 어디서 | 키 · 명령 | 동작 |
| --- | --- | --- |
| 실행 | `python main.py` | 앱 실행 (프로필 · 레슨 · 리포트 · 설정) |
| 실행 | `python main.py --dev` | 앱 + 개발 모드 슬라이더 창 |
| 실행 | `python main.py --cv` | OpenCV 창으로 파이프라인만 보기 |
| 실행 | `python main.py --cv --dev` | OpenCV 창 + 트랙바 |
| 앱 | `F12` | 개발 모드 창 열기 / 닫기 |
| 앱 | `Q` · `Ctrl+Q` · 창 닫기(X) | 레슨 기록 저장 후 웹캠 · 모델 정리하고 종료 (이름 입력 칸에서는 `Q`가 글자로 들어감) |
| OpenCV 창 | `q` | 종료 |
| OpenCV 창 (`--dev`) | `s` | 트랙바 값을 `results/dev/dev_params.yaml`에 저장 |

레슨 버튼: `레슨 시작` · `그만하기` · `무표정 다시 보정` · `🔊 다시 듣기` · `바로 시작`(듣기 건너뛰기) · `다시 하기` · `다음 ▶` · `건너뛰기 ⏭` · `다음 레벨로 ▶` · `이 레벨 더 풀기`

## 얼굴 등록 · 얼굴 로그인 (LBPH)

수업 예제 `opencv_camera_lab/05_face_recognition` (05a 촬영 → 05b 학습 → 05c 인식)을 앱에 넣었습니다 (`mouthlingo/vision/face_id.py`).

1. **프로필** 화면에서 새 프로필을 만들면 동의를 묻고 얼굴을 찍습니다 (`현재 프로필 얼굴 등록`으로 나중에 해도 됨).
   정면 얼굴을 MediaPipe 얼굴 랜드마크 외곽 상자로 잘라 흑백·히스토그램 평활화·200×200 으로 맞춘 뒤 30장 저장합니다. 고개를 많이 돌린 프레임은 뺍니다.
2. 저장한 모든 프로필 사진으로 `cv2.face.LBPHFaceRecognizer` (radius 1, neighbors 8, grid 8×8) 를 다시 학습합니다. 라벨은 프로필 id 입니다.
3. 다음에 앱을 켜면 프로필 화면에서 얼굴부터 확인합니다. 프레임마다 예측해서 최근 12번 중 8번 이상 같은 프로필이고 LBPH 거리가 임계값(75) 이하이면 그 프로필로 로그인하고 레슨 화면으로 갑니다.
   8초 안에 정해지지 않거나(모르는 얼굴, 얼굴 없음) `그만하고 이름으로 고르기`를 누르면 목록에서 이름으로 고릅니다.

값은 `configs/default.yaml` 의 `face` 항목(`threshold`, `samples`, `login_timeout`)에서 바꿉니다. 설정에서 얼굴 로그인을 끌 수 있습니다.

**개인정보**: 얼굴 사진(`cache/faces/<프로필 id>/`)과 모델(`cache/faces/lbph.yml`)은 이 PC에만 저장되고 git에도 올라가지 않습니다. Gemini 에는 얼굴 사진을 보내지 않습니다 (코칭에는 점수와 틀린 곳 텍스트만 보냅니다). **설정 › 개인정보**에서 현재 프로필의 얼굴 데이터와 입모양 등록값을 각각 지울 수 있습니다.

**한계와 윤리**: LBPH 는 질감 히스토그램만 비교하므로 사진이나 화면 속 얼굴, 닮은 가족에게 속을 수 있고(생체 감지 없음), 조명·안경·각도가 바뀌면 못 알아볼 수 있습니다. 그래서 보안 로그인이 아니라 프로필을 빨리 고르는 편의 기능으로만 쓰고, 못 알아보면 언제나 이름으로 고를 수 있게 했습니다. 얼굴은 민감한 생체정보라 동의를 받은 뒤에만 찍고, 지울 수 있게 했습니다.

## 오류 해결

| 증상 | 원인과 해결 |
| --- | --- |
| "웹캠 0번을 열 수 없습니다" / 영상이 안 나옴 | 다른 앱(Zoom, Teams, 카메라 앱)이 웹캠을 쓰고 있는지 닫아 보세요. Windows 설정 › 개인 정보 › 카메라에서 "데스크톱 앱이 카메라에 액세스" 를 켜세요. 노트북 카메라 차단 스위치 · 단축키도 확인하고, 설정 화면에서 카메라 번호를 1로 바꿔 `카메라 다시 연결`을 눌러 보세요. |
| 영상 대신 카메라에 X 표시된 아이콘만 나옴 | DirectShow 로 열 때 생기는 현상입니다. `configs/default.yaml` 의 `camera.backend` 를 `auto`(기본, Media Foundation 먼저) 또는 `msmf` 로 두세요. 좌우 반전(셀카 모드)은 `camera.mirror` 로 켜고 끕니다. |
| 카메라 차단 그림만 나오고 FPS가 2 이하 | 개인 정보 설정이나 차단 스위치로 막힌 상태입니다. 위와 같이 확인하세요. |
| 앱이 아무 창 없이 꺼짐 (종료 코드 `0xC0000409` 등) | 네이티브 라이브러리(MediaPipe, Qt) 크래시입니다. `results/logs/crash.log`에 마지막 파이썬 위치가 남으니 확인하세요. `opencv-python`이 `opencv-contrib-python`과 같이 깔려 있으면 `pip uninstall opencv-python` 후 다시 설치하세요. |
| "입술 분석 모델을 불러오지 못했어요" / 화면에 NO MODEL | `models/face_landmarker.task`가 없습니다. 위 설치 항목의 명령으로 받으세요. |
| 얼굴 로그인이 다른 사람으로 됨 / 늘 못 알아봄 | 등록할 때와 조명이 많이 다르면 `현재 프로필 얼굴 다시 등록`을 하세요. 다른 사람으로 잘못 고르면 `face.threshold` 를 낮추고(예: 60), 늘 못 알아보면 높이세요(예: 90). |
| 화면에 NO FACE | 얼굴이 정면으로 보이게 앉고, 너무 어두우면 조명을 켜세요. |
| 화면에 BLUR | 초점이 안 맞거나 움직임이 큽니다. 잠시 멈추거나, 개발 모드에서 흐림 기준을 낮춰 보세요. |
| 화면에 DARK / "⚠ 어두움" | 보정 전 평균 밝기가 60(0~255) 미만입니다. 조명을 켜거나 설정에서 조명 보정(CLAHE)을 켜 보세요. 기준은 `configs/default.yaml`의 `preprocess.dark_threshold`나 개발 모드 슬라이더로 바꿉니다. |
| 코칭이 늘 같은 문장, 음성이 기계음 | `.env`가 없거나 `GEMINI_API_KEY`가 비어 있어 오프라인 모드로 동작 중입니다. `copy .env.example .env` 후 키를 넣으세요. 설정 화면의 "Gemini 상태"로 확인할 수 있습니다. |
| Gemini 오류 402 · 429 (결제 · 할당량) | 앱은 멈추지 않고 오프라인 문장과 pyttsx3 음성으로 바꿉니다. 할당량이 풀리거나 결제를 확인하면 다음 문항부터 다시 Gemini를 씁니다. 쓰지 않으려면 설정에서 Gemini 사용을 끄세요. |
| 소리가 안 남 | 출력 장치가 없거나 PortAudio 문제입니다. Windows 소리 설정에서 기본 장치를 확인하세요. 설정 화면에서 음성 안내를 끌 수도 있습니다. |
| `pip install` 실패 | Python 3.14와 위 `requirements.txt` 버전으로 확인했습니다. 다른 버전이면 `.venv`를 새로 만들어 보세요. |

## 발음 사전과 문장 데이터

앱에는 가공된 작은 JSON만 들어 있습니다. 다시 만들 때만 아래 스크립트를 실행하세요 (원본은 `cache/`에 받고 커밋하지 않음).

```powershell
python scripts/fetch_cmudict.py    # CMU 사전 → data/cmudict_subset.json
python scripts/fetch_tatoeba.py    # Tatoeba 문장 → data/sentences.json (+ 부분 사전 다시 만들기)
```

- `data/cmudict_subset.json`: 앱에서 쓰는 영어 단어의 ARPAbet 발음.
  `mouthlingo/learning/lexicon.py`가 음소를 입모양 그룹과 `targets.json` 소리 id로 바꾸고,
  `mouthlingo/learning/phoneme_score.py`의 `score_phonemes(user_seq, "fan")`이 Lv2 단어를 DTW로 채점한 뒤 (앱 레슨은 `learning/lesson.py`가 입모양 단위로 채점하고, 이 모듈은 음소 단위 분석용)
  어느 음소 구간(예: `/f/ (F)`)의 입모양이 어느 쪽으로 틀렸는지 알려 줍니다.
  t·d·n·k·g·h처럼 입술 모양이 따로 없는 음소와, 아직 목표가 없는 음소는 채점에서 빠집니다.
- `data/sentences.json`: 한국어·일본어·영어 짧은 문장 각 30개 (번역 포함). Lv3 문항으로 `get_items(lang, 3)`에
  직접 고른 문항 뒤에 붙습니다. 일본어는 Tatoeba 가나 읽기로 입모양을 만듭니다.

## 라이선스와 출처

- **CMU Pronouncing Dictionary** — Copyright (C) 1993-2015 Carnegie Mellon University. BSD 2-Clause 형식 라이선스.
  원문 고지는 `data/cmudict_subset.json`의 `_license`에 그대로 들어 있습니다. https://github.com/cmusphinx/cmudict
- **Tatoeba** — 문장은 [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/). https://tatoeba.org
  문장마다 Tatoeba 번호와 작성자(번역 포함)를 `data/sentences.json`에 저장하고,
  문항의 `source`(`Sentence.attribution()`)로 화면에 출처를 보여 줘야 합니다.
  사람 이름과 거친 표현이 든 문장은 고를 때 뺐습니다.

## 테스트

```powershell
pip install -r requirements.txt   # pytest 포함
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
python scripts/update_targets.py results/video/lesson_summary.json
```

- 결과는 `results/video/`(git 제외)에 숫자만 저장합니다: `*_frames.csv`(프레임별), `*_summary.csv/json`(소리별 평균·표준편차). 영상 프레임·이미지는 저장하지 않습니다.
- `update_targets.py`는 원본을 덮어쓰지 않고 `results/video/targets_proposed.json`에 쓰고 diff를 보여 줍니다. 확인 후 직접 옮깁니다.
- 허용오차 = max(2σ, 0.05), 기존 값과는 `n / (n + 30)` 비율로 섞습니다 (`--k`, `--min-tol`, `--prior-frames`로 조정).

## 실험·평가 벤치마크

```powershell
python scripts/run_benchmark.py                          # 전체 실험 (합성 데이터, 약 30초)
python scripts/run_benchmark.py --only latency --source camera:0 --frames 300   # 웹캠으로 실제 FPS (앱과 같은 방식)
python scripts/run_benchmark.py --only latency --source camera:0 --frames 300 --mode full   # 개선 전 방식
python scripts/run_benchmark.py --quick                  # 빠른 확인
```

결과는 `results/benchmark/` 아래 실험별 폴더(`latency/<입력>_<방식>/`, `lighting/`, `blur/`, `dtw/`, `hysteresis/`)에 CSV, PNG 그림, 보고서용 표가 담긴 `summary.md`로 저장됩니다. 같은 실험을 다시 돌리면 그 폴더만 바뀌고, 웹캠(`latency/camera0_fast/`)과 합성 프레임(`latency/synthetic_fast/`) 결과는 따로 남습니다.
지연 측정의 `--mode fast`(기본)는 앱과 같이 FFT 흐림 검사를 320×180으로 줄인 영상에서 10프레임마다 하고, `--mode full`은 개선 전처럼 원본 해상도에서 매 프레임 CLAHE와 FFT를 합니다. 흐림 임계값 10은 320×180 기준이라 판정은 앱과 같습니다. 같은 입력으로 두 방식을 모두 재면 `latency/compare_<입력>.md`에 개선 전후 비교표가 생깁니다. 전체를 돌리면 `results/benchmark/summary.md`에 모든 실험 요약이 모입니다 (git에는 올리지 않으니 보고서에 쓸 그림·표는 따로 옮겨 두세요).

| 실험 | 내용 | 주요 파일 |
|---|---|---|
| latency | FPS, 단계별 지연(전처리·랜드마크·채점), 해상도별 | `latency_*.csv`, `latency_stages.png` |
| lighting | CLAHE vs 전역 히스토그램 평활화, clipLimit 조정 | `lighting_*.csv`, `lighting_metrics.png` |
| blur | FFT 고주파 비율 vs Laplacian 분산 (흐림·밝기·잡음) | `blur_*.csv`, `blur_curves.png` |
| dtw | DTW 단어 점수 분포, 정답·오답 분리도, 창 크기 | `dtw_*.csv`, `dtw_distribution.png` |
| hysteresis | 단일 임계 70 vs 70/60 히스테리시스(+EMA) 깜빡임 | `hysteresis_*.csv`, `hysteresis_flips.png` |

코드는 `mouthlingo/benchmark/`, 테스트는 `tests/test_benchmark.py`에 있습니다.

