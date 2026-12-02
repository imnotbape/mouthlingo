# 마우스링고 벤치마크 결과

* 실행 시각: 2026-12-01 12:37
* 환경: Python 3.14.2, OpenCV 5.1.0, Windows 11, Intel64 Family 6 Model 186 Stepping 2, GenuineIntel
* 명령: `python scripts/run_benchmark.py --only latency --source camera:0 --frames 300`

## 1. FPS 와 단계별 지연

입력: `camera:0`, 프레임 300장 (앞 5장 워밍업 제외). 전처리 방식: 개선 후 (앱과 같음: FFT 흐림 검사를 320×180·10프레임마다, 조명 보정은 설정값). 랜드마크 단계: MediaPipe FaceLandmarker.

| source | resolution | stage | mean | median | p95 | max | share |
|---|---|---|---|---|---|---|---|
| camera:0 | 1280x720 | capture | 7.16 | 3.01 | 21.8 | 63.7 |  |
| camera:0 | 1280x720 | preprocess | 0.955 | 0.702 | 2.91 | 4.93 | 0.0795 |
| camera:0 | 1280x720 | landmark | 10.4 | 9.68 | 16.9 | 19.9 | 0.869 |
| camera:0 | 1280x720 | scoring | 0.622 | 0.56 | 0.997 | 1.48 | 0.0518 |
| camera:0 | 1280x720 | pre_lighting | 0.502 | 0.492 | 0.667 | 1.34 | 0.0418 |
| camera:0 | 1280x720 | pre_blur_fft | 0.238 | 0.0019 | 2.19 | 4.07 | 0.0198 |
| camera:0 | 1280x720 | pre_stats | 0.216 | 0.199 | 0.372 | 0.813 | 0.018 |
| camera:0 | 1280x720 | total | 12 | 11.2 | 18.7 | 24.3 |  |
| camera:0 | 1280x720 | fps(처리) | 83.3 | 89.6 | 53.5 |  |  |
| camera:0 | 1280x720 | fps(실측) | 47.3 | 54.5 | 27.8 |  |  |
| camera:0 | 1280x720 | face_rate | 1 |  |  |  |  |

fps 행의 값은 ms 가 아니라 초당 프레임, face_rate 행은 얼굴 검출 비율이다. 웹캠 실측: 얼굴 검출 비율 100%. 미리보기 창을 그리는 시간은 실측 FPS 에서 뺐다.

전처리 세부 시간 (pre_* 행, preprocess 에 포함): 1280x720 조명 0.5 ms · FFT 흐림 0.2 ms.

![](latency_stages.png)

![](latency_timeline.png)
