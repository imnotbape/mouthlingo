# 마우스링고 벤치마크 결과

* 실행 시각: 2026-12-01 12:26
* 환경: Python 3.14.2, OpenCV 5.1.0, Windows 11, Intel64 Family 6 Model 186 Stepping 2, GenuineIntel
* 명령: `python scripts/run_benchmark.py --only latency --source camera:0 --frames 300`

## 1. FPS 와 단계별 지연

입력: `camera:0`, 프레임 300장 (앞 5장 워밍업 제외). 랜드마크 단계: MediaPipe FaceLandmarker.

| source | resolution | stage | mean | median | p95 | max | share |
|---|---|---|---|---|---|---|---|
| camera:0 | 1280x720 | capture | 2.82 | 2.81 | 3.16 | 4.7 |  |
| camera:0 | 1280x720 | preprocess | 66.4 | 64.7 | 81.1 | 97.8 | 0.854 |
| camera:0 | 1280x720 | landmark | 10.7 | 10.2 | 15.1 | 19.7 | 0.138 |
| camera:0 | 1280x720 | scoring | 0.603 | 0.552 | 1.01 | 1.37 | 0.00776 |
| camera:0 | 1280x720 | pre_lighting | 4.91 | 4.8 | 6.21 | 10.5 | 0.0632 |
| camera:0 | 1280x720 | pre_blur_fft | 61.2 | 59.5 | 75.6 | 93.2 | 0.787 |
| camera:0 | 1280x720 | pre_stats | 0.302 | 0.283 | 0.441 | 1.36 | 0.00388 |
| camera:0 | 1280x720 | total | 77.7 | 75.6 | 95.8 | 116 |  |
| camera:0 | 1280x720 | fps(처리) | 12.9 | 13.2 | 10.4 |  |  |
| camera:0 | 1280x720 | fps(실측) | 12.1 | 12.4 | 9.86 |  |  |
| camera:0 | 1280x720 | face_rate | 1 |  |  |  |  |

fps 행의 값은 ms 가 아니라 초당 프레임, face_rate 행은 얼굴 검출 비율이다. 웹캠 실측: 얼굴 검출 비율 100%. 미리보기 창을 그리는 시간은 실측 FPS 에서 뺐다.

전처리 세부 시간 (pre_* 행, preprocess 에 포함): 1280x720 조명 4.9 ms · FFT 흐림 61.2 ms.

![](latency_stages.png)

![](latency_timeline.png)
