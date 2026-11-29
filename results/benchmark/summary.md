# 마우스링고 벤치마크 결과

* 실행 시각: 2026-11-29 22:55
* 환경: Python 3.14.2, OpenCV 5.1.0, Windows 11, Intel64 Family 6 Model 186 Stepping 2, GenuineIntel
* 명령: `python scripts/run_benchmark.py --model models/face_landmarker.task`

## 1. FPS 와 단계별 지연

입력: `synthetic`, 프레임 150장 (앞 5장 워밍업 제외). 랜드마크 단계: MediaPipe FaceLandmarker.

| source | resolution | stage | mean | median | p95 | max | share |
|---|---|---|---|---|---|---|---|
| synthetic | 1280x720 | preprocess | 71.4 | 66.6 | 93.8 | 133 | 0.937 |
| synthetic | 1280x720 | landmark | 4 | 3.65 | 5.69 | 7.32 | 0.0525 |
| synthetic | 1280x720 | scoring | 0.77 | 0.643 | 1.44 | 1.95 | 0.0101 |
| synthetic | 1280x720 | pre_lighting | 6.34 | 6.03 | 9.67 | 16.8 | 0.0833 |
| synthetic | 1280x720 | pre_blur_fft | 64.7 | 60.1 | 86 | 122 | 0.85 |
| synthetic | 1280x720 | pre_stats | 0.31 | 0.281 | 0.479 | 0.705 | 0.00407 |
| synthetic | 1280x720 | total | 76.1 | 71.6 | 101 | 142 |  |
| synthetic | 1280x720 | fps(처리) | 13.1 | 14 | 9.88 |  |  |
| synthetic | 1280x720 | fps(실측) | 13.1 | 13.9 | 9.83 |  |  |
| synthetic | 1280x720 | face_rate | 0 |  |  |  |  |
| synthetic | 640x360 | preprocess | 13.5 | 13 | 17.3 | 26.5 | 0.826 |
| synthetic | 640x360 | landmark | 2.33 | 2.1 | 3.56 | 5.09 | 0.143 |
| synthetic | 640x360 | scoring | 0.51 | 0.468 | 0.808 | 0.964 | 0.0312 |
| synthetic | 640x360 | pre_lighting | 1.54 | 1.54 | 1.84 | 3.15 | 0.0946 |
| synthetic | 640x360 | pre_blur_fft | 11.9 | 11.4 | 15.4 | 23.2 | 0.728 |
| synthetic | 640x360 | pre_stats | 0.0606 | 0.0556 | 0.0855 | 0.187 | 0.00371 |
| synthetic | 640x360 | total | 16.3 | 15.7 | 21 | 29.9 |  |
| synthetic | 640x360 | fps(처리) | 61.2 | 63.8 | 47.6 |  |  |
| synthetic | 640x360 | fps(실측) | 61.2 | 63.7 | 47.6 |  |  |
| synthetic | 640x360 | face_rate | 0 |  |  |  |  |

fps 행의 값은 ms 가 아니라 초당 프레임, face_rate 행은 얼굴 검출 비율이다. 합성 프레임에는 얼굴이 없어서 랜드마크 시간은 검출 실패 경로의 시간이며, 채점 단계는 합성 랜드마크로 대신 측정했다. 실제 수치는 `--source camera:0` 으로 다시 잰다.

전처리 세부 시간 (pre_* 행, preprocess 에 포함): 1280x720 조명 6.3 ms · FFT 흐림 64.7 ms, 640x360 조명 1.5 ms · FFT 흐림 11.9 ms.

![](latency_stages.png)

![](latency_timeline.png)

## 2. 조명 보정: CLAHE vs 전역 히스토그램 평활화

합성 장면 3개에 오른쪽이 어두운 조명(세기 0~0.85)과 센서 잡음 σ=3 을 입혔다. 지표 정의는 `mouthlingo/benchmark/lighting.py` 머리말 참고.

가장 강한 조명 불균일(세기 0.85) 결과:

| method | mean | std | entropy | block_std | lr_ratio | edge_corr | dark_detail | noise_gain | time_ms |
|---|---|---|---|---|---|---|---|---|---|
| 보정 없음 | 68.4 | 33.7 | 6.91 | 31.1 | 0.458 | 0.855 | 0.532 | 1 | 0.0292 |
| 전역 평활화 | 124 | 72.3 | 6.73 | 67 | 0.388 | 0.749 | 1.01 | 2.59 | 1.2 |
| CLAHE | 82.2 | 36.5 | 7.09 | 29 | 0.592 | 0.807 | 1.14 | 2.51 | 1.5 |

CLAHE clipLimit 조정 (세기 0.7):

| clip_limit | mean | std | entropy | block_std | lr_ratio | edge_corr | dark_detail | noise_gain |
|---|---|---|---|---|---|---|---|---|
| 1 | 86.7 | 33.1 | 7.03 | 26.4 | 0.648 | 0.89 | 1.05 | 1.82 |
| 2 | 93.5 | 35.4 | 7.15 | 24.9 | 0.708 | 0.853 | 1.51 | 2.66 |
| 3 | 98.6 | 37.8 | 7.25 | 23.5 | 0.75 | 0.818 | 1.9 | 3.43 |
| 4 | 104 | 40.7 | 7.37 | 22.5 | 0.781 | 0.781 | 2.31 | 4.29 |
| 6 | 111 | 45.6 | 7.53 | 19.6 | 0.835 | 0.714 | 3.04 | 5.82 |

![](lighting_examples.png)

![](lighting_metrics.png)

![](lighting_clahe_clip.png)

## 3. 흐림 감지: FFT 고주파 비율 vs Laplacian 분산

합성 장면 4개 × 가우시안 흐림 σ 8단계 × 밝기 배율 4단계 × 잡음 2단계.

| method | spearman | auc | brightness_cv | noise_shift | threshold | threshold_acc | time_ms |
|---|---|---|---|---|---|---|---|
| FFT 고주파 비율 | -0.987 | 1 | 0.124 | 0.22 | 6.21 | 0.889 | 3.17 |
| Laplacian 분산 | -0.928 | 1 | 0.56 | 0.575 | 65.8 | 1 | 0.274 |

* spearman: σ 와의 순위 상관 (−1 이 이상적), auc: 선명(σ≤0.5)/흐림(σ≥2) 분리도
* brightness_cv: 밝기만 바꿨을 때 점수 변동계수 (작을수록 조명에 둔감)
* noise_shift: 흐린 영상에 잡음을 더했을 때 '선명' 쪽으로 착각한 정도 (0 이 이상적)
* threshold_acc: 장면 0 에서 고른 임계값을 다른 장면에 썼을 때 정확도

![](blur_curves.png)

![](blur_brightness.png)

## 4. DTW 단어 점수 분포

data/words.json 단어마다 잡음 세기별 20회씩, 맞게 발음한 시퀀스와 같은 언어의 다른 단어를 발음한 시퀀스를 만들어 `score_word` 로 채점했다. 말 빠르기는 소리마다 4~14 프레임 유지로 무작위.

| noise | correct_mean | correct_std | correct_p10 | wrong_mean | wrong_std | wrong_p90 | true_pass_rate | false_pass_rate | auc | time_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.2 | 91.4 | 2.13 | 88.9 | 49.7 | 15 | 67.7 | 1 | 0.0267 | 1 | 0.354 |
| 0.5 | 83.8 | 2.03 | 81.4 | 47.3 | 14.2 | 65.4 | 1 | 0.0167 | 1 | 0.357 |
| 0.8 | 76.1 | 2.45 | 73.3 | 44.7 | 13.1 | 59.6 | 0.993 | 0.00333 | 1 | 0.36 |

* true_pass_rate: 맞게 발음했을 때 통과율, false_pass_rate: 틀렸는데 통과한 비율

Sakoe-Chiba 창 크기별 (창 없음 대비 점수 차이와 계산 시간):

| window | time_ms | mean_abs_diff | max_abs_diff | feasible_rate | frames |
|---|---|---|---|---|---|
| 없음 | 0.334 | 0 | 0 | 1 | 25.1 |
| 8 | 0.305 | 0 | 0 | 1 | 25.1 |
| 4 | 0.268 | 0 | 0 | 1 | 25.1 |
| 2 | 0.208 | 0.0236 | 0.685 | 1 | 25.1 |

![](dtw_distribution.png)

## 5. 70/60 히스테리시스 판정 안정성

`SoundJudge` 에 평균 50~90점, AR(1) 잡음(표준편차 4, 8)을 가진 점수열을 넣고 searching ↔ holding 전환 횟수를 셌다.

| config | noise_sd | flips_per_100_near | flips_per_100_max | holding_when_good | holding_when_bad | frames_to_enter_good |
|---|---|---|---|---|---|---|
| 단일 임계 70 | 4 | 18.3 | 33.8 | 0.999 | 0 | 0 |
| EMA 만 | 4 | 7.09 | 16.8 | 0.997 | 0 | 1.9 |
| 히스테리시스 70/60 | 4 | 2.51 | 5.94 | 1 | 0 | 0 |
| 히스테리시스+EMA (앱 기본) | 4 | 0.438 | 1.44 | 0.997 | 0 | 1.9 |
| 단일 임계 70 | 8 | 26 | 33.9 | 0.959 | 0.015 | 0.0333 |
| EMA 만 | 8 | 12.2 | 18 | 0.988 | 0.000444 | 2.07 |
| 히스테리시스 70/60 | 8 | 11.6 | 14.7 | 0.997 | 0.0262 | 0.0333 |
| 히스테리시스+EMA (앱 기본) | 8 | 3.39 | 5.61 | 0.997 | 0.00122 | 2.07 |

* flips_per_100_near: 평균 점수 60~74 구간의 100 프레임당 전환 수 (작을수록 안정)
* holding_when_good / bad: 평균 ≥80 / ≤55 일 때 holding 비율 (1 / 0 이 이상적)
* frames_to_enter_good: 평균 ≥80 일 때 처음 holding 에 들어가기까지 프레임 수 (반응 지연)

![](hysteresis_flips.png)

![](hysteresis_trace.png)
