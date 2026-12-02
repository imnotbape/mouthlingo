# 마우스링고 벤치마크 결과

* 실행 시각: 2026-12-02 06:51
* 환경: Python 3.10.12, OpenCV 5.0.0, Linux 6.8.0-149-generic, x86_64
* 명령: `python scripts/run_benchmark.py --only dtw`

## 4. DTW 단어 점수 분포

data/words.json 단어마다 잡음 세기별 20회씩, 맞게 발음한 시퀀스와 같은 언어의 다른 단어를 발음한 시퀀스를 만들어 `score_word` 로 채점했다. 말 빠르기는 소리마다 4~14 프레임 유지로 무작위.

| noise | correct_mean | correct_std | correct_p10 | wrong_mean | wrong_std | wrong_p90 | true_pass_rate | false_pass_rate | auc | time_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.2 | 90.8 | 1.7 | 88.8 | 50.2 | 20.5 | 77.4 | 1 | 0.108 | 0.997 | 0.458 |
| 0.5 | 83.2 | 1.88 | 80.8 | 47.7 | 19.1 | 71.3 | 1 | 0.0923 | 0.996 | 0.452 |
| 0.8 | 75.6 | 2.32 | 72.7 | 44.2 | 17.6 | 65.7 | 0.985 | 0.0385 | 0.994 | 0.43 |

* true_pass_rate: 맞게 발음했을 때 통과율, false_pass_rate: 틀렸는데 통과한 비율

Sakoe-Chiba 창 크기별 (창 없음 대비 점수 차이와 계산 시간):

| window | time_ms | mean_abs_diff | max_abs_diff | feasible_rate | frames |
|---|---|---|---|---|---|
| 없음 | 0.451 | 0 | 0 | 1 | 27.8 |
| 8 | 0.446 | 0 | 0 | 1 | 27.8 |
| 4 | 0.41 | 0 | 0 | 1 | 27.8 |
| 2 | 0.34 | 0.0762 | 2.28 | 1 | 27.8 |

![](dtw_distribution.png)
