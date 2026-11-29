"""실험·평가용 벤치마크 도구.

모듈 구성
    synth    : 카메라 없이 실험하기 위한 합성 영상·랜드마크·특징 시퀀스 생성
    latency  : FPS 와 단계별 지연(전처리 · 랜드마크 · 채점) 측정
    lighting : CLAHE 와 전역 히스토그램 평활화 조명 보정 비교
    blur     : FFT 고주파 비율과 Laplacian 분산 흐림 점수 비교
    judge    : DTW 단어 점수 분포와 70/60 히스테리시스 판정 안정성
    report   : CSV · matplotlib 그림 · 요약 표(summary.md) 저장

실행은 scripts/run_benchmark.py 에서 한다.
"""
