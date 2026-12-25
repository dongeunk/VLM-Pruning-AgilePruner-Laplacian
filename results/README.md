# 공개 결과 파일

이 폴더는 기존 연구의 집계 CSV를 원본 정밀도로 제공한다. [ARCHIVED_SHA256.json](ARCHIVED_SHA256.json)의 경로는 저장소 루트 기준이며, 검증된 집계와 원래 그림의 복사본 해시다. 문서에는 비교에 필요한 표시 자릿수를 사용한다. 비공개 캐시와 응답 원장은 포함되지 않는다.

| 내용 | 파일 |
| --- | --- |
| 본평가 및 개발셋 전체 성능 | [main-and-development-performance.csv](main-and-development-performance.csv) |
| 65개 조합의 두 예산 공동 집계 | [development-65-joint-grid.csv](development-65-joint-grid.csv) |
| 각 개발 설정의 벤치마크 성능 | [development-grid-benchmark-performance.csv](development-grid-benchmark-performance.csv) |
| 주 지표·Fixed·정규화 비교의 보정 구간 | [mean-normalization-bootstrap.csv](mean-normalization-bootstrap.csv) |
| Old·Tuned·확장 grid의 구간 | [old](old-normalization-bootstrap.csv) · [Tuned](tuned-bootstrap.csv) · [확장](extended-grid-bootstrap.csv) |
| 예산 상호작용 | [Default](default-budget-interaction-bootstrap.csv) · [Tuned](tuned-budget-interaction-bootstrap.csv) |
| 복잡도 분포, 코호트 이동과 지표 상관 | [분포](complexity-distribution.csv) · [이동](complexity-cohort-shift.csv) · [상관](complexity-correlations.csv) |
| 특징 및 공간 다양성 | [요약](feature-spatial-summary.csv) · [paired 비교](feature-spatial-paired-bootstrap.csv) |
| 예산·임계값·Backfill | [예산별 요약](backfill-summary.csv) · [K64→K128](backfill-by-budget.csv) · [동일 High](matched-threshold-summary.csv) |
| 선택 일치 및 기존 응답 재사용 범위 | [토큰 overlap](matched-threshold-overlap.csv) · [overlap 변화](matched-threshold-overlap-change.csv) · [입력 일치](matched-threshold-reuse-summary.csv) |
| POPE 오류 | [혼동행렬](pope-confusion.csv) · [오류 전환](pope-error-transitions.csv) · [Bootstrap](pope-bootstrap.csv) |
| 독립 추론 지연 | [Old/Mean/Fixed](latency-old-mean-fixed.csv) · [Tuned 및 비교군](latency-tuned-and-baselines.csv) |

이 파일은 기존 연구의 결과를 담는다. 저장소 준비 단계에서 새로운 모델 추론, 정확도 평가, 하이퍼파라미터 탐색은 수행하지 않았다.
