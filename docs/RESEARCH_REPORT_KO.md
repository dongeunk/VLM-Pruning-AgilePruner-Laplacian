# AgilePruner 이미지 복잡도 지표 비교 — 공개 연구 보고서

## 연구 목적과 실험 순서

AgilePruner의 Effective Rank를 Laplacian Variance로 바꾸면 정확도를 유지하면서 계산 비용을 낮출 수 있는지 검증했다. 논문의 LLaVA 모델 전체 재현 범위와 구분하기 위해 동일 TinyLLaVA 1.4B, 576개 입력 패치, K64·K128, 동일한 Attention 순위 및 제거·보충 규칙에서 비교했다. 본평가는 679장·1,074문항, 개발셋은 110장·160문항이다. [평가 부분집합과 채점](METHODOLOGY.md)

1. **Old Normalization.** 세 지표의 개발셋 평균 계수를 `μ_E/90`으로 맞춰 기존 임계값 스케일에서 교체를 비교했다.
2. **Mean Normalization 및 Fixed-1.** 개발셋 평균으로 각각 나눈 계수와 상수 1을 비교했다. 이 단계를 정확도의 주 비교로 사용한다.
3. **튜닝과 본평가.** 초기 42개 조합을 평가하고 추가 23개를 개발셋에서 비교했다. 전체 65개의 공동 최고는 α=0.04·상한 0.50이었다. 이 공동 설정에만 기존 Tuned 본평가 결과가 있다. 추가 grid에서 발견된 다른 후보는 본평가하지 않았다.
4. **보완 분석.** 기존 응답·캐시·선택을 활용한 예산 원인분석, 복잡도 분포 및 공간 지표, POPE 오류와 동일 High 선택 과정 비교를 수행했다. High 비교에서 새로 계산한 4,074개는 세 지표의 **CPU 토큰 선택 조건**이다. 세 High 방법의 전체 정확도는 평가하지 않았다.

## 성능과 불확실성

Mean Default는 ERank-Mean 대비 K64 −1.65%p·K128 −0.05%p, AttEntropy-Mean 대비 −1.59%p·−0.24%p였다. 주요 네 보정 구간은 모두 0을 포함했다. Fixed-1이 가까운 성능을 보여 이미지별 계수의 일관된 정확도 이점도 확인되지 않았다. Default K64의 ERank 대비 평균 상대 하락에 TextVQA가 가장 크게 기여했다. K128의 작은 상대 차이와 구분된다.

개발셋 Joint가 가장 높았던 Tuned는 본평가 K64에서 **92.67%**, K128에서 **97.43%**, Joint에서 **95.05%**였다. K128 단독 점추정치는 최고였고 K64는 주요 기준선보다 낮았다. ERank-Mean 대비 K64 −2.06%p, K128 +1.28%p, Joint −0.39%p의 보정 구간은 모두 0을 포함했다. 65개 설정을 고른 작은 개발셋을 반복 사용했고 POPE 개발 이미지가 10장이라 선택 편향과 불확실성이 크다. [전체 성능과 대비](EXPERIMENT_RESULTS.md)

<a id="complexity-findings"></a>
## 복잡도 지표가 어긋난 이유와 관찰 범위

Effective Rank의 특징 스펙트럼과 Attention Entropy의 Attention 분포는 픽셀의 국소 밝기 변화와 다른 정보를 담는다. 본평가에서 C_L<C_E인 이미지는 473/679장, C_L<C_H인 이미지는 459/679장이었다. 개발 Laplacian 왜도 3.11, 본평가 1.72로, 개발셋 상위 11장의 값이 개발셋 총합의 32.93%를 차지했다. 스케일을 평균 1로 맞춰도 분포와 순위는 다르다. 본평가에서 Laplacian 순위 상위 사분위·ERank 하위 사분위는 18장, 반대는 16장이었다. 낮은 대비 이미지와 반복되는 선명한 경계의 뜻은 관찰 근거이며 정확도 하락 원인의 인과 검증은 아니다. [상관관계](../results/complexity-correlations.csv) · [계수 산점도](../figures/complexity-coefficient-scatter.png)

벤치마크 사진·패치 오버레이는 개별 이미지 재배포 및 수정 권리 확인 범위 밖이어서 공개하지 않았다. 아래는 원본을 사용하지 않고 동일 개념을 설명하도록 그린 도식이다. 집계 수치는 기존 분석에서 가져왔다.

![반복적인 강한 픽셀 경계와 낮은 대비를 이용한 자체 제작 개념도](../figures/complexity-disagreement-concept.png)

<a id="backfill-findings"></a>
## 임계값, Backfill, 성능의 관계

| Tuned Laplacian | 평균 Greedy | 평균 Backfill | 예산 중 Backfill | Attention 보존율 |
| --- | ---: | ---: | ---: | ---: |
| K64 | 38.26 | 25.74 | 40.22% | 63.36% |
| K128 | 39.55 | 88.45 | 69.10% | 79.50% |

K64 선택은 679장 전체에서 K128 선택에 포함됐다. 추가 43,456개 중 42,575개(97.97%)가 Attention Backfill이었으며, 그중 42,568개는 K64에서 제거됐던 패치였다. 같은 Tuned 방식의 평균 상대 성능도 K64 92.67%→K128 97.43%로 증가했다. K128에서 ERank-Mean 대비 +1.28%p의 점추정치는 예산을 늘린 Tuned 자체의 +4.76%p와 다른 대비다. ERank-Mean 대비 예산 상호작용은 +3.35%p [보정 −0.84, +7.72]였다. TextVQA 회복군과 미회복군의 복원량 차이도 +0.93개 [−0.60, +3.40]에 그쳤다. [추가 토큰 집계](../results/backfill-by-budget.csv) · [상호작용 구간](../results/tuned-budget-interaction-bootstrap.csv)

| High(α=0.04, τ_max=0.50) | K64 평균 Backfill | K128 평균 Backfill |
| --- | ---: | ---: |
| ERank-Mean | 31.04 | 94.70 |
| AttEntropy-Mean | 31.12 | 94.77 |
| Fixed-1 | 31.10 | 94.74 |
| Laplacian Tuned | 25.74 | 88.45 |

Default의 α=0.01·상한 0.25에서는 기본 ERank-Old의 예산 내 Backfill이 K64 0.20%, K128 16.39%이며 ERank-Mean은 0.05%, 13.59%였다. K128에서 ERank-Old의 이미지 발생률은 67.75%였지만 예산 대부분은 Greedy였다. High에서는 지표 간 선택 Jaccard가 높아졌다. 두 하이퍼파라미터를 함께 변화시킨 설정 비교이므로 α와 상한의 개별 효과는 분리할 수 없다. Laplacian 방식 밖에서도 Backfill이 크게 늘었으며, 다른 보충 규칙을 같은 예산과 같은 Greedy prefix에서 정확도까지 비교한 자료는 없다. 세 High 방법의 원장에서 확인한 정확한 입력 재사용 범위는 일부 문항이었다. [High 선택 및 입력 커버리지](../results/matched-threshold-reuse-summary.csv) · [선택 중복](../figures/matched-threshold-overlap.png)

## 특징 및 공간, POPE 오류

Tuned K64의 ERank-Mean 대비 선택 Effective Rank는 −5.70, 공간 6×6 점유율은 −2.13%p, 평균 최근접 코사인 거리는 −0.0457이었다. 반면 평균 쌍별 코사인 거리는 +0.0176, 특징 Coverage는 +0.00030이었다. 제한된 예산에서 공간 정보 보존에 불리했을 가능성이 있으나 전체 다양성을 단일 방향으로 해석하기 어렵다. 기존 질문의 정오 변화를 조사했지만 K64 TextVQA의 Tuned−ERank 대비 16개 상관 중 보정 구간이 0을 제외한 것은 없었다. 원본 실험에 질문별 중요 패치나 OCR 위치 주석이 없었다. [전체 특징·공간 요약](../results/feature-spatial-summary.csv)

POPE에서 ERank-Mean 대비 FP가 K64 165→147, K128 158→140으로 줄었다. 거짓 음성은 각 예산에서 4건·2건 늘었다. Precision 증가와 Recall 감소가 함께 나타났다. FP 감소 방향은 보정 구간에서 확인됐지만 ERank-Mean 대비 F1 차이는 불확실했다. Default Laplacian 대비 K128 F1은 +2.72%p [보정 +0.58, +5.02]였다. 해석 범위는 객체 존재 질문이며, Attention Backfill이 이를 일으켰거나 전체 환각이 감소했다는 결론으로 확장하지 않는다. [POPE 혼동행렬](../results/pope-confusion.csv) · [POPE 오류 전환](../figures/pope-error-transitions.png)

## 지연 시간 및 최종 결론

K64 Mean Default Laplacian의 복잡도 시간은 약 1.62ms로 ERank-Mean 7.84ms보다 낮았다. 전체 E2E 평균은 1,354.07ms와 1,350.84ms였다. K128에서도 Mean Default가 더 빠른 E2E를 보이지 않았다. Tuned의 독립 E2E 평균은 소폭 낮았으나 대표 30장의 생성 길이 및 별도 측정 세션 차이를 포함한 값이다. 캐시 기반 실험 처리 시간은 실제 E2E와 구분했다. [지연 시간과 측정 조건](EXPERIMENT_RESULTS.md#latency)

비교의 결론은 **이번 TinyLLaVA 부분집합에서 Laplacian으로 기존 복잡도 지표를 교체할 명확한 정확도 또는 종단 간 추론 이점을 확인하지 못했다**는 것이다. High에서 Backfill이 증가하는 선택 과정은 지표를 가로질러 관찰됐다. 그 과정과 K128의 Tuned 개선이 함께 관찰됐지만, 보충 규칙 자체가 정확도를 높였는지는 검증하지 않았다. 기존 ERank 방식에서 Tuned 수준의 사용 비율은 관찰되지 않아 Backfill 규칙 변경을 진행하지 않았다. 한 모델, 고정 코호트, 반복 평가 및 작은 개발셋, 비대칭 탐색의 한계를 가진다. [가설별 판단](HYPOTHESIS_VERIFICATION.md)

## 공개 자료의 범위

검증된 기존 집계와 그래프를 선별하고 정밀도는 그대로 보존했다. 원 데이터, 모델, 응답 원장, 조사용 로컬 경로와 벤치마크 시각 자료는 배포 대상에서 제외했다. 저장소를 구성하며 수행한 검사는 정적 검사와 작은 합성 fixture 테스트이며 모델 추론이나 연구 설정 탐색은 추가하지 않았다. [공개 결과 파일](../results/README.md) · [재현 절차](REPRODUCE.md)
