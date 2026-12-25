# VLM Visual Token Pruning — Image Complexity and Adaptive Thresholding

**AgilePruner의 이미지 복잡도 지표를 Laplacian Variance로 대체하면 성능 및 추론 효율을 개선할 수 있는가?**

## 1. 핵심 연구 결과

TinyLLaVA 1.4B에서 **Laplacian Variance는 Effective Rank보다 복잡도 계산 비용이 낮았지만, 정확도와 종단 간 추론 시간에서 대체할 만큼 명확한 개선은 확인되지 않았다.** 튜닝한 Laplacian의 K128 점추정치는 가장 높았다. 반면 K64에서는 가장 낮았다. 같은 높은 임계값을 다른 복잡도 지표에 적용해도 Attention 기반 Backfill이 크게 늘어나는 것을 확인했다.

| 방법 | K64 (%) | K128 (%) | Joint 표시값 (%) |
| --- | ---: | ---: | ---: |
| ERank-Mean | **94.73** | 96.14 | 95.44 |
| AttEntropy-Mean | 94.67 | 96.32 | **95.50** |
| Fixed-1 | 94.53 | 95.73 | 95.13 |
| Laplacian Default | 93.08 | 96.09 | 94.59 |
| Laplacian Tuned | 92.67 | **97.43** | 95.05 |

평균 상대 성능은 각 벤치마크의 점수를 해당 벤치마크의 Full 점수로 나눈 뒤 동일 가중 평균한 값이다. Joint 열은 K64와 K128의 표시값 평균이다. Laplacian Default의 원본 정밀도 Joint는 94.58333%다. 통계 비교는 반올림 전 점수를 사용했다. 굵은 값은 열별 최고 점추정치다. [벤치마크별 성능 및 신뢰구간](docs/EXPERIMENT_RESULTS.md) · [원본 정밀도 CSV](results/main-and-development-performance.csv)

![K64와 K128에서 ERank, Entropy, Fixed 및 Laplacian의 Full 대비 평균 상대 성능](figures/main-relative-performance.png)

## 2. 연구 배경 및 초기 가설

AgilePruner는 Attention 순위와 이미지 복잡도로 유사 패치의 제거 임계값을 조절한다. 원래 복잡도 지표인 Effective Rank는 모델의 시각 특징에 대해 스펙트럼 연산이 필요하다. 이 연구는 픽셀 공간에서 계산 가능한 Laplacian Variance가 모델 특징 기반 지표의 대안이 될 수 있는지, 복잡도 계산의 절감이 전체 추론까지 이어지는지를 비교했다. [AgilePruner, ICLR 2026](https://openreview.net/forum?id=2NLkhPex1M)

## 3. 실험 방법

TinyLLaVA 1.4B에서 Full 시각 토큰은 **576개**이며 **64개와 128개** 예산을 비교했다. 임계값은 `min(τ_max, α × 최초 Attention 순위 × 복잡도 계수)`다. 높은 Attention 후보를 선택하고 거리 기준으로 유사 후보를 제거한다. 살아 있는 후보가 부족하면 최초 Attention 순위에서 아직 선택되지 않은 토큰으로 채운다. 기존 CUDA 동점 순서와 원래 패치 위치를 유지했다.

본평가 부분집합은 **679장, 1,074문항**이다. POPE 방식은 COCO val2014 79장에 객체 존재 질문을 장당 6개(Yes 3개, No 3개) 구성한 별도 표본이다. 답은 COCO 주석을 기반으로 구성했고 사람의 최종 라벨 검토는 완료되지 않았다. GQA Balanced validation과 TextVQA validation은 각각 300장·300문항이다. 별도 개발셋은 **110장·160문항**이다. 공식 전체 벤치마크나 원 논문의 LLaVA 실험과 범위가 다르다. [표본 구성 및 통계 설계](docs/METHODOLOGY.md)

## 4. 이미지 복잡도 지표 비교 및 정규화

| 지표 | 입력과 측정 대상 |
| --- | --- |
| Effective Rank | post-projector 특징의 중심화 스펙트럼 다양성 |
| Attention Entropy | 576개 CLS→패치 Attention 분포가 퍼진 정도 |
| Laplacian Variance | 실제 336×336 입력 crop의 회색조 Laplacian 응답 분산 |
| Fixed Complexity | 이미지별 추정 없이 상수 `C=1` 사용 |

주 비교의 Mean Normalization은 각 지표를 고정된 개발셋 평균으로 나눈다. 개발셋 평균 계수는 1이며 지표별 이미지 순위와 분산은 다를 수 있다. 기존 Effective Rank 기준값 90의 스케일을 공유한 Old Normalization은 보조 비교로 유지했다. [정규화 식](docs/METHODOLOGY.md#complexity-and-normalization)

## 5. 고정 복잡도 Ablation

Fixed-1은 K64 **94.53%**, K128 **95.73%**였다. ERank-Mean 및 AttEntropy-Mean은 두 예산에서 Fixed-1보다 높은 점추정치를 보였지만 보정 신뢰구간에 0이 포함됐다. 이 부분집합에서 이미지별 조절이 고정 계수보다 우수하다고 확정하기 어렵다. [Fixed-1 전체 대비](docs/EXPERIMENT_RESULTS.md#paired-effects)

## 6. 하이퍼파라미터 탐색 및 성능 결과

개발셋에서 42개 조합을 평가한 뒤 23개를 추가해 총 **65개**를 비교했다. 두 예산 공동 최고는 **α=0.04, τ_max=0.50**으로 유지됐다. 이 설정의 개발셋 Joint는 104.80%였으나, 본평가에서는 Default 대비 K64 **−0.41%p**, K128 **+1.34%p**였다. 반복 사용한 작은 개발셋에서 설정을 고른 데 따른 선택 편향과 과적합 가능성이 있다. [개발셋 Heatmap](figures/development-joint-heatmap.png) · [65개 조합 및 보정 구간](docs/EXPERIMENT_RESULTS.md#development-grid)

## 7. 복잡도 분포 분석

개발셋 상위 **11장**이 Laplacian 값 합의 **32.93%**를 차지했다. 평균 정규화 뒤 본평가 **473/679장**의 Laplacian 계수가 ERank보다 낮았다. 선명한 반복 경계나 낮은 대비는 특징 스펙트럼과 다른 신호를 낼 수 있다. 상반된 사분위에 두 지표가 들어간 실제 이미지 그룹은 18장과 16장이었다. 아래는 그 불일치를 설명하는 개념도이며, 수집한 이미지나 모델 입력은 사용하지 않았다. [분포와 순위 불일치](docs/RESEARCH_REPORT_KO.md#complexity-findings)

![픽셀 변화와 특징 다양성이 다르게 평가될 수 있음을 보여주는 자체 제작 개념도](figures/complexity-disagreement-concept.png)

![개발셋과 본평가에서 Effective Rank, Attention Entropy, Laplacian 계수의 누적 분포](figures/complexity-ecdf.png)

## 8. 임계값과 Backfill의 관계

Default는 **α=0.01, τ_max=0.25**다. Tuned Laplacian의 Backfill은 K64 예산의 **40.22%**, K128의 **69.10%**였다. K64→K128에서 추가된 43,456개 중 **42,575개(97.97%)**가 Attention Backfill이었다. 같은 Tuned 설정의 성능은 **92.67%→97.43%**로 올랐다. 이 예산 간 변화와 K128에서 ERank-Mean 대비 관찰된 **+1.28%p**는 별개의 비교다.

동일 High 설정을 ERank, Entropy, Fixed-1에도 적용하면 평균 약 31개(K64), 95개(K128)를 Backfill했다. 이는 임계값과 후보 소진 후 보충 규칙이 결합할 때 여러 지표에서 나타나는 현상이다. 세 High 비교군은 선택 과정만 분석했으며, 전체 정확도나 다른 보충 규칙 대비 Attention Backfill의 독립적인 효과는 검증하지 않았다. [추가 토큰 경로 및 지표별 정확한 수치](docs/RESEARCH_REPORT_KO.md#backfill-findings)

![방법별 K64 및 K128 Greedy 토큰과 Backfill 토큰의 평균 구성](figures/greedy-and-backfill.png)

## 9. 벤치마크별 성능 및 원인분석

- **POPE F1.** Tuned는 ERank-Mean보다 거짓 양성이 두 예산 모두 18건 적었다. 거짓 음성은 늘었고 F1 차이의 구간은 0을 포함했다. K128에서 Default Laplacian 대비 F1은 **+2.72%p [보정 CI +0.58, +5.02]**였다. 판단 범위는 객체 존재 질문이다.
- **GQA / TextVQA Accuracy.** Default Laplacian의 K64 상대 하락에 TextVQA가 가장 크게 기여했다. Tuned K64는 ERank-Mean보다 선택 Effective Rank와 공간 점유율이 낮았지만 평균 쌍별 거리는 더 컸다. 다양성 지표의 방향을 구분했으며 선택 지표가 정확도 하락을 일으켰는지는 확인하지 못했다.
- **통계 해석.** Tuned의 ERank-Mean 대비 K64 **−2.06%p [−5.68, +1.45]**, K128 **+1.28%p [−1.89, +4.46]**다. 이미지 단위 paired cluster bootstrap 10,000회에서 POPE F1을 매번 다시 계산했다. 각 사전 비교군 내 다중 비교 보정 구간을 사용했다. [벤치마크별 표, 비교 및 오류 유형](docs/EXPERIMENT_RESULTS.md)

## 10. 복잡도 계산 비용과 추론 효율

독립 지연 측정에서 K64의 복잡도 계산은 ERank-Mean **7.84ms**, Laplacian Default **1.62ms**였다. 평균 E2E는 각각 **1,350.84ms**, **1,354.07ms**였다. 계산 단계의 절감은 그 측정에서 전체 E2E 절감으로 이어지지 않았다. 대표 30장 종단 간 측정은 생성 길이와 실행 세션의 영향이 있으며, 캐시와 재사용을 포함한 정확도 원장 처리 시간은 별도로 봤다. [지연 그래프 및 계측 조건](docs/EXPERIMENT_RESULTS.md#latency)

## 11. 결론 및 연구 한계

단일 TinyLLaVA 체크포인트와 고정 평가 부분집합에서 Laplacian으로 기존 복잡도 지표를 대체할 명확한 근거를 확보하지 못했다. 높은 임계값에서 Backfill 증가가 지표를 가로질러 나타난 것이 확인된 선택 메커니즘 결과다. 작은 개발셋, 평가 반복 사용, Laplacian에 집중된 탐색, POPE 표본 구조가 해석 범위를 제한한다. 기존 ERank 방식에서는 Tuned 수준의 예산 내 Backfill 의존도를 보지 못해 Backfill 규칙 변경 없이 연구를 종료했다. [전체 공개 보고서](docs/RESEARCH_REPORT_KO.md) · [가설 검증표](docs/HYPOTHESIS_VERIFICATION.md)

## 12. 재현 방법

공개 자료로 집계 파일 무결성을 확인하고 그림을 다시 그릴 수 있다. 합성 fixture로 선택·채점·Bootstrap 핵심 로직을 확인할 수 있으며, 기존 토큰 선택과 응답 평가를 다시 계산하려면 별도 확보한 캐시와 문항별 응답이 필요하다. [환경 설정 및 검증된 명령](docs/REPRODUCE.md) · [공개 결과 파일 안내](results/README.md)

## 13. References

- [AgilePruner — ICLR 2026 논문](https://openreview.net/forum?id=2NLkhPex1M) · [비교에 사용한 구현](https://github.com/cvsp-lab/AgilePruner/tree/6829283ded10bdec58361512a32676c71bbd17d3)
- [TinyLLaVA 모델 체크포인트](https://huggingface.co/bczhou/tiny-llava-v1-hf/tree/70f28eb22f0265a8a41858f6aebc1928cedd53eb)
- [POPE 논문](https://arxiv.org/abs/2305.10355) · [GQA](https://cs.stanford.edu/people/dorarad/gqa/) · [TextVQA](https://textvqa.org/)
- [관련 연구 포트폴리오 — Sensitivity & Coverage](https://github.com/dongeunk/VLM-Pruning-Sensitivity-Coverage) · [제3자 고지](THIRD_PARTY_NOTICES.md)
