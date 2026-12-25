# 실험 방법과 계측

## Model and input

비교에 사용한 모델은 [TinyLLaVA 1.4B](https://huggingface.co/bczhou/tiny-llava-v1-hf/tree/70f28eb22f0265a8a41858f6aebc1928cedd53eb)다. CLIP의 336×336 입력, 14×14 픽셀 패치, 행 우선 24×24 배열로 전체 576개 패치를 사용했다. Vision feature layer는 `−2`, feature selection은 `default`로 CLS 자체를 입력 패치에서 뺐다. 마지막에서 두 번째 CLIP 레이어의 CLS-to-patch Attention을 Head 평균했다. FP16 및 SDPA, 고정 프롬프트, greedy decoding, Seed 42, 벤치마크별 최대 생성 토큰(POPE 16, GQA 16, TextVQA 24)을 설정 간 동일하게 유지했다. [고정 설정](../configs/study.json)

원본 입력에서 모델의 이미지 placeholder마다 패치가 하나 대응한다. 선택 후 패치 ID를 원래 순서로 정렬하고 해당 placeholder와 projector 특징만 동일 순서로 전달한다. 원 연구의 CUDA 동점 순서를 정확히 재현할 경우 새 CPU 정렬 대신 보존된 Attention 순위의 permutation을 사용한다. 배포 코드에는 단일 unpadded prompt의 placeholder를 압축하는 [입력 정리 함수](../src/agilepruner_laplacian/model_input.py)가 있다.

## Complexity and normalization

Effective Rank는 post-projector 특징을 FP32에서 평균 중심화하여 계산한 Gram matrix 고유값의 제곱근을 정규화한 분포 $p$에서 `exp(−Σ p log p)`로 구한다. NSD나 고유값 단순 합을 대신 쓰지 않는다. Attention Entropy는 음이 아닌 CLS Attention을 합 1로 정규화한 뒤 `−Σ p log p`를 적용한다. Laplacian Variance는 동일 RGB uint8 model crop을 OpenCV RGB→gray로 바꾸고, `ksize=1`, `CV_64F`, `BORDER_REFLECT_101`로 계산한 응답의 모분산이다.

Mean Normalization의 개발셋 고정 평균은 `μ_E=174.35060293024236`, `μ_H=4.836210733533953`, `μ_L=1733.936923038206`이다. 각각 $C_E=E/μ_E$, $C_H=H/μ_H$, $C_L=L/μ_L$를 적용한다. Fixed-1의 $C$는 항상 1이다. Old 계수는 `E/90`, `(H/μ_H)×(μ_E/90)`, `(L/μ_L)×(μ_E/90)`로, 개발셋의 평균을 `μ_E/90`으로 맞췄다. 주 비교에서는 Mean Normalization을 사용한다. [분포 통계](../results/complexity-distribution.csv)

## Greedy Selection and Backfill

원본 Attention 내림차순에서 후보 패치 $t$의 순위를 $r_t$라 할 때 다음 임계값을 사용한다.

$$\tau_t=\min(\tau_{\max},\alpha\,r_t\,C), \qquad r_t\in\{1,\ldots,576\}.$$

1. 최초 Attention 내림차순으로 후보를 순회한다. 이미 제거된 후보는 건너뛴다.
2. 살아 있는 후보를 선택하고, 해당 후보에 대한 cosine distance가 현재 임계값보다 **작은** 나머지 후보를 제거한다. 거리는 native FP16이고 비교 전에 스칼라 임계값도 해당 타입으로 변환한다.
3. K에 도달하기 전에 후보를 소진하면 최초 Attention 내림차순에서 미선택 토큰을 가져와 K까지 채운다. 이전 거리 단계에서 제거한 토큰도 이 단계에서 복원될 수 있다.
4. 최종 ID를 원래 패치 순서로 정렬해 모델에 전달한다.

Default는 α=0.01, 상한=0.25, Tuned는 α=0.04, 상한=0.50이다. Fixed-1은 복잡도만 고정하므로 Attention 순위에 따라 임계값은 여전히 바뀐다. Full에는 576개 토큰을 넣는다. [보관된 선택기와 검증 코드](../src/agilepruner_laplacian/selector.py) · [AgilePruner 원 구현](https://github.com/cvsp-lab/AgilePruner/blob/6829283ded10bdec58361512a32676c71bbd17d3/llava/model/llava_arch.py)

## Evaluation subsets

| 코호트 | POPE / POPE-style | GQA Balanced validation | TextVQA validation | 합계 |
| --- | --- | --- | --- | --- |
| 본평가 | 79장·474문항 | 300장·300문항 | 300장·300문항 | 679장·1,074문항 |
| 개발 | 10장·60문항 | 50장·50문항 | 50장·50문항 | 110장·160문항 |

본평가 POPE-style은 `COCO val2014`의 별도 표본이다. 각 이미지의 면적이 양수인 비군집(non-crowd) 객체 주석에서 존재 범주 3개, 기록되지 않은 범주에서 부재 후보 3개를 고정 해시 순으로 골랐다. 총 237 Yes와 237 No의 주석 기반 라벨을 사용했다. 공식 POPE 공개 평가셋에 대한 점수는 아니며 사람의 이미지별 최종 라벨 검토는 남아 있었다. 개발셋 POPE는 공식 random 구성에서 선택된 10장에 대해 원래 6문항을 유지했다. 개발 GQA·TextVQA는 고정 해시 순으로 이미지 및 질문을 골랐다. 이미지 ID와 JPEG·픽셀 해시를 사용한 개발–본평가 분리를 기존 감사 범위 내에서 확인했다. 모델 사전학습 데이터까지 독립이라고 주장할 수 없다.

POPE는 본문에서 공식 Yes/No 휴리스틱에 따른 F1을 사용한다. GQA는 Balanced 부분집합의 소문자화·ASCII 문장부호 제거 exact match, TextVQA는 pinned MMF EvalAIAnswerProcessor 기반 사람 답변 10개의 leave-one-out soft accuracy를 사용한다. Full 대비 평균 상대 성능은 세 벤치마크별 `100 × method / Full`의 동일 가중 평균이다. [로컬 응답 채점 함수](../src/agilepruner_laplacian/scoring.py)

## Pairing and scope

같은 이미지에서 방법과 예산을 짝지어 10,000회, Seed 42의 cluster bootstrap을 실시했다. 여러 POPE 질문은 이미지 단위로 같이 뽑고 매 반복마다 F1을 혼동행렬 총합에서 재계산했다. 각 반복에서 Full 분모도 다시 구했다. Mean의 지표, Fixed 및 정규화 방식 비교는 각각 4개, 6개, 6개 대비를 별도 Bonferroni family로 보정했다. 튜닝과 사후 분석은 원본 결과에 기록된 별도 family를 사용했다. 점추정치와 선택 결과가 두 벤치마크 또는 방법 간 인과효과를 입증하지는 않는다. [원본 보정 결과](../results/mean-normalization-bootstrap.csv)

공개 helper는 입력을 안전하게 공급받은 경우 선택과 저장 응답 채점을 재현한다. 아카이브 행정, 원본 TinyLLaVA generation hook, 프라이빗 이미지·응답·캐시는 별도 연구 환경에 보존되어 있다. [재현 범위](REPRODUCE.md)
