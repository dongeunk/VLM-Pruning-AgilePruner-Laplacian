# 재현 방법과 공개 범위

## 1. 공개 파일로 확인할 수 있는 범위

필요한 런타임은 Python 3.10 이상과 [requirements.txt](../requirements.txt)의 CPU 패키지다. 저장소 루트에서 실행한다. `pip install`은 재현자의 환경 설정 명령이며, 모델 가중치나 데이터셋을 내려받지 않는다.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/plot_figures.py performance --output performance-local.png
python scripts/plot_figures.py concept --output concept-local.png
python scripts/reproduce.py --help
```

합성 fixture는 저장 집계 해시, 점수 비교, FP16 거리 임계값, 안정적인 Backfill과 패치 순서, 계수 정규화, 채점과 image-cluster bootstrap을 검증한다. 출력 경로는 기존 파일과 겹치지 않게 한다. 이 명령은 연구 성능을 새로 추정하거나 모델을 실행하지 않는다. [공개 CSV 및 파일 해시](../results/README.md)

## 2. 외부 모델, 평가 표본과 캐시 준비

원 연구의 입력은 [고정 TinyLLaVA 체크포인트](https://huggingface.co/bczhou/tiny-llava-v1-hf/tree/70f28eb22f0265a8a41858f6aebc1928cedd53eb)와 336×336 model crop, 576개 post-projector 패치, FP16/SDPA, deterministic decoding이다. 원본 Vision/Projector hook에서 생성한 Attention 순서 및 거리 캐시와 정확도 원장은 비공개 연구 환경에 있다. 공개 모델을 확보해도 해당 캐시와 고정 표본을 확보하지 않으면 동일한 점수를 재현할 수 없다. 벤치마크는 각 제공처에서 필요한 라이선스로 별도 확보해야 한다. 데이터 원본과 비공개 manifest는 배포하지 않으며, [study.json](../configs/study.json)의 SHA-256은 기존 manifest payload를 식별하는 값이다. [모델 입력 및 표본 설명](METHODOLOGY.md)

선택 helper는 소유 또는 사용 권한이 있는 로컬 NPZ 하나를 받는다. Pickle 사용은 허용하지 않는다.

| 필드 | 입력 형식 |
| --- | --- |
| `order` | 원래 patch ID 0…575와 대응하는 1차원 CUDA Attention 순서의 정수 배열 |
| `distance` | 같은 patch ID 공간의 cosine-distance 행렬, `float16` |
| `projector_features` | 선택 사항. ERank를 CPU에서 다시 계산할 때 `[576, D]` 배열 |
| `attention` | 선택 사항. Attention Entropy에 필요한 576개 CLS→패치 Head 평균 값 |
| `rgb` | 선택 사항. Laplacian에 필요한 정확한 `336×336×3` RGB `uint8` crop |

기존 정확한 복잡도 값이 있으면 `--raw-complexity`로 전달한다. 보관된 CUDA 순서를 사용하면 동점 순서의 차이를 피할 수 있다. CPU Gram 분해는 CUDA 결과와 미세한 수치 차이가 있을 수 있으므로 기존 이산 선택과의 비트 단위 대조에는 저장한 복잡도 및 거리 값을 권장한다.

```bash
# 포맷을 갖춘 로컬 캐시가 있을 때만 실행
python scripts/reproduce.py select --cache owned-patch-cache.npz --method laplacian --budget 64 --setting high --output selection-local.json
python scripts/reproduce.py grid-selection --cache owned-patch-cache.npz --output grid-selection-local.json
```

두 번째 명령은 배포된 65개 설정을 **한 캐시의 CPU 토큰 선택**에만 적용한다. 출력은 선택 ID, 임계값 및 Greedy/Backfill 경로를 포함하고 모델 생성이나 점수 비교를 수행하지 않는다. [원래 prompt 위치 압축 함수](../src/agilepruner_laplacian/model_input.py)는 PyTorch가 별도로 준비된 경우 사용할 수 있다.

## 3. 기존 응답을 채점할 수 있는 범위

기존 연구에서 응답 생성은 고정 prompt 및 cache를 사용한 전용 TinyLLaVA runtime에서 실행했다. 그 runtime의 전체 generation hook과 데이터 추출 runner는 공개 패키지 범위 밖이다. 이 공개 저장소는 checkpoints나 원 데이터를 자동 다운로드하는 추론 명령을 제공하지 않는다. 아래 명령은 **이미 생성된** 사용 권한이 있는 JSONL을 동일한 채점 규칙으로 확인하는 도구다.

각 행의 키는 문자열 `benchmark`(`POPE`, `GQA`, `TextVQA`), `image_cluster_id`, `question_id`, `arm`, `raw_response`, 문자열 목록 `answers`다. GQA에는 부울 `balanced: true`가 필요하다. 모든 평가 문항에 `Full`과 비교할 모든 arm의 응답이 있어야 한다. TextVQA 정답은 10개이며, [pinned MMF evaluator](https://github.com/facebookresearch/mmf/blob/72f898ec35af86567423c7a019dd1dc5175d1a5a/mmf/utils/m4c_evaluators.py)의 검증된 로컬 파일을 제공한다. 사용 전에 파일의 SHA-256이 코드에 고정된 원 연구 값과 일치하는지 검사한다.

```bash
# 각 문항의 모든 비교 arm이 담긴 로컬 응답 export가 있는 경우
python scripts/reproduce.py score --responses owned-responses.jsonl --textvqa-evaluator m4c_evaluators.py --contrast Tuned:ERank --draws 10000 --seed 42 --output scores-local.json
```

이 명령은 POPE F1을 이미지 단위 재표집 중마다 재계산하고, 나머지 정확도 및 Full 대비 평균 상대 성능을 산출한다. `--contrast`로 준 비교들만 하나의 Bonferroni 가족으로 묶는다. 기존 보고서의 예산 상호작용, 여러 별도 가설군, 65개 후보를 함께 고려한 선택 불확실성은 배포된 기존 CSV를 확인한다. Bootstrap의 입력 cluster ID가 달라지면 같은 Seed라도 재표집 순서가 바뀔 수 있다. [기존 신뢰구간](EXPERIMENT_RESULTS.md#paired-effects)
