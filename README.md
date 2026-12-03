# 20262R0136DATA30400

고려대학교 빅데이터 분석(2026-2R) Final Project

## 프로젝트 구성

- `main.ipynb`: 데이터 로딩부터 validation 실험, 최종 submission까지의 실행 흐름
- `data/`: catalog, train, test 데이터
- `scripts/`: retrieval 모델, 학습 루프, 평가, 데이터 및 제출 유틸리티
- `scripts/experiment/`: 실험별 설정·로그·metric·prediction 기록
- `experiments/runs/`: 실행된 실험 결과

노트북은 **Setup → TF-IDF → BM25 → Zero-shot Bi-Encoder → Hybrid BM25 + Dense → Cross-Encoder → Shared BM25 candidates → Fine-tuned Bi-Encoder → Submission** 순서로 구성되어 있습니다.

## Query representation

각 query의 5개 리뷰는 하나로 합치지 않고 독립적으로 처리합니다. 각 retrieval 방식은 리뷰별 점수를 계산한 뒤, item마다 상위 N개 점수의 평균으로 최종 순위를 정합니다.

`REVIEW_AGGREGATION_TOP_N`에서 N을 1~5로 설정합니다.
- 1: 다섯 리뷰 중 가장 높은 점수
- 5: 다섯 리뷰 점수 전체 평균

BM25는 두 리뷰 집계 방식을 지원합니다.
- `exact`: 각 리뷰에 대해 전체 catalog를 검색한 후 item별 상위 N개 점수를 집계합니다.
- `candidate`: 리뷰별 Top-C 후보의 합집합을 만든 뒤, 누락된 리뷰-item 점수는 0으로 간주합니다. 더 빠른 근사 방식입니다.

## 유지하는 실험

| 방법 | 검색 / 재정렬 방식 | 학습 |
|---|---|---|
| TF-IDF | 전체 catalog lexical retrieval | 없음 |
| BM25 | 전체 catalog lexical retrieval | 없음 |
| Zero-shot Bi-Encoder | 모델별 CLS 또는 attention-mask mean embedding 기반 전체 catalog retrieval | 없음 |
| Hybrid BM25 + Dense → Cross-Encoder | 독립적인 전체 catalog BM25/Dense 검색 → weighted reciprocal-rank fusion → Top-50 Cross-Encoder reranking | 없음 (사전학습 원본 체크포인트 사용) |
| Fine-tuned Bi-Encoder | BM25 Top-50 후보 재정렬 | Pointwise / Pairwise / Listwise |

Fine-tuned Bi-Encoder는 BM25 train/validation 후보군을 사용합니다. 후보군 생성 셀에서 BM25 index를 재사용하므로 별도의 index build를 반복하지 않습니다.

### Fine-tuning 설정

- Zero-shot Bi-Encoder 후보: `sentence-transformers/msmarco-MiniLM-L6-cos-v5` (CLS pooling), `facebook/contriever-msmarco` (attention-mask mean pooling). `BIENCODER_MODEL_KEY`로 선택합니다.
- Fine-tuned Contriever는 attention-mask mean pooling으로 query와 item embedding을 만들고, L2 정규화 후 cosine similarity로 점수를 계산합니다. 별도 projection head는 없습니다.
- 기본 LTR 실험은 `facebook/contriever-msmarco` 전체 encoder를 Multiple Negatives Ranking 방식으로 fine-tune합니다. 다섯 리뷰를 `[SEP]`로 연결해 query 하나로 만들고, cosine similarity에 temperature scale 20을 적용합니다.
- 기본 설정: batch size 64, 3 epochs, max length 512, learning rate `2e-5`, warmup ratio 6% (전체 step의 올림), AMP 사용, `drop_last=True`.
- 배치 안에서 동일한 정답 `item_id`가 반복되면 해당 상품 후보 열을 하나로 합치고, 그 상품을 정답으로 갖는 모든 query에 positive로 처리합니다. 따라서 false negative가 발생하지 않습니다.
- 실제 optimizer step 수와 warmup step 수를 실험 metrics에 기록합니다. 학습 샘플 1,000개라면 epoch당 15 step, 총 45 step, warmup 3 step입니다.
- AMP와 gradient checkpointing을 사용하지만 batch 64 / length 512는 GPU 메모리를 많이 사용할 수 있습니다. OOM이면 batch size를 줄여야 하며, 이 경우 in-batch negative 개수도 줄어듭니다.


### Hybrid BM25 + Dense → Cross-Encoder

- 기존 BM25 인덱스와 설정을 그대로 재사용하며, 별도 Dense 검색기가 전체 catalog를 독립적으로 검색합니다.
- Dense 모델은 `facebook/contriever-msmarco` (attention-mask mean pooling, raw inner product) 또는 `sentence-transformers/msmarco-MiniLM-L12-cos-v5` (mean pooling + L2 normalization) 중 선택합니다.
- Dense catalog embeddings are cached under `cache/hybrid_dense/`; cache files are local and excluded from Git.
- BM25 Top-500과 Dense Top-500을 합친 뒤 `alpha / BM25_rank + (1-alpha) / dense_rank`로 결합하고, Hybrid Top-50만 사전학습 `cross-encoder/ms-marco-MiniLM-L6-v2`로 재정렬합니다.
- Validation에서는 BM25 Top-50 → Cross-Encoder와 Hybrid Top-50 → 같은 Cross-Encoder를 함께 비교하고, 후보 Recall과 정답 유입/이탈 수, 단계별 시간을 출력합니다.
- 기본값은 `alpha=0.2`, BM25/Dense 후보 각 500개, Cross-Encoder 후보 50개입니다. Dense 모델은 노트북의 `DENSE_MODEL_KEY`로 바꿀 수 있습니다.
- 추가 fine-tuning과 ANN은 사용하지 않습니다. Cross-Encoder는 한 query당 다섯 리뷰를 구분자로 연결한 단일 입력과 상품 텍스트를 쌍으로 채점합니다.

## Embedding cache

모든 cache는 로컬 `cache/` 아래에 저장되며 `.gitignore`에 포함되어 Git에 커밋되지 않습니다.

- `cache/hybrid_dense/`: Hybrid pipeline의 모델별 전체 catalog dense vectors. Contriever와 MiniLM L12는 pooling/정규화 설정을 별도로 기록합니다.
- `cache/biencoder/`: zero-shot Bi-Encoder catalog vectors (pooling mode별 cache 분리)와 fine-tuned Bi-Encoder의 고정된 encoder CLS vectors. Fine-tuning 중에는 encoder 가중치가 바뀌므로 cache를 사용하지 않고, 학습 완료 후 inference cache를 생성합니다.

Catalog cache는 작은 batch 단위로 생성해 GPU 메모리에 전체 catalog embedding을 한꺼번에 올리지 않습니다. Fine-tuning 중에는 encoder 가중치가 바뀌므로 stale item embedding cache를 사용하지 않습니다. 학습이 끝난 뒤 고정된 가중치로 inference cache를 생성합니다.

## Experiment tracking

각 실험은 `experiments/runs/<run_id>/`에 별도 디렉터리를 생성하고 다음 파일을 저장합니다.

- `config.json`: 실험 설정과 실행 환경 정보
- `log.txt`: 진행 로그
- `metrics.json`: validation metric
- `predictions.csv`: validation query별 ranked predictions
- `summary.json`: 실행 상태와 요약

`experiments/registry.csv`와 `experiments/registry.jsonl`에는 run 요약이 누적됩니다. 모델 checkpoint와 대규모 embedding 파일은 저장소에 포함하지 않습니다.

## 실행 방법

1. 저장소를 실행 환경에 clone하거나 최신 변경사항을 pull합니다.
2. 프로젝트 root에서 `main.ipynb`를 엽니다.
3. 위에서부터 실행합니다. Bi-Encoder LTR은 BM25 baseline 및 Shared BM25 candidates 셀을 먼저 실행해야 합니다.
4. 마지막 Submission 섹션에서 `SUBMISSION_METHOD`를 선택해 test prediction을 생성합니다.

Test prediction 생성은 마지막 Submission 셀에서만 수행합니다.
