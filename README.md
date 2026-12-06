# 20262R0136DATA30400

고려대학교 빅데이터 분석(2026-2R) Final Project

## 프로젝트 구성

- `main.ipynb`: Setup → TF-IDF → BM25 → Zero-shot Bi-Encoder → Fine-tuned Bi-Encoder → Fine-tuned Late Interaction → BM25 + Contriever Hybrid + Cross-Encoder → Submission
- `data/`: catalog, train, test 데이터
- `scripts/`: retrieval 모델, 학습 루프, 평가, 데이터 및 제출 유틸리티
- `scripts/experiment/`: 실험별 설정·로그·metric·prediction 기록
- `experiments/runs/`: 실행된 실험 결과

## 유지하는 실험

| 방법 | 검색 / 재정렬 방식 | 학습 |
|---|---|---|
| TF-IDF | 전체 catalog lexical retrieval | 없음 |
| BM25 | 전체 catalog lexical retrieval | 없음 |
| Zero-shot Bi-Encoder | pretrained embedding 기반 전체 catalog retrieval | 없음 |
| Fine-tuned Bi-Encoder | BM25 Top-K 후보를 fine-tuned Contriever로 재정렬 | Full Transformer fine-tuning |\n| Fine-tuned Late Interaction | BM25 Top-K 후보를 token-level MaxSim으로 재정렬 | Full Transformer fine-tuning |\n| Hybrid + Cross-Encoder | BM25 Top-500 ∪ full-catalog Contriever Top-500 → weighted RRF Top-50 → pretrained Cross-Encoder Top-10 | Dense / Cross-Encoder 모두 zero-shot |

## Fine-tuned Bi-Encoder

- Base model: `facebook/contriever-msmarco`
- Query: 다섯 리뷰를 `[SEP]`로 연결한 단일 문자열
- Pooling: attention-mask mean pooling + L2 normalization
- Similarity: cosine similarity (logit scale 20)
- Projection head: 없음. Transformer encoder 전체를 직접 fine-tune합니다.
- LTR objectives: `pointwise`, `pairwise`, `listwise`
- Contrastive baseline: `multiple_negatives` (MNRL)
- Negative strategies:
  - `in_batch`: 같은 batch의 다른 positive item들을 negative로 사용합니다. 중복 positive item ID는 false negative가 되지 않도록 positive mask에 함께 표시합니다.
  - `bm25_hard`: 각 training query에 대해 BM25 Top-K 후보에서 정답을 제외한 hard negatives를 샘플링합니다.
- Notebook controls: `OBJECTIVE`, `NEGATIVE_STRATEGY`, `NEGATIVES_PER_QUERY`, `HARD_NEGATIVE_CANDIDATE_K`, `EPOCHS`, `BATCH_SIZE`, `LEARNING_RATE`.
- 기본값은 현재 검증된 contrastive baseline을 재현하도록 `OBJECTIVE="multiple_negatives"`, `NEGATIVE_STRATEGY="in_batch"`, 5 epochs, batch size 64, learning rate `3e-5`, max length 512, warmup ratio 6%, AMP, `drop_last=True`입니다.
- BM25-hard-negative 전략을 선택하면 training split의 BM25 candidate pool을 별도로 생성합니다. Validation candidate pool은 학습 전략과 무관하게 동일하게 유지하여 공정하게 비교합니다.
- 학습 중에는 encoder가 매 optimizer step 업데이트되므로 stale embedding cache를 사용하지 않습니다. Transformer forward는 `ENCODE_BATCH_SIZE` 단위로 나눠 activation peak를 제한합니다. 학습 완료 후 encoder/tokenizer checkpoint는 `experiments/runs/<run_id>/checkpoint/`에 저장됩니다. Inference에서는 후보 Item embedding을 FP16 디스크 캐시(`cache/biencoder_ltr/`)에 저장하고 동일 checkpoint 및 텍스트에 대해 Validation/Submission에서 재사용합니다.

## Hybrid retrieval + Cross-Encoder

- Sparse branch: reuse the existing `BM25Retriever` and its index/settings unchanged.
- Dense branch: full-catalog `facebook/contriever-msmarco` retrieval. The five reviews are encoded independently with attention-mask mean pooling, L2 normalization, and exact inner-product scoring.
- Candidate generation: BM25 Top-500 + Dense Top-500 → weighted RRF Top-50, using `alpha/rank_bm25 + (1-alpha)/rank_dense`. The notebook sweeps alpha 0.2 / 0.5 / 0.8.
- Reranking: pretrained `cross-encoder/ms-marco-MiniLM-L6-v2`, original ranking head, no fine-tuning. Five reviews are joined into one query; product title appears first in the product text; max sequence length is 256. CE score alone determines final Top-10.
- Validation compares BM25 Top-50 → CE and Hybrid Top-50 → the same CE model. Retrieval, cache preparation, model loading, and reranking times are reported separately.
- Dense item embeddings are persisted as FP16 under `cache/hybrid_dense/`; metadata records the ordered `catalog_ids` and model/preprocessing fingerprint. Cache files are git-ignored.
- Ranked candidates, alpha-sweep results, CE outputs, metrics, and timings are stored under `experiments/runs/<run_id>/`.

This is a zero-shot first implementation. Dense fine-tuning is intentionally kept separate until the hybrid candidate-generation and reranking baseline has been evaluated.
 
## Experiment tracking

각 fine-tuning 실행은 `experiments/runs/<run_id>/`에 다음 정보를 기록합니다.

- `config.json`: objective, negative strategy, 학습 설정 및 실행 환경
- `log.txt`: 진행 로그
- `metrics.json`: validation metric
- `predictions.csv`: validation query별 ranked predictions
- `summary.json`: 실행 상태와 요약

Model checkpoint와 대규모 embedding cache는 저장소에 포함하지 않습니다. Local caches are stored under `cache/` and excluded from Git.

## 실행 방법

1. 저장소를 실행 환경에 clone하거나 최신 변경사항을 pull합니다.
2. 프로젝트 root에서 `main.ipynb`를 엽니다.
3. 위에서부터 실행합니다. Fine-tuned Bi-Encoder는 BM25 baseline을 먼저 실행해야 합니다.
4. Fine-tuning 셀에서 objective와 negative strategy를 선택합니다.
5. 마지막 Submission 섹션에서 `SUBMISSION_METHOD`를 선택해 test predictions를 생성합니다.
