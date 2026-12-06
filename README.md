# 20262R0136DATA30400

고려대학교 빅데이터 분석(2026-2R) Final Project

## 프로젝트 구성

- `main.ipynb`: Setup → TF-IDF → BM25 → Zero-shot Bi-Encoder → Fine-tuned Bi-Encoder → Fine-tuned Late Interaction → Multi-stage Pipeline → Submission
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
| Fine-tuned Bi-Encoder | BM25 Top-K 후보를 fine-tuned Contriever로 재정렬 | Full Transformer fine-tuning |
| Fine-tuned Late Interaction | BM25 Top-K 후보를 token-level MaxSim으로 재정렬 | Full Transformer fine-tuning |
| Multi-stage Hybrid → Trained Cross-Encoder | BM25 Top-500 + full-catalog Bi-Encoder Top-500 → weighted RRF Top-50 → fine-tuned Cross-Encoder Top-10 | selectable pretrained/fine-tuned Bi-Encoder + mandatory Cross-Encoder fine-tuning |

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

## Fine-tuned Late Interaction

- Base model: `facebook/contriever-msmarco`
- Query: 다섯 리뷰를 `[SEP]`로 연결한 단일 문자열
- Scoring: query token별 document token MaxSim을 계산한 뒤 query token 축으로 평균
- LTR objectives: `pointwise`, `pairwise`, `listwise`, `multiple_negatives`
- Negative strategies: `in_batch`, `bm25_hard`
- Token-level document embeddings are cached locally in `cache/lateinteraction_ltr/` for validation and submission inference.

## Multi-stage Pipeline

The pipeline has a strict two-stage structure:

1. **Candidate generation**
   - BM25 retrieves Top-500 from the full catalog.
   - A Bi-Encoder independently retrieves Top-500 from the full catalog.
   - Choose the Bi-Encoder source in the notebook: `pretrained` (e.g. Contriever) or `fine_tuned` (a saved checkpoint from the Bi-Encoder LTR experiment).
   - Weighted Reciprocal Rank Fusion (RRF) merges both rankings into Top-50.
2. **Trained Cross-Encoder reranking**
   - The pretrained base `cross-encoder/ms-marco-MiniLM-L6-v2` is always fine-tuned on training-split candidate pairs. The gold item is inserted into each training candidate list if candidate generation missed it; validation candidates are never gold-injected.
   - The fine-tuned checkpoint is selected by validation Recall@10 and saved under `experiments/runs/<run_id>/cross_encoder_checkpoint/`.
   - Submission loads that saved fine-tuned checkpoint and reranks the BM25 + Bi-Encoder fused candidates. It never silently falls back to the original pretrained Cross-Encoder.

The existing Bi-Encoder LTR training function already saves its Transformer weights, tokenizer, and `training_metadata.json` under `experiments/runs/<run_id>/checkpoint/`. The Multi-stage notebook cell can use the current `BEST_LTR_CHECKPOINT` or discover the latest complete checkpoint with `find_latest_ltr_checkpoint()`. The fine-tuned Bi-Encoder candidate path uses the same joined-five-reviews representation and mean pooling used during its training; the pretrained path retains independent review encoding.

Notebook controls include `HYBRID_BIENCODER_SOURCE`, `HYBRID_BIENCODER_MODEL_KEY`, `HYBRID_BIENCODER_CHECKPOINT`, BM25/Dense/Fusion candidate budgets, RRF alpha, Cross-Encoder epochs, learning rate, batch size, max length, negatives per query, and the hard-negative fraction. Dense item embeddings are cached locally under `cache/multistage_dense/`; the cache fingerprint includes the actual fine-tuned checkpoint files and tokenizer/config metadata. Catalog embeddings remain on CPU and full-catalog scoring is performed in bounded chunks to reduce GPU memory pressure. Cross-Encoder reranking also tokenizes and scores candidate pairs in batches instead of materializing the full pair list.

Cross-Encoder training mixes high-ranked hard negatives with randomly sampled lower-ranked candidates. The BCE positive weight is computed from the actual positive/negative pair counts. Validation metrics include an RRF-alpha sweep (0.0 through 1.0) so candidate-generation weights can be compared without retraining the Cross-Encoder. Checkpoint metadata records the candidate-generation configuration; submission refuses to silently load a checkpoint trained with incompatible Bi-Encoder or candidate settings.

## Experiment tracking

Each experiment run is recorded under `experiments/runs/<run_id>/` with configuration, logs, metrics, predictions, and a run summary.

Model checkpoints and large embedding caches are not committed to the repository. Local caches are stored under `cache/` and excluded from Git.

## 실행 방법

1. 저장소를 실행 환경에 clone하거나 최신 변경사항을 pull합니다.
2. 프로젝트 root에서 `main.ipynb`를 엽니다.
3. 위에서부터 실행합니다. Fine-tuned Bi-Encoder, Late Interaction 및 Multi-stage Pipeline은 BM25 baseline을 먼저 실행해야 합니다.
4. Bi-Encoder fine-tuning 셀을 실행하면 모델 checkpoint가 `experiments/runs/<run_id>/checkpoint/`에 저장됩니다.
5. Multi-stage Pipeline 셀에서 `HYBRID_BIENCODER_SOURCE`를 `pretrained` 또는 `fine_tuned`로 선택하고, Cross-Encoder 학습 설정을 조정합니다.
6. Multi-stage 셀 실행 후 마지막 Submission 섹션에서 `SUBMISSION_METHOD="hybrid_crossencoder"`를 선택하면 저장된 fine-tuned Cross-Encoder로 test predictions를 생성합니다.
