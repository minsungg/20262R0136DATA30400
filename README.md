# 20262R0136DATA30400

고려대학교 빅데이터 분석(2026-2R) final project

## 실행 환경 및 프로젝트 구조
- 프로젝트 root에서 `main.ipynb`를 실행합니다.
- 데이터 파일은 `data/`에 위치합니다.
- 공통 코드와 retrieval 모듈은 `scripts/`에 위치합니다.

## Query representation
각 query의 5개 리뷰를 하나의 문자열로 합치지 않고 독립된 입력으로 처리합니다. 모든 retrieval 모델(TF-IDF, BM25, zero-shot Bi-Encoder, fine-tuned Bi-Encoder)은 각 item에 대한 리뷰별 점수를 계산한 뒤, 점수가 높은 상위 N개를 평균하여 최종 순위를 결정합니다. `REVIEW_AGGREGATION_TOP_N`에서 N을 1~5로 설정하며, 기본값 1은 최댓값, 5는 다섯 리뷰 전체 평균과 같습니다.

BM25는 두 집계 모드를 지원합니다.
- `exact`: 리뷰마다 전체 catalog의 BM25 점수를 계산한 뒤 item별 상위 N개 점수를 평균합니다.
- `candidate`: 리뷰별 Top-C 후보의 합집합을 만든 뒤, 후보에 포함되지 않은 리뷰의 점수는 0으로 간주하고 상위 N개 점수를 평균합니다. 더 빠르지만 근사 방식입니다.

노트북의 `BM25_AGGREGATION_MODE`에서 선택할 수 있으며, BM25 grid 실험은 두 모드를 모두 비교합니다.

## 유지하는 실험
- TF-IDF
- BM25 (기본 scoring method 및 variant 비교)
- Bi-Encoder (pretrained, without fine-tuning)
- Late Interaction (frozen token embeddings; BM25 Top-50 MaxSim reranking)
- Late Interaction LTR (token-level MaxSim fine-tuning; pointwise / pairwise / listwise; projection-only or full Transformer fine-tuning)
- Bi-Encoder (fine-tuning; pointwise / pairwise / listwise; head-only or full Transformer fine-tuning)

## Experiment tracking
실험 관리 기반은 `scripts/experiment/`에 있습니다. `ExperimentRun`은 run directory, config snapshot, log, metrics, summary, predictions를 관리합니다.

Run directory는 `experiments/runs/<run_id>/`에 생성됩니다. 모델 checkpoint와 대규모 임베딩은 Git에 커밋하지 않습니다.

- `cache/biencoder/`: zero-shot catalog embeddings와 fine-tuned Bi-Encoder의 frozen CLS representations를 로컬에 저장합니다.
- `cache/late_interaction/`: frozen Late Interaction baseline의 token embeddings를 SQLite에 저장합니다. 전용 notebook 셀에서 catalog 전체를 사전 생성하며, Query token embeddings는 요청 시 계산합니다.
- `cache/late_interaction_ltr/`: fine-tuned Late Interaction 모델의 projected token embeddings를 SQLite에 저장합니다. 캐시 파일명은 학습 완료 후 encoder와 projection의 가중치 fingerprint로 구분되므로, 서로 다른 학습 결과의 임베딩이 섞이지 않습니다. 학습 중에는 encoder 또는 projection이 바뀌므로 item embedding cache를 사용하지 않습니다.
- `cache/biencoder/`: zero-shot catalog embeddings와 fine-tuned Bi-Encoder의 frozen CLS representations를 로컬에 저장합니다. Bi-Encoder full Transformer fine-tuning에서는 학습 중 캐시를 사용하지 않습니다.

LTR 노트북 설정의 `TRAIN_ENCODER`로 학습 범위를 선택합니다. 기본값 `False`는 기존처럼 projection head만 학습하며, `True`는 Transformer 전체와 projection head를 함께 fine-tuning합니다. Full fine-tuning에서는 `ENCODER_LEARNING_RATE`를 별도로 지정할 수 있습니다.
- `cache/`는 `.gitignore`에 포함되어 GitHub에 업로드되지 않습니다.

Late Interaction fine-tuning은 별도 `scripts/late_interaction_ltr.py` 모듈에서 구현합니다. 기존 frozen baseline과 동일하게 BM25 Top-50 후보를 재정렬하지만, 학습 시에는 query-token별 MaxSim 점수에 pointwise / pairwise / listwise ranking loss를 적용합니다. `LI_LTR_TRAIN_ENCODER`로 projection layer만 학습하거나 Transformer 전체를 fine-tuning할 수 있습니다. fine-tuning 실험 셀은 Bi-Encoder LTR 셀에서 생성한 `train_hard_candidates`와 `val_candidates`를 재사용하므로, 해당 셀을 먼저 실행해야 합니다. CrossEncoder 및 ANN 관련 코드는 제거했습니다.

## 실행 방법
Notebook에서 필요한 라이브러리를 설치하고 `main.ipynb`를 실행하세요.
