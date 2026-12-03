# 20262R0136DATA30400

고려대학교 빅데이터 분석(2026-2R) final project

## 실행 환경 및 프로젝트 구조
- 프로젝트 root에서 `main.ipynb`를 실행합니다.
- 데이터 파일은 `data/`에 위치합니다.
- 공통 코드와 retrieval 모듈은 `scripts/`에 위치합니다.

## 유지하는 실험
- TF-IDF
- BM25 (기본 scoring method 및 variant 비교)
- Bi-Encoder (pretrained, without fine-tuning)
- Bi-Encoder (fine-tuning; pointwise / pairwise / listwise)

## Experiment tracking
실험 관리 기반은 `scripts/experiment/`에 있습니다. `ExperimentRun`은 run directory, config snapshot, log, metrics, summary, predictions를 관리합니다.

Run directory는 `experiments/runs/<run_id>/`에 생성됩니다. 모델 checkpoint와 대규모 임베딩은 Git에 커밋하지 않습니다.

- `cache/biencoder/`: zero-shot catalog embeddings와 fine-tuned Bi-Encoder의 frozen CLS representations를 로컬에 저장합니다.
- `cache/`는 `.gitignore`에 포함되어 GitHub에 업로드되지 않습니다.

현재 노트북과 Python 모듈은 TF-IDF부터 Bi-Encoder까지의 실험만 유지합니다. CrossEncoder, Late Interaction, ANN 및 multi-stage 관련 코드는 제거했습니다.

## 실행 방법
Notebook에서 필요한 라이브러리를 설치하고 `main.ipynb`를 실행하세요.
