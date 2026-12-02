# 20262R0136DATA30400

고려대학교 빅데이터 분석(2026-2R) final project

## 실행 환경 및 프로젝트 구조
- 프로젝트 root에서 `main.ipynb`를 실행합니다.
- 데이터 파일은 `data/`에 위치합니다.
- 공통 코드와 retrieval/training 모듈은 `scripts/`에 위치합니다.

## Experiment tracking
실험 관리 기반은 `scripts/experiment/`에 있습니다.

- `ExperimentRun`: Run directory 생성, config snapshot, 실행 lifecycle 및 registry 기록
- `logger.py`: console 및 run별 `log.txt` logging, JSON/CSV artifact 기록 helper
- `registry.py`: `registry.csv`와 `registry.jsonl` 누적 기록

Run directory는 `experiments/runs/<run_id>/`에 생성되며, config, metrics, summary, log, predictions를 저장할 수 있습니다. 모델 checkpoint는 저장하지 않습니다. 단, Bi-Encoder 상품 임베딩과 학습 완료된 Late Interaction 모델의 상품 token 임베딩은 재사용을 위해 로컬 `cache/`에 저장할 수 있습니다.

- `cache/biencoder/`: 정규화된 상품 임베딩을 FP16으로 저장합니다.
- `cache/lateinteraction/`: 학습 완료된 encoder 가중치 fingerprint별로 상품 token 임베딩을 SQLite에 FP16으로 저장합니다. Query token 임베딩은 매번 새로 계산하며, 학습 중에는 캐시를 사용하지 않습니다.
- `cache/`는 `.gitignore`에 포함되어 GitHub에 업로드되지 않습니다.

캐시 생성 및 재사용은 실제 실행 환경에서 확인해야 합니다.

## Git ignore
Generated predictions, logs, local model/embedding artifacts, and submission files are excluded according to `.gitignore`. Lightweight configs, metrics, summaries, and registries can be reviewed and committed as appropriate.

## 실행 방법
Notebook에서 필요한 라이브러리를 설치하고 `main.ipynb`를 실행하세요. 디렉터리 구조를 임의로 변경하지 마세요.
