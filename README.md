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

Run directory는 `experiments/runs/<run_id>/`에 생성되며, config, metrics, summary, log, predictions를 저장할 수 있습니다. Checkpoints와 embeddings는 이 tracking system에서 저장하지 않는 것을 원칙으로 합니다.

현재 experiment tracking helper는 기반 구현 단계이며, 기존 retrieval/training 코드와 통합한 실행 및 end-to-end 검증은 아직 진행되지 않았습니다.

## Git ignore
Generated predictions, logs, local model/embedding artifacts, and submission files are excluded according to `.gitignore`. Lightweight configs, metrics, summaries, and registries can be reviewed and committed as appropriate.

## 실행 방법
Notebook에서 필요한 라이브러리를 설치하고 `main.ipynb`를 실행하세요. 디렉터리 구조를 임의로 변경하지 마세요.
