# Big Data Analysis — Final Project

고려대학교 빅데이터 분석(2026-2R) Final Project

## 실행 순서

1. `main.ipynb`를 프로젝트 루트에서 열고 셀을 위에서부터 실행합니다.
2. Setup에서 데이터와 실행 환경을 준비합니다.
3. TF-IDF와 BM25 baseline을 실행합니다.
4. Bi-Encoder LTR 및 Late Interaction LTR 셀에서 `OBJECTIVE` / `LI_OBJECTIVE`를 선택해 학습·검증합니다. 선택 가능한 목적함수는 `pointwise`, `pairwise`, `listwise`입니다.
5. 마지막 Submission 셀에서 `SUBMISSION_METHOD`를 선택하고 실행합니다.

Fine-tuned 모델은 BM25 Top-K 후보를 재정렬하므로 BM25 셀을 먼저 실행해야 합니다.

## 결과 확인

- **Validation 성능:** 각 실험 셀의 출력에서 `Recall@10`을 확인합니다.
- **실험 기록:** `experiments/runs/<run_id>/`에 설정, 로그, metrics, predictions가 저장됩니다.
- **제출 파일:** Submission 셀 실행 후 프로젝트 루트에 `2022320319_final.csv`가 생성됩니다.

## 실험 구성

| 실험 | 방식 |
|---|---|
| TF-IDF | 전체 catalog lexical retrieval |
| BM25 | 전체 catalog lexical retrieval |
| Bi-Encoder LTR | BM25 후보를 fine-tuned Contriever로 재정렬 |
| Late Interaction LTR | BM25 후보를 fine-tuned Contriever의 token-level MaxSim으로 재정렬 |

## 프로젝트 구조

- `main.ipynb`: 실험 실행 및 제출
- `data/`: 데이터
- `scripts/`: 검색 모델, 학습, 평가 및 제출 코드
- `experiments/runs/`: 실험 결과 기록
- `cache/`: 로컬 임베딩 캐시 (Git 제외)

모델 checkpoint와 임베딩 캐시는 저장소에 포함하지 않습니다.
