# Big Data Analysis — Final Project

고려대학교 빅데이터 분석(2026-2R) Final Project

> **IMPORTANT — HOW TO RUN THIS PROJECT**
>
> The results are reproduced by running **`main.ipynb` from top to bottom**, not by running the final submission cell on its own.
>
> 1. Download the three competition data files and put them in `data/` (see below).
> 2. Open `main.ipynb` in the repository root and run the notebook cells **in their original order**, starting from Setup. Do not skip the BM25 section: the neural reranking experiments depend on its Top-200 candidate pools.
> 3. To reproduce a fine-tuned neural result, run the corresponding training cell first. **Model checkpoints and embedding caches are not included in this GitHub repository**, so a fresh clone does not contain the artifacts needed to skip training.
> 4. After the required experiment cells have completed, go to the final Submission section, choose `SUBMISSION_METHOD`, and run its final cell to create the CSV.
>
> Fine-tuning and neural inference are computationally intensive; a CUDA-enabled GPU is strongly recommended. Running on CPU may be very slow. If a cell fails, check that the preceding cells completed successfully and that the data files are in the expected locations before rerunning it.

## Reproducing the Results

### 1. Environment

Use Python with Jupyter Notebook. Install the project dependencies from the first setup cell in `main.ipynb`:

```bash
pip install torch transformers bm25s scikit-learn numpy tqdm
```

A CUDA-enabled GPU is recommended for fine-tuning and neural retrieval. The code automatically uses CUDA when available and otherwise falls back to CPU. Install the PyTorch build that matches your CUDA environment if GPU execution is required.

### 2. Data

Download the competition data from the Kaggle *Big Data Analysis Final Project 1* competition. Place the following files in the repository's `data/` directory:

```text
data/
├── catalog.json
├── train_gold.json
└── test_queries.json
```

The notebook validates the expected dataset sizes and schema during setup (50,000 catalog items, 20,000 labeled training queries, and 19,858 test queries). Each query must contain five reviews.

### 3. Run the Experiments

Open `main.ipynb` from the repository root and execute the cells in order. For a clean reproduction, restart the kernel first and use **Run All** (or run each cell sequentially); do not start from the Submission section:

1. **Setup:** install dependencies, load and validate the data, and create the train/validation split.
2. **TF-IDF and BM25:** run the sparse retrieval baselines.
3. **Bi-Encoder LTR:** select `OBJECTIVE` (`pointwise`, `pairwise`, or `listwise`) and run fine-tuning and validation.
4. **Late Interaction LTR:** select `LI_OBJECTIVE` and run fine-tuning and validation.
5. **Submission:** set `SUBMISSION_METHOD` and execute the final cell to generate test predictions.

Run the BM25 baseline before either fine-tuned model: neural reranking uses its Top-200 candidates. The default submission method is the fine-tuned listwise Bi-Encoder (`biencoder_ltr`).

### 4. Reproducibility and Artifacts

- The random seed is fixed to **42** for Python, NumPy, and PyTorch. The labeled training data is split into **18,000 training** and **2,000 validation** queries using a deterministic shuffled holdout.
- Both neural LTR models use `facebook/contriever-msmarco` as the pretrained encoder, full-encoder fine-tuning without a projection head, batch size **64**, maximum sequence length **512**, **5 epochs**, learning rate **1e-4**, and warmup ratio **0.06** by default. The objective can be changed in the notebook.
- Review-level scores are aggregated using the top **2** reviews by default. BM25 uses the Lucene implementation with `k1=1.5` and `b=0.75`; the neural rerankers use BM25 Top-200 candidate pools.
- Each experiment writes its configuration, log, metrics, and validation predictions to `experiments/runs/<run_id>/`. The configuration records the Git commit when available.
- Model checkpoints and embedding caches are intentionally excluded from Git. To reproduce a fine-tuned run from a fresh clone, rerun its training cell; the submission cell loads a saved local checkpoint from `experiments/runs/`.
- The notebook generates test predictions only in the final Submission section. The default output is `2022320319_final.csv` in the repository root.

Exact numerical results may vary across hardware, CUDA/PyTorch versions, and nondeterministic GPU operations. The seed and fixed validation split make the experiment setup repeatable, but do not guarantee bit-for-bit identical training results.

## Results

- **Validation performance:** check `Recall@10` in each experiment cell.
- **Experiment records:** `experiments/runs/<run_id>/` contains each run's configuration, logs, metrics, and predictions.
- **Submission file:** `2022320319_final.csv`.

## Experiment Overview

| Experiment | Method |
|---|---|
| TF-IDF | Full-catalog lexical retrieval |
| BM25 | Full-catalog lexical retrieval |
| Bi-Encoder LTR | Rerank BM25 candidates with fine-tuned Contriever |
| Late Interaction LTR | Rerank BM25 candidates with token-level MaxSim |

## Project Structure

- `main.ipynb`: experiment execution and submission
- `data/`: competition data
- `scripts/`: retrieval, training, evaluation, and submission code
- `experiments/runs/`: experiment records
- `cache/`: local embedding cache (excluded from Git)

Model checkpoints and embedding caches are not included in the repository.
