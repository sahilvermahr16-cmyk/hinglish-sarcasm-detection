# Sarcasm Detection in Code-Mixed Hinglish Headlines

This project tests whether multilingual encoder models (not LLMs) detect sarcasm in code-mixed Hinglish news headlines better than the DistilBERT model and the LLMs reported in Majumder and Sen, *Small Wins Big* ([arXiv:2602.21933](https://arxiv.org/abs/2602.21933)).

The full report, with every step and the reason for it, is in [`report/report.pdf`](report/report.pdf).

## Results

Hinglish test set (2,344 headlines):

| System | Macro F1 | Accuracy |
|---|---|---|
| Best LLM in the paper (Llama 3.1, few-shot) | 0.600 | 0.623 |
| DistilBERT in the paper | 0.838 | 0.839 |
| DistilBERT, my run of the same model | 0.831 | 0.831 |
| Single model with the highest test F1: IndicBERT v2 (3 seeds) | 0.891 | 0.891 |
| **Ensemble: mDeBERTa-v3 + IndicBERT v2 + XLM-R (3 seeds each)** | **0.904** | **0.904** |

How the models were trained:

- Two stages, as in the paper: first on the English headlines, then on the Hinglish headlines.
- 5-fold cross-validation on the Hinglish fine-tuning data. Every choice (model, learning rate, decision threshold, how to combine the models) was made on the out-of-fold predictions, never on the test set.
- The final system averages the predicted probabilities of 3 models × 3 seeds × 5 folds and uses a decision threshold of 0.33.

## Data

The data comes from the paper's Hugging Face dataset [BM2002/Hinglish-CodeMixed-News-Headlines](https://huggingface.co/datasets/BM2002/Hinglish-CodeMixed-News-Headlines). It is not included in this repository. Download these three files into a folder named `data/`:

- `training_data_english.xlsx`
- `fine-tuning_data_hinglish.xlsx`
- `testing_data_hinglish.xlsx`

## Files

| File | What it does |
|---|---|
| `check_data.py` | First look at the three data files: shape, columns and labels |
| `notebooks/01_data_checks.ipynb` | Data checks: missing values, duplicates, overlaps, broken characters, scripts, length |
| `src/prepare_data.py` | Cleaning, leakage removal and the 5 folds; writes `data/processed/` |
| `configs/config.yaml` | Training settings shared by every model |
| `src/download_models.py` | Downloads the five models in advance |
| `src/train.py` | Two-stage training and 5-fold validation for one model; options `--lr`, `--seed`, `--no_english` |
| `src/ensemble.py` | Seed averaging, ensemble, threshold, bootstrap confidence intervals; writes `results/final_results.csv` |
| `results/` | Saved predictions and summary of every run |
| `report/` | The report (`report.pdf`) and its LaTeX source |

## How to run

Install the libraries:

```
python -m venv .venv
.venv\Scripts\activate
pip install torch transformers datasets accelerate pandas scikit-learn pyyaml ftfy openpyxl sentencepiece protobuf
```

On Linux or macOS, activate with `source .venv/bin/activate`. For GPU training, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org).

**Reproduce the final numbers from the saved predictions** (no training needed):

```
python src/ensemble.py
```

**Train everything again.** First prepare the data, then train the runs that the ensemble uses. The multilingual models need a GPU with more than 4 GB of memory (I used a 16 GB NVIDIA T4 on Google Colab and Kaggle).

```
python src/prepare_data.py

python src/train.py --model distilbert-base-uncased

python src/train.py --model microsoft/mdeberta-v3-base
python src/train.py --model microsoft/mdeberta-v3-base --seed 7
python src/train.py --model microsoft/mdeberta-v3-base --seed 123

python src/train.py --model ai4bharat/IndicBERTv2-MLM-only --lr 3e-5
python src/train.py --model ai4bharat/IndicBERTv2-MLM-only --lr 3e-5 --seed 7
python src/train.py --model ai4bharat/IndicBERTv2-MLM-only --lr 3e-5 --seed 123

python src/train.py --model xlm-roberta-base
python src/train.py --model xlm-roberta-base --seed 7
python src/train.py --model xlm-roberta-base --seed 123

python src/ensemble.py
```

Each training run saves its predictions in `results/`. The trained fold models are not saved, to keep the disk use small.
