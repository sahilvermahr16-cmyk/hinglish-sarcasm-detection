"""
Train one model for sarcasm detection on MixSarc (Bangla-English sentences).

Steps
1. Read the settings from configs/config_mixsarc.yaml and the model name from the terminal.
2. Stage 1: train the pretrained model on English headlines (data/processed/train.csv)
   and save it. Skipped with --no_english.
3. Stage 2: for each fold k = 0..4 of data/processed_mixsarc/train.csv:
   start from the English model (or the pretrained model), train on the other 4 folds,
   then predict fold k (out-of-fold) and the test set.
4. Report macro F1, accuracy and the F1 of the sarcastic class (with precision and recall):
   for each fold, for all out-of-fold predictions together (OOF), and for the test set.
   The test prediction is the average of the 5 fold models.
5. Save the results to results/mixsarc/.

Run from the project folder:
    python src/train_mixsarc.py --model xlm-roberta-base

Optional settings for one run (config_mixsarc.yaml is not changed):
    --lr 3e-5        use this learning rate instead of the config value
    --seed 7         use this seed instead of the config value
    --no_english     skip Stage 1 and fine-tune the pretrained model on MixSarc only
If any option is given, the result files get the settings in their name,
e.g. results/mixsarc/xlm-roberta-base_lr2e-05_seed42_no_english_summary.csv
"""

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

CONFIG_PATH = Path("configs/config_mixsarc.yaml")
ENGLISH_FILE = Path("data/processed/train.csv")   # English headlines (Stage 1)
MIXSARC_DIR = Path("data/processed_mixsarc")      # made by prepare_data_mixsarc.py
MODELS_DIR = Path("models/mixsarc")
RESULTS_DIR = Path("results/mixsarc")

ENGLISH_TEXT = "headline"
ENGLISH_LABEL = "is_sarcastic"
TEXT = "sentence"
LABEL = "sarcastic"
N_FOLDS = 5
# Sarcasm F1 of Banglish-BERT in the MixSarc paper (Alam et al., 2026).
# Their test split is not published, so this comparison is only approximate.
PAPER_SARCASM_F1 = 0.3938


def read_settings():
    """Read config_mixsarc.yaml, add the model name, and apply any options given in the terminal."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Hugging Face model name")
    parser.add_argument("--lr", type=float, default=None, help="learning rate for this run")
    parser.add_argument("--seed", type=int, default=None, help="seed for this run")
    parser.add_argument("--no_english", action="store_true", help="skip Stage 1 (English)")
    args = parser.parse_args()

    with open(CONFIG_PATH, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["model"] = args.model
    cfg["learning_rate"] = float(cfg["learning_rate"])

    if args.lr is not None:
        cfg["learning_rate"] = args.lr
    if args.seed is not None:
        cfg["seed"] = args.seed
    cfg["no_english"] = args.no_english

    # Name used for result files and model folders.
    # No options given: the model name (e.g. xlm-roberta-base).
    # Any option given: settings added (e.g. xlm-roberta-base_lr2e-05_seed42_no_english).
    name = args.model.replace("/", "_")  # google/muril-base-cased -> google_muril-base-cased
    if args.lr is not None or args.seed is not None or args.no_english:
        name += f"_lr{cfg['learning_rate']:g}_seed{cfg['seed']}"
        if args.no_english:
            name += "_no_english"
    cfg["run_name"] = name
    return cfg


def load_data(cfg):
    """Read the English headlines (only if Stage 1 runs) and the MixSarc train and test files."""
    english = None if cfg["no_english"] else pd.read_csv(ENGLISH_FILE)
    train = pd.read_csv(MIXSARC_DIR / "train.csv")  # MixSarc sentences + 'fold' column
    test = pd.read_csv(MIXSARC_DIR / "test.csv")    # MixSarc sentences
    return english, train, test


def tokenize(df, text_col, label_col, tokenizer, max_length):
    """Turn sentences into token ids. Returns a Hugging Face Dataset."""
    data = Dataset.from_dict({
        "text": df[text_col].fillna("").astype(str).tolist(),
        "labels": df[label_col].astype(int).tolist(),
    })

    def encode(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    return data.map(encode, batched=True, remove_columns=["text"])


def compute_metrics(labels, probs, threshold=0.5):
    """A sentence is sarcastic if its probability > threshold.
    Returns macro F1, accuracy, and F1 / precision / recall of the sarcastic class (label 1)."""
    preds = (probs > threshold).astype(int)
    return {
        "macro_f1": f1_score(labels, preds, average="macro"),
        "accuracy": accuracy_score(labels, preds),
        "sarc_f1": f1_score(labels, preds, pos_label=1),
        "sarc_precision": precision_score(labels, preds, pos_label=1, zero_division=0),
        "sarc_recall": recall_score(labels, preds, pos_label=1, zero_division=0),
    }


def make_trainer(cfg, model, train_data, epochs, collator, work_dir):
    """The Hugging Face Trainer runs the training loop (batches, loss, weight updates)."""
    args = TrainingArguments(
        output_dir=str(work_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=cfg["batch_size"],
        learning_rate=float(cfg["learning_rate"]),
        seed=cfg["seed"],
        fp16=torch.cuda.is_available(),  # half precision on GPU: less memory, faster
        save_strategy="no",               # no checkpoints during training
        logging_steps=50,                 # print the loss every 50 steps
        report_to="none",                 # no online logging tools
    )
    return Trainer(model=model, args=args, train_dataset=train_data, data_collator=collator)


def predict_probs(trainer, data):
    """Probability of 'sarcastic' (label 1) for every row."""
    logits = trainer.predict(data).predictions
    probs = torch.softmax(torch.tensor(logits, dtype=torch.float32), dim=-1)
    return probs[:, 1].numpy()


def free_gpu():
    """Release GPU memory after a model is no longer needed."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def train_english(cfg, english_df, tokenizer, collator, english_dir, work_dir):
    """Stage 1: train once on all English headlines and save the model."""
    set_seed(cfg["seed"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model"], num_labels=2, dtype=torch.float32
    )
    train_data = tokenize(english_df, ENGLISH_TEXT, ENGLISH_LABEL, tokenizer, cfg["max_length"])

    trainer = make_trainer(cfg, model, train_data, cfg["epochs_english"], collator, work_dir)
    trainer.train()
    trainer.save_model(str(english_dir))

    del model, trainer
    free_gpu()


def train_mixsarc_folds(cfg, train_df, test_df, tokenizer, collator, start_from, work_dir):
    """Stage 2: 5-fold fine-tuning on MixSarc.
    Every fold starts from the same model: the English model (normal run)
    or the pretrained model (--no_english)."""
    oof_probs = np.zeros(len(train_df))             # one probability per train row
    test_probs = np.zeros((N_FOLDS, len(test_df)))  # one row of test probabilities per fold
    fold_scores = []                                # one dict of scores per fold

    test_data = tokenize(test_df, TEXT, LABEL, tokenizer, cfg["max_length"])

    for k in range(N_FOLDS):
        print(f"\n--- Fold {k} ---")
        set_seed(cfg["seed"])

        is_valid = (train_df["fold"] == k).to_numpy()  # True for rows in fold k
        train_part = train_df[~is_valid]                # the other 4 folds
        valid_part = train_df[is_valid]                 # fold k

        model = AutoModelForSequenceClassification.from_pretrained(
            start_from, num_labels=2, dtype=torch.float32
        )
        train_data = tokenize(train_part, TEXT, LABEL, tokenizer, cfg["max_length"])
        valid_data = tokenize(valid_part, TEXT, LABEL, tokenizer, cfg["max_length"])

        trainer = make_trainer(cfg, model, train_data, cfg["epochs_mixsarc"], collator, work_dir)
        trainer.train()

        oof_probs[is_valid] = predict_probs(trainer, valid_data)
        test_probs[k] = predict_probs(trainer, test_data)

        scores = compute_metrics(valid_part[LABEL].to_numpy(), oof_probs[is_valid])
        fold_scores.append(scores)
        print(f"Fold {k}: macro F1 = {scores['macro_f1']:.4f}, "
              f"sarcastic F1 = {scores['sarc_f1']:.4f}, accuracy = {scores['accuracy']:.4f}")

        del model, trainer
        free_gpu()

    return oof_probs, test_probs, fold_scores


def summarize(cfg, fold_scores, train_df, oof_probs, test_df, test_probs):
    """Fold scores (mean and std), scores of all OOF predictions together,
    and test scores from the average of the 5 fold models."""
    mean_probs = test_probs.mean(axis=0)
    oof = compute_metrics(train_df[LABEL].to_numpy(), oof_probs)
    test = compute_metrics(test_df[LABEL].to_numpy(), mean_probs)

    fold_macro = [s["macro_f1"] for s in fold_scores]
    fold_sarc = [s["sarc_f1"] for s in fold_scores]
    summary = {
        "model": cfg["model"],
        "fold_macro_f1_mean": np.mean(fold_macro),
        "fold_macro_f1_std": np.std(fold_macro, ddof=1),  # sample standard deviation over 5 folds
        "fold_sarc_f1_mean": np.mean(fold_sarc),
        "fold_sarc_f1_std": np.std(fold_sarc, ddof=1),
    }
    for k, s in enumerate(fold_scores):
        summary[f"fold_{k}_macro_f1"] = s["macro_f1"]
        summary[f"fold_{k}_sarc_f1"] = s["sarc_f1"]
    for key, value in oof.items():
        summary[f"oof_{key}"] = value
    for key, value in test.items():
        summary[f"test_{key}"] = value
    for key in ["max_length", "batch_size", "learning_rate", "epochs_english", "epochs_mixsarc", "seed"]:
        summary[key] = cfg[key]
    summary["english_stage"] = not cfg["no_english"]

    print("\n===== Results =====")
    print(f"Model: {cfg['model']}")
    print(f"5-fold macro F1:     {summary['fold_macro_f1_mean']:.4f} +/- {summary['fold_macro_f1_std']:.4f}")
    print(f"5-fold sarcastic F1: {summary['fold_sarc_f1_mean']:.4f} +/- {summary['fold_sarc_f1_std']:.4f}")
    print(f"OOF  macro F1: {oof['macro_f1']:.4f} | sarcastic F1: {oof['sarc_f1']:.4f}")
    print(f"Test macro F1: {test['macro_f1']:.4f} | sarcastic F1: {test['sarc_f1']:.4f} "
          f"(precision {test['sarc_precision']:.4f}, recall {test['sarc_recall']:.4f}) | "
          f"accuracy: {test['accuracy']:.4f}")
    print(f"Paper Banglish-BERT sarcasm F1: {PAPER_SARCASM_F1} (different test split)")
    return summary, mean_probs


def save_results(name, summary, train_df, oof_probs, test_df, test_probs, mean_probs):
    """Save the summary, the out-of-fold probabilities and the test probabilities."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([summary]).to_csv(RESULTS_DIR / f"{name}_summary.csv", index=False)

    oof = pd.DataFrame({
        "fold": train_df["fold"],
        LABEL: train_df[LABEL],
        "prob": oof_probs,
    })
    oof.to_csv(RESULTS_DIR / f"{name}_oof_probs.csv", index_label="row")

    test = pd.DataFrame({LABEL: test_df[LABEL]})
    for k in range(N_FOLDS):
        test[f"prob_fold_{k}"] = test_probs[k]
    test["prob_mean"] = mean_probs
    test.to_csv(RESULTS_DIR / f"{name}_test_probs.csv", index_label="row")


def main():
    cfg = read_settings()
    name = cfg["run_name"]
    english_dir = MODELS_DIR / name / "english"
    work_dir = MODELS_DIR / name / "trainer_tmp"

    print(f"Model: {cfg['model']}")
    print(f"Run name: {name}")
    print(f"Learning rate: {cfg['learning_rate']:g} | Seed: {cfg['seed']} | "
          f"English stage: {'no' if cfg['no_english'] else 'yes'} | Max length: {cfg['max_length']}")
    if torch.cuda.is_available():
        print(f"Device: GPU ({torch.cuda.get_device_name(0)})")
    else:
        print("Device: CPU (no GPU found, training will be very slow)")

    english_df, train_df, test_df = load_data(cfg)
    english_rows = "skipped" if english_df is None else len(english_df)
    print(f"Rows: English {english_rows}, MixSarc train {len(train_df)}, MixSarc test {len(test_df)}")

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
    collator = DataCollatorWithPadding(tokenizer)  # pads each batch to its longest sentence

    if cfg["no_english"]:
        print("\n===== Stage 1: skipped (--no_english) =====")
        start_from = cfg["model"]  # pretrained model straight from Hugging Face
    else:
        print("\n===== Stage 1: English training =====")
        train_english(cfg, english_df, tokenizer, collator, english_dir, work_dir)
        start_from = english_dir

    print("\n===== Stage 2: MixSarc fine-tuning (5 folds) =====")
    oof_probs, test_probs, fold_scores = train_mixsarc_folds(
        cfg, train_df, test_df, tokenizer, collator, start_from, work_dir
    )

    summary, mean_probs = summarize(cfg, fold_scores, train_df, oof_probs, test_df, test_probs)
    save_results(name, summary, train_df, oof_probs, test_df, test_probs, mean_probs)
    print(f"\nSaved results to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
