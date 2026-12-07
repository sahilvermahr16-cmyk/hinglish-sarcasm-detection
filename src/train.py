"""
Train one model for sarcasm detection on Hinglish headlines.

Steps
1. Read the settings from configs/config.yaml and the model name from the terminal.
2. Stage 1: train the pretrained model on English headlines (train.csv) and save it.
3. Stage 2: for each fold k = 0..4 of finetune.csv:
   start from the English model, train on the other 4 folds (Hinglish),
   then predict fold k (out-of-fold) and the test set.
4. Report fold F1 (mean and std) and test macro F1 / accuracy.
   The test prediction is the average of the 5 fold models.
5. Save the results to results/.

Run from the project folder:
    python src/train.py --model distilbert-base-uncased

Optional settings for one run (config.yaml is not changed):
    --lr 3e-5        use this learning rate instead of the config value
    --seed 7         use this seed instead of the config value
    --no_english     skip Stage 1 and fine-tune the pretrained model on Hinglish only
If any option is given, the result files get the settings in their name,
e.g. results/xlm-roberta-base_lr3e-05_seed42_summary.csv
"""

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

CONFIG_PATH = Path("configs/config.yaml")
DATA_DIR = Path("data/processed")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")

LABEL = "is_sarcastic"
N_FOLDS = 5
PAPER_F1 = 0.84  # best DistilBERT test F1 in the paper (Majumder & Sen, 2026)


def read_settings():
    """Read config.yaml, add the model name, and apply any options given in the terminal."""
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
    # No options given: same name as before (e.g. xlm-roberta-base).
    # Any option given: settings added (e.g. xlm-roberta-base_lr3e-05_seed42).
    name = args.model.replace("/", "_")  # google/muril-base-cased -> google_muril-base-cased
    if args.lr is not None or args.seed is not None or args.no_english:
        name += f"_lr{cfg['learning_rate']:g}_seed{cfg['seed']}"
        if args.no_english:
            name += "_hinglish_only"
    cfg["run_name"] = name
    return cfg


def load_data():
    """Read the three cleaned CSV files made by prepare_data.py."""
    train = pd.read_csv(DATA_DIR / "train.csv")        # English headlines
    finetune = pd.read_csv(DATA_DIR / "finetune.csv")  # Hinglish headlines + 'fold' column
    test = pd.read_csv(DATA_DIR / "test.csv")          # Hinglish headlines
    return train, finetune, test


def tokenize(df, text_col, tokenizer, max_length):
    """Turn headlines into token ids. Returns a Hugging Face Dataset."""
    data = Dataset.from_dict({
        "text": df[text_col].fillna("").astype(str).tolist(),
        "labels": df[LABEL].astype(int).tolist(),
    })

    def encode(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    return data.map(encode, batched=True, remove_columns=["text"])


def compute_metrics(labels, probs, threshold=0.5):
    """Macro F1 and accuracy. A headline is sarcastic if its probability > threshold."""
    preds = (probs > threshold).astype(int)
    f1 = f1_score(labels, preds, average="macro")
    acc = accuracy_score(labels, preds)
    return f1, acc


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


def train_english(cfg, train_df, tokenizer, collator, english_dir, work_dir):
    """Stage 1: train once on all English headlines and save the model."""
    set_seed(cfg["seed"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model"], num_labels=2, dtype=torch.float32
    )
    train_data = tokenize(train_df, "headline", tokenizer, cfg["max_length"])

    trainer = make_trainer(cfg, model, train_data, cfg["epochs_english"], collator, work_dir)
    trainer.train()
    trainer.save_model(str(english_dir))

    del model, trainer
    free_gpu()


def train_hinglish_folds(cfg, finetune_df, test_df, tokenizer, collator, start_from, work_dir):
    """Stage 2: 5-fold fine-tuning on Hinglish.
    Every fold starts from the same model: the English model (normal run)
    or the pretrained model (--no_english)."""
    oof_probs = np.zeros(len(finetune_df))          # one probability per fine-tuning row
    test_probs = np.zeros((N_FOLDS, len(test_df)))  # one row of test probabilities per fold
    fold_f1 = []

    test_data = tokenize(test_df, "cm_headline", tokenizer, cfg["max_length"])

    for k in range(N_FOLDS):
        print(f"\n--- Fold {k} ---")
        set_seed(cfg["seed"])

        is_valid = (finetune_df["fold"] == k).to_numpy()  # True for rows in fold k
        train_part = finetune_df[~is_valid]                # the other 4 folds
        valid_part = finetune_df[is_valid]                 # fold k

        model = AutoModelForSequenceClassification.from_pretrained(
            start_from, num_labels=2, dtype=torch.float32
        )
        train_data = tokenize(train_part, "cm_headline", tokenizer, cfg["max_length"])
        valid_data = tokenize(valid_part, "cm_headline", tokenizer, cfg["max_length"])

        trainer = make_trainer(cfg, model, train_data, cfg["epochs_hinglish"], collator, work_dir)
        trainer.train()

        oof_probs[is_valid] = predict_probs(trainer, valid_data)
        test_probs[k] = predict_probs(trainer, test_data)

        f1, acc = compute_metrics(valid_part[LABEL].to_numpy(), oof_probs[is_valid])
        fold_f1.append(f1)
        print(f"Fold {k}: macro F1 = {f1:.4f}, accuracy = {acc:.4f}")

        del model, trainer
        free_gpu()

    return oof_probs, test_probs, fold_f1


def summarize(cfg, fold_f1, test_df, test_probs):
    """Fold F1 mean and std, and test scores from the average of the 5 fold models."""
    mean_probs = test_probs.mean(axis=0)
    test_f1, test_acc = compute_metrics(test_df[LABEL].to_numpy(), mean_probs)

    summary = {
        "model": cfg["model"],
        "fold_f1_mean": np.mean(fold_f1),
        "fold_f1_std": np.std(fold_f1, ddof=1),  # sample standard deviation over the 5 folds
    }
    for k, f1 in enumerate(fold_f1):
        summary[f"fold_{k}_f1"] = f1
    summary["test_macro_f1"] = test_f1
    summary["test_accuracy"] = test_acc
    for key in ["max_length", "batch_size", "learning_rate", "epochs_english", "epochs_hinglish", "seed"]:
        summary[key] = cfg[key]
    summary["english_stage"] = not cfg["no_english"]

    print("\n===== Results =====")
    print(f"Model: {cfg['model']}")
    print(f"5-fold F1: {summary['fold_f1_mean']:.4f} +/- {summary['fold_f1_std']:.4f}")
    print(f"Test macro F1: {test_f1:.4f} | Test accuracy: {test_acc:.4f}")
    print(f"Paper DistilBERT test F1: {PAPER_F1}")
    return summary, mean_probs


def save_results(name, summary, finetune_df, oof_probs, test_df, test_probs, mean_probs):
    """Save the summary, the out-of-fold probabilities and the test probabilities."""
    RESULTS_DIR.mkdir(exist_ok=True)

    pd.DataFrame([summary]).to_csv(RESULTS_DIR / f"{name}_summary.csv", index=False)

    oof = pd.DataFrame({
        "fold": finetune_df["fold"],
        LABEL: finetune_df[LABEL],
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
          f"English stage: {'no' if cfg['no_english'] else 'yes'}")
    if torch.cuda.is_available():
        print(f"Device: GPU ({torch.cuda.get_device_name(0)})")
    else:
        print("Device: CPU (no GPU found, training will be very slow)")

    train_df, finetune_df, test_df = load_data()
    print(f"Rows: train {len(train_df)}, finetune {len(finetune_df)}, test {len(test_df)}")

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
    collator = DataCollatorWithPadding(tokenizer)  # pads each batch to its longest headline

    if cfg["no_english"]:
        print("\n===== Stage 1: skipped (--no_english) =====")
        start_from = cfg["model"]  # pretrained model straight from Hugging Face
    else:
        print("\n===== Stage 1: English training =====")
        train_english(cfg, train_df, tokenizer, collator, english_dir, work_dir)
        start_from = english_dir

    print("\n===== Stage 2: Hinglish fine-tuning (5 folds) =====")
    oof_probs, test_probs, fold_f1 = train_hinglish_folds(
        cfg, finetune_df, test_df, tokenizer, collator, start_from, work_dir
    )

    summary, mean_probs = summarize(cfg, fold_f1, test_df, test_probs)
    save_results(name, summary, finetune_df, oof_probs, test_df, test_probs, mean_probs)
    print(f"\nSaved results to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
