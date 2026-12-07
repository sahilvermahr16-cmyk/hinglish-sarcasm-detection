"""
Prepare the Hinglish sarcasm data.

Steps
1. Read the three raw Excel files from data/.
2. Clean the text in every split with the same rule (ftfy + extra spaces).
3. Fine-tuning and train only: drop empty rows, drop duplicate headlines,
   and drop headlines that also appear in the test set (leakage).
   Train also drops headlines that appear in the fine-tuning set, because
   every fine-tuning row is used once as validation in cross-validation.
4. Test: clean the text only. No rows are removed, so it stays the paper's test set.
5. Fine-tuning: add a 'fold' column (0-4) for stratified 5-fold cross-validation.
6. Save CSV files to data/processed/ and a log of row counts to results/.

Run from the project folder:
    python src/prepare_data.py
"""
from pathlib import Path
import re

import pandas as pd
from ftfy import fix_text
from sklearn.model_selection import StratifiedKFold

RAW_DIR = Path("data")
OUT_DIR = Path("data/processed")
RESULTS_DIR = Path("results")
N_FOLDS = 5
SEED = 42

RAW_FILES = {
    "train": "training_data_english.xlsx",
    "finetune": "fine-tuning_data_hinglish.xlsx",
    "test": "testing_data_hinglish.xlsx",
}
TEXT_COLUMNS = ["headline", "cm_headline"]
LABEL = "is_sarcastic"


def clean_text(text):
    """Same rule for every split: fix broken encoding, then collapse extra spaces."""
    if pd.isna(text):
        return text
    text = fix_text(str(text))
    return re.sub(r"\s+", " ", text).strip()


def match_key(text):
    """Key used to compare headlines for duplicates and leakage."""
    return clean_text(text).lower()


def clean_split(df):
    """Clean the text columns, and keep the original text in *_raw columns."""
    df = df.copy()
    for col in TEXT_COLUMNS:
        if col in df.columns:
            df[f"{col}_raw"] = df[col]
            df[col] = df[col].map(clean_text)
    return df


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    raw = {name: pd.read_excel(RAW_DIR / fname) for name, fname in RAW_FILES.items()}
    log = []

    def note(split, step, before, after):
        log.append({"split": split, "step": step, "rows_before": before,
                    "rows_after": after, "removed": before - after})
        print(f"{split:9s} {step:32s} {before:6d} -> {after:6d}  (removed {before - after})")

    # ---------- test: clean text only ----------
    test = clean_split(raw["test"])
    note("test", "clean text (no rows removed)", len(raw["test"]), len(test))
    test_keys = set(test["headline"].map(match_key))

    processed = {"test": test}

    # ---------- fine-tuning first, then train ----------
    for name in ["finetune", "train"]:
        df = raw[name]
        n = len(df)

        text_cols = [c for c in TEXT_COLUMNS if c in df.columns]
        df = df.dropna(subset=text_cols)
        note(name, "drop empty text", n, len(df))
        n = len(df)

        df = clean_split(df)

        keys = df["headline"].map(match_key)
        df = df[~keys.duplicated(keep="first")]
        note(name, "drop duplicate headlines", n, len(df))
        n = len(df)

        keys = df["headline"].map(match_key)
        df = df[~keys.isin(test_keys)]
        note(name, "drop headlines found in test", n, len(df))
        n = len(df)

        if name == "train":
            finetune_keys = set(processed["finetune"]["headline"].map(match_key))
            keys = df["headline"].map(match_key)
            df = df[~keys.isin(finetune_keys)]
            note(name, "drop headlines found in finetune", n, len(df))

        processed[name] = df.reset_index(drop=True)

    # ---------- stratified 5 folds on fine-tuning ----------
    finetune = processed["finetune"]
    finetune["fold"] = -1
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fold, (_, val_idx) in enumerate(skf.split(finetune, finetune[LABEL])):
        finetune.loc[val_idx, "fold"] = fold

    # ---------- safety checks ----------
    assert len(processed["test"]) == len(raw["test"]), "test rows must not change"
    for name in ["train", "finetune"]:
        overlap = set(processed[name]["headline"].map(match_key)) & test_keys
        assert not overlap, f"{name} still shares headlines with test"
        assert processed[name]["cm_headline" if name == "finetune" else "headline"].notna().all()
    train_keys = set(processed["train"]["headline"].map(match_key))
    assert not (train_keys & set(finetune["headline"].map(match_key))), "train shares headlines with finetune"
    assert finetune["fold"].between(0, N_FOLDS - 1).all(), "every fine-tuning row needs a fold"

    # ---------- summary ----------
    print("\nLabel counts after cleaning:")
    for name, df in processed.items():
        counts = df[LABEL].value_counts().sort_index().to_dict()
        print(f"  {name:9s} rows={len(df):6d}  labels={counts}")
    print("\nFine-tuning rows per fold (label 0 / label 1):")
    print(finetune.groupby("fold")[LABEL].value_counts().unstack().to_string())

    # ---------- save ----------
    for name, df in processed.items():
        df.to_csv(OUT_DIR / f"{name}.csv", index=False, encoding="utf-8")
    pd.DataFrame(log).to_csv(RESULTS_DIR / "data_cleaning_log.csv", index=False)
    print(f"\nSaved: {', '.join(str(OUT_DIR / f'{n}.csv') for n in processed)}")
    print(f"Saved: {RESULTS_DIR / 'data_cleaning_log.csv'}")


if __name__ == "__main__":
    main()
