"""
Prepare the MixSarc (Bangla-English) sarcasm data.

Steps
1. Read data/mixsarc/MixSarc.csv (sentences with 4 labels: humorous, sarcastic, offensive, vulgar).
2. Drop empty sentences.
3. Clean the text: only extra spaces are removed. Every other character
   (curly quotes, emoticons, strikethrough) is kept, because some of them carry meaning.
4. Drop label conflicts: a sentence whose copies have different 'sarcastic' labels.
   Every copy of such a sentence is removed.
5. Drop duplicate sentences: keep the first copy only.
   Sentences are compared in lowercase, with extra spaces removed.
6. Split: 15% test and 85% train, stratified on the 'sarcastic' label.
7. Train: add a 'fold' column (0-4) for stratified 5-fold cross-validation.
8. Save CSV files to data/processed_mixsarc/ and a log of row counts to results/.

The original file data/mixsarc/MixSarc.csv is only read, never changed.

Run from the project folder:
    python src/prepare_data_mixsarc.py
"""
from pathlib import Path
import re

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

RAW_FILE = Path("data/mixsarc/MixSarc.csv")
OUT_DIR = Path("data/processed_mixsarc")
RESULTS_DIR = Path("results")
TEST_SIZE = 0.15
N_FOLDS = 5
SEED = 42

TEXT = "sentence"
LABEL = "sarcastic"
ALL_LABELS = ["humorous", "sarcastic", "offensive", "vulgar"]


def clean_text(text):
    """Remove extra spaces only. Every other character is kept as it is."""
    return re.sub(r"\s+", " ", str(text)).strip()


def match_key(text):
    """Key used to compare sentences for duplicates and label conflicts."""
    return clean_text(text).lower()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(RAW_FILE)
    log = []

    def note(step, before, after):
        log.append({"step": step, "rows_before": before,
                    "rows_after": after, "removed": before - after})
        print(f"{step:42s} {before:6d} -> {after:6d}  (removed {before - after})")

    df = raw.copy()
    n = len(df)

    # ---------- drop empty sentences ----------
    df = df[df[TEXT].notna() & (df[TEXT].astype(str).str.strip() != "")]
    note("drop empty sentences", n, len(df))
    n = len(df)

    # ---------- clean text (keep the original in sentence_raw) ----------
    df[f"{TEXT}_raw"] = df[TEXT]
    df[TEXT] = df[TEXT].map(clean_text)
    df["key"] = df[TEXT].map(match_key)

    # ---------- drop label conflicts ----------
    labels_per_key = df.groupby("key")[LABEL].nunique()
    conflict_keys = set(labels_per_key[labels_per_key > 1].index)
    df = df[~df["key"].isin(conflict_keys)]
    note(f"drop label conflicts ({len(conflict_keys)} sentences)", n, len(df))
    n = len(df)

    # ---------- drop duplicate sentences ----------
    df = df[~df["key"].duplicated(keep="first")]
    note("drop duplicate sentences", n, len(df))
    df = df.reset_index(drop=True)

    # ---------- split: 15% test, 85% train ----------
    train, test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[LABEL], random_state=SEED
    )
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)

    # ---------- stratified 5 folds on train ----------
    train["fold"] = -1
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fold, (_, val_idx) in enumerate(skf.split(train, train[LABEL])):
        train.loc[val_idx, "fold"] = fold

    # ---------- safety checks ----------
    assert df["key"].is_unique, "every sentence must appear only once"
    assert df.groupby("key")[LABEL].nunique().max() == 1, "a label conflict is left"
    assert len(train) + len(test) == len(df), "rows were lost in the split"
    assert not (set(train["key"]) & set(test["key"])), "train and test share sentences"
    assert train["fold"].between(0, N_FOLDS - 1).all(), "every train row needs a fold"

    # ---------- summary ----------
    print("\nLabel counts after cleaning:")
    for name, part in [("train", train), ("test", test)]:
        counts = part[LABEL].value_counts().sort_index().to_dict()
        print(f"  {name:6s} rows={len(part):6d}  labels={counts}  "
              f"sarcastic={100 * part[LABEL].mean():.1f}%")
    print("\nTrain rows per fold (label 0 / label 1):")
    print(train.groupby("fold")[LABEL].value_counts().unstack().to_string())

    # ---------- save ----------
    columns = [TEXT] + ALL_LABELS + [f"{TEXT}_raw"]
    train[columns + ["fold"]].to_csv(OUT_DIR / "train.csv", index=False, encoding="utf-8")
    test[columns].to_csv(OUT_DIR / "test.csv", index=False, encoding="utf-8")
    pd.DataFrame(log).to_csv(RESULTS_DIR / "mixsarc_data_cleaning_log.csv", index=False)
    print(f"\nSaved: {OUT_DIR / 'train.csv'}, {OUT_DIR / 'test.csv'}")
    print(f"Saved: {RESULTS_DIR / 'mixsarc_data_cleaning_log.csv'}")


if __name__ == "__main__":
    main()
