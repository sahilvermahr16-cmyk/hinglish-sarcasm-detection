"""
Combine the top 3 models into one ensemble and report the final results.

No training here. The script only reads the predictions that train.py saved in results/.

Steps
1. For each model, average the probabilities of its 3 seeds (42, 7, 123).
   This is done for the OOF predictions (fine-tuning data) and for the test predictions.
2. Try 3 ways to combine the 3 models, using the OOF predictions only:
   (a) simple average, threshold 0.5
   (b) simple average, best threshold between 0.30 and 0.70
   (c) weighted average (weights in steps of 0.1), best threshold
   Keep the simplest way whose OOF F1 is within 0.002 (0.2 points) of the best one.
3. Apply the chosen way to the test predictions once: macro F1, accuracy, confusion matrix.
4. Bootstrap (1000 resamples of the test set): 95% confidence interval of test F1,
   and paired comparisons of the ensemble with our DistilBERT run and with each single model.
5. Test F1 without the 47 test headlines that were not translated (cm_headline = headline).
6. Save results/final_results.csv and results/ensemble_test_probs.csv.

Run from the project folder:
    python src/ensemble.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

RESULTS_DIR = Path("results")
FINETUNE_PATH = Path("data/processed/finetune.csv")
TEST_PATH = Path("data/processed/test.csv")
LABEL = "is_sarcastic"

# Result-file names of the 3 seeds of each model, at its best learning rate (Step E1).
# Files without settings in the name used the config values (lr 2e-5, seed 42).
MODELS = {
    "mDeBERTa-v3 (lr 2e-5, 3 seeds)": [
        "microsoft_mdeberta-v3-base",  # seed 42
        "microsoft_mdeberta-v3-base_lr2e-05_seed7",
        "microsoft_mdeberta-v3-base_lr2e-05_seed123",
    ],
    "IndicBERT v2 (lr 3e-5, 3 seeds)": [
        "ai4bharat_IndicBERTv2-MLM-only_lr3e-05_seed42",
        "ai4bharat_IndicBERTv2-MLM-only_lr3e-05_seed7",
        "ai4bharat_IndicBERTv2-MLM-only_lr3e-05_seed123",
    ],
    "XLM-R (lr 2e-5, 3 seeds)": [
        "xlm-roberta-base",  # seed 42
        "xlm-roberta-base_lr2e-05_seed7",
        "xlm-roberta-base_lr2e-05_seed123",
    ],
}
BASELINE = ("DistilBERT (our run, lr 2e-5, seed 42)", ["distilbert-base-uncased"])

# Paper (Majumder & Sen, 2026), same test set:
# DistilBERT confusion matrix, and the best LLM (Llama 3.1 few-shot).
PAPER_TP, PAPER_FN, PAPER_FP, PAPER_TN = 909, 263, 115, 1057
PAPER_LLM_F1, PAPER_LLM_ACC = 0.60, 0.6229

# Thresholds 0.30 ... 0.70, ordered by distance from 0.5 so that ties go to the one nearest 0.5.
THRESHOLDS = sorted(np.round(np.arange(0.30, 0.701, 0.01), 2), key=lambda t: abs(t - 0.5))
MARGIN = 0.002  # a more complex option must beat a simpler one by at least this much on OOF
N_BOOTSTRAP = 1000
SEED = 42


def macro_f1(labels, probs, threshold=0.5):
    """Macro F1. A headline is sarcastic if its probability > threshold."""
    preds = (probs > threshold).astype(int)
    return f1_score(labels, preds, average="macro")


def load_seed_average(prefixes, kind, labels):
    """Average the probabilities of the seed runs. kind is 'oof' or 'test'.
    Every file must have the same rows (same labels, same order) as the data file."""
    column = "prob" if kind == "oof" else "prob_mean"  # prob_mean = average of the 5 fold models
    probs = []
    for prefix in prefixes:
        df = pd.read_csv(RESULTS_DIR / f"{prefix}_{kind}_probs.csv")
        assert (df[LABEL].to_numpy() == labels).all(), f"rows do not match: {prefix}_{kind}"
        probs.append(df[column].to_numpy())
    return np.mean(probs, axis=0)


def best_threshold(labels, probs):
    """Threshold with the highest macro F1 (ties go to the one nearest 0.5)."""
    best_t, best_f1 = 0.5, -1.0
    for t in THRESHOLDS:
        f1 = macro_f1(labels, probs, t)
        if f1 > best_f1:
            best_t, best_f1 = t, f1
    return best_t, best_f1


def weight_grid(step=10):
    """All weights for 3 models in steps of 0.1 that add up to 1, e.g. (0.5, 0.3, 0.2)."""
    for a in range(step + 1):
        for b in range(step + 1 - a):
            yield (a / step, b / step, (step - a - b) / step)


def choose_ensemble(labels, model_probs):
    """Try options (a), (b), (c) on the OOF predictions.
    Return all options and the simplest one within MARGIN of the best OOF F1."""
    stacked = np.column_stack(model_probs)  # one column per model
    equal = (1 / 3, 1 / 3, 1 / 3)
    average = stacked.mean(axis=1)

    options = [{
        "option": "(a) simple average, threshold 0.5",
        "weights": equal, "threshold": 0.5,
        "oof_f1": macro_f1(labels, average, 0.5),
    }]

    t, f1 = best_threshold(labels, average)
    options.append({
        "option": "(b) simple average, tuned threshold",
        "weights": equal, "threshold": t, "oof_f1": f1,
    })

    best = None
    for w in weight_grid():
        t, f1 = best_threshold(labels, stacked @ np.array(w))
        if best is None or f1 > best["oof_f1"]:
            best = {"option": "(c) weighted average, tuned threshold",
                    "weights": w, "threshold": t, "oof_f1": f1}
    options.append(best)

    top = max(o["oof_f1"] for o in options)
    chosen = next(o for o in options if o["oof_f1"] >= top - MARGIN)  # options are in order of simplicity
    return options, chosen


def bootstrap_f1(labels, preds, samples):
    """Macro F1 on each bootstrap sample of the test set (samples = rows of indices)."""
    return np.array([f1_score(labels[idx], preds[idx], average="macro") for idx in samples])


def describe_test(labels, preds, samples, untranslated):
    """Test scores of one set of predictions."""
    scores = bootstrap_f1(labels, preds, samples)
    low, high = np.percentile(scores, [2.5, 97.5])
    keep = ~untranslated
    return {
        "test_macro_f1": f1_score(labels, preds, average="macro"),
        "test_accuracy": accuracy_score(labels, preds),
        "ci95_low": low,
        "ci95_high": high,
        "test_f1_without_untranslated": f1_score(labels[keep], preds[keep], average="macro"),
    }, scores


def paired_comparison(name_a, scores_a, name_b, scores_b):
    """Difference of test F1 between two systems on the same bootstrap samples."""
    diff = scores_a - scores_b
    low, high = np.percentile(diff, [2.5, 97.5])
    print(f"{name_a} vs {name_b}: mean difference {diff.mean():+.4f}, "
          f"95% CI [{low:+.4f}, {high:+.4f}], {name_a} higher in {(diff > 0).mean():.1%} of samples")


def main():
    y_oof = pd.read_csv(FINETUNE_PATH)[LABEL].to_numpy()
    test_df = pd.read_csv(TEST_PATH)
    y_test = test_df[LABEL].to_numpy()
    untranslated = (test_df["cm_headline"].str.strip().str.lower()
                    == test_df["headline"].str.strip().str.lower()).to_numpy()
    print(f"OOF rows: {len(y_oof)} | Test rows: {len(y_test)} | "
          f"untranslated test rows: {untranslated.sum()}")

    # Same bootstrap samples for every system, so comparisons are paired.
    rng = np.random.default_rng(SEED)
    samples = rng.integers(0, len(y_test), size=(N_BOOTSTRAP, len(y_test)))

    rows = []

    # Paper's DistilBERT, from its confusion matrix (F1 of each class = 2TP / (2TP + FP + FN)).
    f1_sarcastic = 2 * PAPER_TP / (2 * PAPER_TP + PAPER_FP + PAPER_FN)
    f1_not = 2 * PAPER_TN / (2 * PAPER_TN + PAPER_FN + PAPER_FP)
    total = PAPER_TP + PAPER_FN + PAPER_FP + PAPER_TN
    rows.append({"system": "DistilBERT (paper)",
                 "test_macro_f1": (f1_sarcastic + f1_not) / 2,
                 "test_accuracy": (PAPER_TP + PAPER_TN) / total})
    rows.append({"system": "Best LLM (paper, Llama 3.1 few-shot)",
                 "test_macro_f1": PAPER_LLM_F1, "test_accuracy": PAPER_LLM_ACC})

    # 1. Seed averages, and each model alone (threshold 0.5).
    oof, test, boot = {}, {}, {}
    for name, prefixes in [BASELINE] + list(MODELS.items()):
        oof[name] = load_seed_average(prefixes, "oof", y_oof)
        test[name] = load_seed_average(prefixes, "test", y_test)
        scores, boot[name] = describe_test(y_test, (test[name] > 0.5).astype(int), samples, untranslated)
        rows.append({"system": name, "oof_macro_f1": macro_f1(y_oof, oof[name]),
                     "threshold": 0.5, **scores})

    # 2. Choose how to combine the 3 models, on OOF only.
    model_names = list(MODELS)
    options, chosen = choose_ensemble(y_oof, [oof[m] for m in model_names])
    print("\n===== Ensemble options (OOF only) =====")
    for o in options:
        mark = "  <- chosen" if o is chosen else ""
        print(f"{o['option']:40s} weights {tuple(round(w, 2) for w in o['weights'])} "
              f"threshold {o['threshold']:.2f} OOF F1 {o['oof_f1']:.4f}{mark}")
        if o is not chosen:
            rows.append({"system": f"Ensemble {o['option']} (not chosen)", "oof_macro_f1": o["oof_f1"],
                         "threshold": o["threshold"], "weights": str(tuple(round(w, 2) for w in o["weights"]))})

    # 3. Apply the chosen way to the test set, once.
    weights = np.array(chosen["weights"])
    ens_test = np.column_stack([test[m] for m in model_names]) @ weights
    ens_pred = (ens_test > chosen["threshold"]).astype(int)
    scores, boot["ensemble"] = describe_test(y_test, ens_pred, samples, untranslated)
    rows.append({"system": f"Ensemble {chosen['option']} (chosen)", "oof_macro_f1": chosen["oof_f1"],
                 "threshold": chosen["threshold"], "weights": str(tuple(round(w, 2) for w in chosen["weights"])),
                 **scores})

    tn, fp, fn, tp = confusion_matrix(y_test, ens_pred).ravel()
    print("\n===== Ensemble on the test set =====")
    print(f"Macro F1 {scores['test_macro_f1']:.4f} | Accuracy {scores['test_accuracy']:.4f} | "
          f"95% CI [{scores['ci95_low']:.4f}, {scores['ci95_high']:.4f}]")
    print(f"Without the {untranslated.sum()} untranslated headlines: "
          f"macro F1 {scores['test_f1_without_untranslated']:.4f}")
    print(f"Confusion matrix   ensemble: TP {tp}, FN {fn}, FP {fp}, TN {tn}")
    print(f"                   paper:    TP {PAPER_TP}, FN {PAPER_FN}, FP {PAPER_FP}, TN {PAPER_TN}")

    # 4. Paired comparisons on the same bootstrap samples.
    print("\n===== Paired bootstrap comparisons (test F1) =====")
    for name in [BASELINE[0]] + model_names:
        paired_comparison("Ensemble", boot["ensemble"], name, boot[name])

    # 5. Save.
    table = pd.DataFrame(rows)
    columns = ["system", "oof_macro_f1", "test_macro_f1", "test_accuracy", "ci95_low", "ci95_high",
               "test_f1_without_untranslated", "threshold", "weights"]
    table = table.reindex(columns=columns)
    table.to_csv(RESULTS_DIR / "final_results.csv", index=False, float_format="%.4f")

    out = pd.DataFrame({"row": np.arange(len(y_test)), LABEL: y_test, "untranslated": untranslated})
    for m in model_names:
        out[f"prob_{m.split(' (')[0]}"] = test[m]
    out["ensemble_prob"] = ens_test
    out["ensemble_pred"] = ens_pred
    out.to_csv(RESULTS_DIR / "ensemble_test_probs.csv", index=False)

    print("\n===== Final table =====")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.round(4).to_string(index=False))
    print(f"\nSaved {RESULTS_DIR / 'final_results.csv'} and {RESULTS_DIR / 'ensemble_test_probs.csv'}")


if __name__ == "__main__":
    main()
