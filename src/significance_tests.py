"""
Significance tests on the Hinglish test set: our ensemble vs each model in the output files
shared by the paper's authors (data/bitan_outputs/).

Protocol (Dror et al., 2018; Yeh, 2000; Riezler & Maxwell, 2005; Berg-Kirkpatrick et al., 2012)
1. Load the test labels, our ensemble predictions, and each output file.
   Check that every file has the same headlines and labels, in the same order, as the test file.
   A file that fails this check is skipped: a paired test needs both predictions for the same headline.
2. Main test, macro F1: paired permutation test (approximate randomization).
   For each headline, our prediction and the other model's prediction are swapped with
   probability 0.5, and the difference in macro F1 is computed again. Repeated N_RESAMPLES times.
   Two-sided p = (number of differences at least as large as the real one + 1) / (N_RESAMPLES + 1).
3. Size of the difference: 95% confidence interval of the macro F1 difference
   from a paired bootstrap (BCa method).
4. Accuracy (second metric): accuracy difference with its bootstrap 95% CI,
   and McNemar's test (mid-p version) on the headlines where only one of the two systems is right.
5. Holm correction over the main p-values (one per compared model).
6. Save results/significance/hinglish_significance.csv and print a table.

Run from the project folder:
    python src/significance_tests.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, bootstrap

TEST_FILE = Path("data/testing_data_hinglish.xlsx")
ENSEMBLE_FILE = Path("results/ensemble_test_probs.csv")   # made by ensemble.py
OUTPUTS_DIR = Path("data/bitan_outputs")
RESULTS_DIR = Path("results/significance")

N_RESAMPLES = 10_000
SEED = 42
ALPHA = 0.05
FEW_SHOT_LABELS = {"Sarcastic": 1, "Non-Sarcastic": 0}

# name, file, headline column, label column, prediction column
MODELS = [
    ("Mistral fine-tuned", "mistral_hinglish_ft.csv", "sentence", "sarcastic", "pred_label"),
    ("Llama 3.1 fine-tuned", "Llama_output_on_FineTune_Hinglish.csv", "cm_headline", "is_sarcastic", "pred_label"),
    ("Gemma 3 fine-tuned", "Gemma_output_on_FineTune_Hinglish.xlsx", "cm_headline", "is_sarcastic", "pred"),
    ("DistilBERT (paper)", "DistilBERT_Hinglish.xlsx", "cm_headline", "is_sarcastic", "pred_label_cm"),
    ("Llama 3.1 few-shot", "LLM_output_on_FewShot_Hinglish.xlsx", "cm_headline", "is_sarcastic", "pred_llama3.1"),
    ("Phi 4 few-shot", "LLM_output_on_FewShot_Hinglish.xlsx", "cm_headline", "is_sarcastic", "pred_phi4"),
    ("Mistral few-shot", "LLM_output_on_FewShot_Hinglish.xlsx", "cm_headline", "is_sarcastic", "pred_mistral"),
    ("Gemma 3 few-shot", "LLM_output_on_FewShot_Hinglish.xlsx", "cm_headline", "is_sarcastic", "pred_gemma3"),
]


def read_table(path):
    return pd.read_excel(path) if path.suffix == ".xlsx" else pd.read_csv(path)


def load_predictions(test):
    """Read our ensemble and every model's predictions. Returns {name: array of 0/1}."""
    y = test["is_sarcastic"].to_numpy()

    ensemble = pd.read_csv(ENSEMBLE_FILE)
    assert len(ensemble) == len(test), "ensemble file has a different number of rows"
    assert (ensemble["is_sarcastic"].to_numpy() == y).all(), "ensemble labels are not in test order"
    preds = {"Our ensemble": ensemble["ensemble_pred"].to_numpy().astype(int)}

    print("Order check (headline and label, row by row, against the test file):")
    for name, fname, text_col, label_col, pred_col in MODELS:
        df = read_table(OUTPUTS_DIR / fname)
        same_text = (df[text_col].astype(str).to_numpy() == test["cm_headline"].astype(str).to_numpy()).sum()
        same_label = (df[label_col].to_numpy() == y).sum()
        ok = len(df) == len(test) and same_text == len(test) and same_label == len(test)
        print(f"  {name:22s} headline {same_text}/{len(test)}  label {same_label}/{len(test)}  "
              f"{'OK' if ok else 'NOT OK, skipped'}")
        if not ok:
            continue

        p = df[pred_col]
        if not pd.api.types.is_numeric_dtype(p):    # few-shot files hold the words, not 0/1
            p = p.map(FEW_SHOT_LABELS)
        invalid = p.isna().to_numpy()
        p = p.fillna(-1).to_numpy().astype(int)
        p[invalid] = 1 - y[invalid]                 # an answer that is not a label counts as wrong
        if invalid.any():
            print(f"    {invalid.sum()} answers were not a label; counted as wrong")
        preds[name] = p
    return y, preds


def macro_f1(y, p, axis=-1):
    """Macro F1 of binary labels along the last axis (works for one test set or many resamples)."""
    tp = ((y == 1) & (p == 1)).sum(axis=axis)
    tn = ((y == 0) & (p == 0)).sum(axis=axis)
    fp = ((y == 0) & (p == 1)).sum(axis=axis)
    fn = ((y == 1) & (p == 0)).sum(axis=axis)
    f1_pos = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    f1_neg = 2 * tn / np.maximum(2 * tn + fn + fp, 1)
    return (f1_pos + f1_neg) / 2


def accuracy(y, p, axis=-1):
    return (y == p).mean(axis=axis)


def f1_difference(y, a, b, axis=-1):
    return macro_f1(y, a, axis=axis) - macro_f1(y, b, axis=axis)


def acc_difference(y, a, b, axis=-1):
    return accuracy(y, a, axis=axis) - accuracy(y, b, axis=axis)


def permutation_test(y, a, b, rng, chunk=500):
    """Paired permutation test on the macro F1 difference (two-sided)."""
    observed = f1_difference(y, a, b)
    count = 0
    for start in range(0, N_RESAMPLES, chunk):
        size = min(chunk, N_RESAMPLES - start)
        swap = rng.random((size, len(y))) < 0.5       # True: swap the two predictions for this headline
        a_perm = np.where(swap, b, a)
        b_perm = np.where(swap, a, b)
        diffs = f1_difference(y, a_perm, b_perm)
        count += (np.abs(diffs) >= np.abs(observed) - 1e-12).sum()
    return observed, (count + 1) / (N_RESAMPLES + 1)


def bootstrap_ci(statistic, y, a, b, rng):
    """95% BCa confidence interval from a paired bootstrap (same headlines drawn for both systems)."""
    res = bootstrap((y, a, b), statistic, paired=True, vectorized=True, n_resamples=N_RESAMPLES,
                    method="BCa", confidence_level=0.95, batch=500, random_state=rng)
    return res.confidence_interval.low, res.confidence_interval.high


def mcnemar_midp(y, a, b):
    """McNemar's test, mid-p version (Fagerland et al., 2013), on accuracy."""
    a_only = int(((a == y) & (b != y)).sum())      # we are right, the other model is wrong
    b_only = int(((a != y) & (b == y)).sum())      # we are wrong, the other model is right
    n = a_only + b_only
    if n == 0:
        return a_only, b_only, 1.0
    k = min(a_only, b_only)
    midp = 2 * binom.cdf(k, n, 0.5) - binom.pmf(k, n, 0.5)
    return a_only, b_only, min(1.0, midp)


def holm(p_values):
    """Holm step-down correction. Returns the adjusted p-values in the original order."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    test = read_table(TEST_FILE)
    y, preds = load_predictions(test)
    ours = preds.pop("Our ensemble")
    print(f"\nTest set: {len(y)} headlines | our ensemble: macro F1 {macro_f1(y, ours):.4f}, "
          f"accuracy {accuracy(y, ours):.4f}")
    print(f"{N_RESAMPLES} permutations / bootstrap resamples, seed {SEED}\n")

    rows = []
    for name, other in preds.items():
        diff_f1, p_perm = permutation_test(y, ours, other, rng)
        f1_low, f1_high = bootstrap_ci(f1_difference, y, ours, other, rng)
        acc_low, acc_high = bootstrap_ci(acc_difference, y, ours, other, rng)
        ours_only, other_only, p_mcnemar = mcnemar_midp(y, ours, other)
        rows.append({
            "model": name,
            "macro_f1_ours": macro_f1(y, ours), "macro_f1_model": macro_f1(y, other),
            "diff_f1": diff_f1, "diff_f1_ci_low": f1_low, "diff_f1_ci_high": f1_high,
            "p_permutation": p_perm,
            "accuracy_ours": accuracy(y, ours), "accuracy_model": accuracy(y, other),
            "diff_acc": acc_difference(y, ours, other), "diff_acc_ci_low": acc_low, "diff_acc_ci_high": acc_high,
            "ours_right_model_wrong": ours_only, "ours_wrong_model_right": other_only,
            "p_mcnemar_midp": p_mcnemar,
        })

    results = pd.DataFrame(rows)
    results["p_holm"] = holm(results["p_permutation"])
    results["significant"] = results["p_holm"] < ALPHA
    results["result"] = np.where(~results["significant"], "no significant difference",
                                 np.where(results["diff_f1"] > 0, "ours better", "model better"))
    results.to_csv(RESULTS_DIR / "hinglish_significance.csv", index=False)

    smallest = 1 / (N_RESAMPLES + 1)
    print(f"{'model':22s} {'F1 model':>8s} {'diff F1 [95% CI]':>24s} {'p perm':>8s} {'p Holm':>8s} "
          f"{'b/c':>9s} {'McNemar':>8s}  result")
    for r in results.itertuples():
        ci = f"{r.diff_f1:+.4f} [{r.diff_f1_ci_low:+.4f}, {r.diff_f1_ci_high:+.4f}]"
        p_perm = f"{r.p_permutation:.4f}" if r.p_permutation > smallest else f"<{2 * smallest:.4f}"
        print(f"{r.model:22s} {r.macro_f1_model:8.4f} {ci:>24s} {p_perm:>8s} {r.p_holm:8.4f} "
              f"{r.ours_right_model_wrong:>4d}/{r.ours_wrong_model_right:<4d} {r.p_mcnemar_midp:8.4f}  {r.result}")
    print("\ndiff = our ensemble minus the model (positive: ours is better).")
    print("b/c = headlines where only we are right / only the model is right.")
    print(f"Saved: {RESULTS_DIR / 'hinglish_significance.csv'}")


if __name__ == "__main__":
    main()
