"""
Download the Step D models into the Hugging Face cache, while the internet is fast.

For each model, this loads the tokenizer and the model once. Loading downloads the
files and also checks that they work. Later, train.py reads them from the cache,
so nothing is downloaded again.

Run from the project folder:
    python src/download_models.py
"""

import gc

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODELS = [
    "xlm-roberta-base",
    "google/muril-base-cased",
    "l3cube-pune/hing-roberta-mixed",
    "microsoft/mdeberta-v3-base",
    "ai4bharat/IndicBERTv2-MLM-only",
]


def main():
    status = {}
    for name in MODELS:
        print(f"\n===== {name} =====")
        try:
            AutoTokenizer.from_pretrained(name)
            model = AutoModelForSequenceClassification.from_pretrained(
                name, num_labels=2, dtype=torch.float32
            )
            del model
            gc.collect()
            status[name] = "OK"
        except Exception as error:
            status[name] = f"FAILED: {error}"

    print("\n===== Summary =====")
    for name, result in status.items():
        print(f"{name}: {result}")


if __name__ == "__main__":
    main()
