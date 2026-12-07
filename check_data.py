import pandas as pd

# Paths of the three data files
files = {
    "train":    "data/training_data_english.xlsx",
    "finetune": "data/fine-tuning_data_hinglish.xlsx",
    "test":     "data/testing_data_hinglish.xlsx",
}

for name, path in files.items():
    df = pd.read_excel(path)                # read the Excel file into a table (DataFrame)
    print(f"===== {name} =====")
    print("shape:", df.shape)               # (rows, columns)
    print("columns:", list(df.columns))     # column names
    print(df.head(3))                       # first 3 rows
    if "is_sarcastic" in df.columns:
        print(df["is_sarcastic"].value_counts())   # how many times each label appears
    print()
