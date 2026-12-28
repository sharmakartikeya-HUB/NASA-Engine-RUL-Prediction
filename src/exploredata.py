import pandas as pd

df = pd.read_csv(
    "data/raw/train_FD001.txt",
    sep=r"\s+",
    header=None
)

print("Dataset shape:", df.shape)
print("Dataset columns:", df.columns)