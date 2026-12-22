import glob
import pandas as pd

parts = []
for f in glob.glob("data/*.csv"):
    df = pd.read_csv(f)
    df.columns = df.columns.str.strip()
    print(f, df.shape)
    print(df["Label"].value_counts())
    for _, group in df.groupby("Label"):
        parts.append(group.sample(min(len(group), 300), random_state=42))
pd.concat(parts).to_csv("sample.csv", index=False)