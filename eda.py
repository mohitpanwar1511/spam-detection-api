import pandas as pd

from src.constant.training_pipeline import FEATURE_COLUMN, TARGET_COLUMN

data = pd.read_csv("spamham.csv")

print("Table size (rows, columns):", data.shape)
print("Column names:", data.columns.tolist())

print("\nBlank values:")
print(data[[FEATURE_COLUMN, TARGET_COLUMN]].isna().sum())

print("\nNumber of ham and spam messages:")
print(data[TARGET_COLUMN].value_counts())

print("\nRepeated messages:", data[FEATURE_COLUMN].duplicated().sum())

# These temporary checks help us see what clues messages contain.
messages = data[FEATURE_COLUMN].fillna("").astype(str)
data["message_length"] = messages.str.len()
data["exclamation_count"] = messages.str.count("!")
data["digit_count"] = messages.str.count(r"\d")

print("\nAverage message length, ! marks, and digits by label:")
print(data.groupby(TARGET_COLUMN)[
    ["message_length", "exclamation_count", "digit_count"]
].mean().round(1))

print("\nExample messages:")
for label in data[TARGET_COLUMN].dropna().unique():
    print(f"\n{label}:")
    print(data.loc[data[TARGET_COLUMN] == label, FEATURE_COLUMN].head(3).to_string(index=False))