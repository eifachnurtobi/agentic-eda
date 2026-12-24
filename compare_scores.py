import pandas as pd
from pathlib import Path

folder = Path("runs/stix_development_summary")

review = pd.read_csv("STIX_Bewertung.csv")
key = pd.read_csv(folder / "human/key_private.csv")
judge = pd.read_csv(folder / "judge_v2/judge_details.csv")

criteria = [
    "question",
    "data",
    "plots",
    "interpretation",
    "clarity",
    "conclusion",
]

review["total"] = review[criteria].sum(axis=1)

df = review.merge(key, on="id", validate="one_to_one")
df = df.merge(
    judge,
    on=["method", "seed"],
    suffixes=("_review", "_judge"),
    validate="one_to_one",
)

assert len(df) == 16

df["difference"] = df["total_judge"] - df["total_review"]

print("\n=== COMPARISON ===\n")

columns = [
    "id", "method", "seed",
    "total_review", "total_judge", "difference",
]

print(df[columns].to_string(index=False))

print("\n=== OVERALL RESULTS ===\n")

print("Review:", round(df.total_review.mean(), 2))
print("Judge:", round(df.total_judge.mean(), 2))
print("MAE:", round(df.difference.abs().mean(), 2))
print("Bias:", round(df.difference.mean(), 2))

print("\n=== DIFFERENCE PER CRITERION ===\n")

for criterion in criteria:
    difference = df[criterion + "_judge"] - df[criterion + "_review"]
    print(criterion, round(difference.mean(), 2))

df.to_csv(folder / "comparison.csv", index=False)
