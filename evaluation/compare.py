import pandas as pd
from pathlib import Path

folder = Path("runs/stix_development_summary")

review = pd.read_csv("evaluation/ai_review.csv")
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

df = review.merge(
    judge,
    on=["method", "seed"],
    suffixes=("_review", "_judge"),
    validate="one_to_one",
)

assert len(df) == len(review) == 16

difference = df.total_judge - df.total_review

print("Review:", round(df.total_review.mean(), 2))
print("Judge:", round(df.total_judge.mean(), 2))
print("MAE:", round(difference.abs().mean(), 2))
print("Bias:", round(difference.mean(), 2))

for criterion in criteria:
    diff = df[criterion + "_judge"] - df[criterion + "_review"]
    print(criterion, round(diff.mean(), 2))

df["difference"] = difference
df.to_csv(folder / "comparison.csv", index=False)
