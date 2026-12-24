from pathlib import Path
import subprocess

import pandas as pd

import judge
from evaluate import read_run

from eda_lite.config import load_project
from eda_lite.patterns import PATTERNS
from eda_lite.run import Invocation


OUT = Path("runs/stix_final").resolve()

SEEDS = [101, 102, 103, 104, 105]

METHODS = [
    "zero_shot",
    "reflection",
    "reflection_feedback",
    "reflection_loop",
    "tool_use",
    "multi_sequential",
    "multi_feedback",
    "multi_collaborative",
]


def main():
    project = load_project("stix_flares")
    model = project.config.model

    if model.name != "qwen3:4b" or model.think:
        raise SystemExit("Check model configuration")

    if len(project.config.claims) != 17:
        raise SystemExit("Expected 17 claims")

    version = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True
    ).strip()

    changes = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"]
    )

    if changes:
        raise SystemExit("Commit tracked changes first")

    OUT.mkdir(parents=True, exist_ok=True)

    marker = OUT / "commit.txt"

    if marker.exists() and marker.read_text().strip() != version:
        raise SystemExit("Different commit. Choose a new output folder.")

    marker.write_text(version)

    path = OUT / "details.csv"

    rows = []

    if path.exists():
        rows = pd.read_csv(path).to_dict("records")

    done = {
        (row["method"], row["seed"])
        for row in rows
    }

    for method in METHODS:

        pending = [
            seed for seed in SEEDS
            if (method, seed) not in done
        ]

        if not pending:
            continue

        batch = Invocation(
            project,
            method,
            PATTERNS[method],
            runs_root=OUT / "raw"
        )

        for seed in pending:

            print(
                f"\n[{len(rows)+1}/40] {method} - Seed {seed}",
                flush=True
            )

            run = batch.run(seed)

            row = read_run(run.dir)
            row["folder"] = str(run.dir.relative_to(Path.cwd()))

            rows.append({
                "method": method,
                "seed": seed,
                **row,
            })

            temp = OUT / "details.tmp"
            pd.DataFrame(rows).to_csv(temp, index=False)
            temp.replace(path)

            print(
                f"Correct: {row['correct']}/17",
                flush=True
            )

        batch.finish()

    df = pd.DataFrame(rows)

    assert len(df) == 40
    assert not df.duplicated(["method", "seed"]).any()
    assert (df.correct + df.wrong + df.missing == 17).all()

    df["score"] = df.correct / 17 * 100

    summary = df.groupby("method", sort=False).agg(
        score_pct=("score", "mean"),
        sd_pct=("score", "std"),
        final_ok=("final_ok", "sum"),
        perfect_and_ok=("perfect_and_ok", "sum"),
        with_plot=("has_plot", "sum"),
        avg_seconds=("seconds", "mean"),
        avg_calls=("calls", "mean"),
        avg_input=("input_tokens", "mean"),
        avg_output=("output_tokens", "mean"),
    )

    summary.round(3).to_csv(OUT / "summary.csv")

    print("\n=== FINAL EVALUATION ===\n")
    print(summary.round(2).to_string())

    judge.ROOT = OUT
    judge.main()


if __name__ == "__main__":
    main()
