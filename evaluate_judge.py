import csv
import json
import time
from pathlib import Path

import pandas as pd

from judge_stix import judge, RULES
from eda_lite.config import load_project


ROOT = Path("runs/stix_development_summary")
OUTPUT = ROOT / "judge_v2"


def evaluate():
    OUTPUT.mkdir(exist_ok=True)

    question = load_project("stix_flares").config.research_question

    with (ROOT / "details.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        runs = list(csv.DictReader(file))

    results = []
    errors = []

    for index, run in enumerate(runs, 1):
        method = run["method"]
        seed = run["seed"]
        folder = Path(run["folder"])

        filename = f"{method}_{seed}.json"

        output_file = OUTPUT / filename
        pilot_file = ROOT / f"pilot_v2_{filename}"

        print(
            f"\n[{index}/{len(runs)}] {method} - Seed {seed}",
            flush=True,
        )

        try:
            if output_file.exists():
                scores = json.loads(
                    output_file.read_text(encoding="utf-8")
                )
                print("Existing evaluation loaded.")

            elif pilot_file.exists():
                scores = json.loads(
                    pilot_file.read_text(encoding="utf-8")
                )
                print("Pilot evaluation loaded.")

            else:
                start = time.perf_counter()

                scores = judge(folder, question)

                duration = time.perf_counter() - start
                print(f"Evaluation time: {duration:.1f}s")

            points = {}

            for criterion in RULES:
                value = scores[criterion]["score"]

                if type(value) is not int or not 0 <= value <= 5:
                    raise ValueError(f"Invalid score: {criterion}")

                points[criterion] = value

            if not output_file.exists():
                output_file.write_text(
                    json.dumps(
                        scores,
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )

            total = sum(points.values())

            results.append({
                "method": method,
                "seed": int(seed),
                **points,
                "total": total,
                "score_pct": round(total / 30 * 100, 2),
            })

            print(f"Score: {total}/30")

        except Exception as error:
            print(f"ERROR: {error}")

            errors.append({
                "method": method,
                "seed": seed,
                "error": str(error),
            })

    pd.DataFrame(
        errors,
        columns=["method", "seed", "error"],
    ).to_csv(OUTPUT / "errors.csv", index=False)

    if not results:
        print("No successful evaluations.")
        return

    df = pd.DataFrame(results)

    df.to_csv(
        OUTPUT / "judge_details.csv",
        index=False,
        encoding="utf-8-sig",
    )

    columns = list(RULES) + ["total", "score_pct"]

    summary = df.groupby("method", sort=False)[columns].mean()

    summary.insert(
        0,
        "evaluated",
        df.groupby("method").size(),
    )

    summary = summary.round(2)

    summary.to_csv(
        OUTPUT / "judge_summary.csv",
        encoding="utf-8-sig",
    )

    print("\n=== QUALITATIVE EVALUATION ===\n")
    print(summary.to_string())

    print(f"\nEvaluated: {len(results)}/{len(runs)}")
    print(f"Errors: {len(errors)}")
    print(f"Results saved in: {OUTPUT}")


if __name__ == "__main__":
    evaluate()
