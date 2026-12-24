import json
from pathlib import Path
import pandas as pd

BATCHES = {
    "zero_shot": ("20261223T225227Z", "20261223T225505Z", 42),
    "reflection": ("20261223T231026Z", "20261223T231026Z", 45),
    "reflection_feedback": ("20261223T231613Z", "20261223T231943Z", 45),
    "reflection_loop": ("20261223T232535Z", "20261223T233021Z", 45),
    "tool_use": ("20261223T235304Z", "20261223T235848Z", 45),
    "multi_sequential": ("20261224T001628Z", "20261224T003619Z", 45),
    "multi_feedback": ("20261224T003019Z", "20261224T004943Z", 45),
    "multi_collaborative": ("20261224T003337Z", "20261224T005525Z", 45),
}


def read_run(folder):
    checks = json.loads(
        (folder / "evaluation/checks.json").read_text(encoding="utf-8")
    )

    metrics = json.loads(
        (folder / "evaluation/metrics.json").read_text(encoding="utf-8")
    )

    trace = (folder / "logs/trace.jsonl").read_text(encoding="utf-8")

    events = [
        json.loads(line)
        for line in trace.splitlines()
        if line.strip()
    ]

    executions = [
        event["status"]
        for event in events
        if event["event"] == "execution"
    ]

    statuses = [c["status"] for c in checks["claims"]]

    final_status = executions[-1] if executions else "none"

    correct = statuses.count("pass")
    success = (
        events[-1]["status"] == "succeeded"
        and final_status == "ok"
    )

    plots = len(list((folder / "artifacts").glob("*.png")))

    return {
        "correct": correct,
        "wrong": statuses.count("fail"),
        "missing": statuses.count("missing"),
        "perfect": correct == 17,
        "final_ok": success,
        "perfect_and_ok": success and correct == 17,
        "plots": plots,
        "has_plot": plots > 0,
        "calls": metrics["model_calls"],
        "seconds": metrics["wall_clock_s"],
        "input_tokens": metrics["input_tokens"],
        "output_tokens": metrics["output_tokens"],
        "folder": str(folder),
    }


def main():
    rows = []

    for method, (pilot, batch, pilot_seed) in BATCHES.items():
        for seed in range(42, 47):
            stamp = pilot if seed == pilot_seed else batch

            folder = (
                Path("runs")
                / f"{stamp}_stix_flares_{method}"
                / f"seed_{seed}"
            )

            rows.append({
                "method": method,
                "seed": seed,
                **read_run(folder),
            })

    runs = pd.DataFrame(rows)

    summary = runs.groupby("method", sort=False).agg(
        correct=("correct", "sum"),
        wrong=("wrong", "sum"),
        missing=("missing", "sum"),
        perfect=("perfect", "sum"),
        final_ok=("final_ok", "sum"),
        perfect_and_ok=("perfect_and_ok", "sum"),
        with_plot=("has_plot", "sum"),
        avg_seconds=("seconds", "mean"),
        avg_calls=("calls", "mean"),
        avg_input=("input_tokens", "mean"),
        avg_output=("output_tokens", "mean"),
    )

    summary.insert(1, "score_pct", 100 * summary.correct / (17 * runs.groupby('method').size()))

    print("\n=== EVALUATION ===\n")
    print(summary.round(2).to_string())

    output = Path("runs/stix_development_summary")
    output.mkdir(exist_ok=True)

    runs.to_csv(output / "details.csv", index=False)
    summary.round(3).to_csv(output / "summary.csv")

    print(f"\nResults saved in {output}")


if __name__ == "__main__":
    main()
