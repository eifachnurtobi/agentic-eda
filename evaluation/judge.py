import base64
import pandas as pd
import sys
import json
from pathlib import Path

import requests

from eda_lite.config import load_project


ROOT = Path("runs/stix_development_summary")

RULES = {
    "question": "Explicit answer about monthly and annual activity and strong flare shares.",
    "data": "Appropriate types, dates, duplicates and relevant missing values.",
    "plots": "Visible figures, readable axes, units, time order and suitable scales.",
    "interpretation": "Explain patterns using actual results, not just code.",
    "clarity": "Clear structure and explanations that connect calculations to findings.",
    "conclusion": "Evidence-based synthesis, limitations and partial years."
}


def evidence(folder):
    nb = json.loads(
        (folder / "result.ipynb").read_text(encoding="utf-8")
    )

    parts = []
    images = []

    for n, cell in enumerate(nb["cells"][1:], 1):
        parts.append(f"Cell {n}: " + "".join(cell["source"]))

        for out in cell.get("outputs", []):
            data = out.get("data", {})

            if "image/png" in data:
                images.append("".join(data["image/png"]))

            elif out["output_type"] == "error":
                parts.append(out["ename"] + ": " + out["evalue"])

            else:
                parts.append(
                    "".join(out.get("text", data.get("text/plain", "")))
                )

    if not images:
        for path in sorted((folder / "artifacts").glob("*.png")):
            images.append(
                base64.b64encode(path.read_bytes()).decode()
            )

    return "\n".join(parts), list(dict.fromkeys(images))


def judge(folder, question):
    text, images = evidence(folder)

    item = {
        "type": "object",
        "properties": {
            "score": {
                "type": "integer",
                "enum": [0, 1, 2, 3, 4, 5]
            },
            "reason": {"type": "string"}
        },
        "required": ["score", "reason"]
    }

    schema = {
        "type": "object",
        "required": list(RULES),
        "properties": {key: item for key in RULES}
    }

    system = Path(__file__).with_name("judge.md").read_text(encoding="utf-8")

    user = {
        "role": "user",
        "content": question + "\nNotebook:\n" + text
    }

    if images:
        user["images"] = images

    print(folder.name, "Images:", len(images), flush=True)

    response = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": "gemma4:12b",
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0,
                "seed": 42,
                "num_ctx": 16384
            },
            "messages": [
                {"role": "system", "content": system},
                user
            ],
            "format": schema
        },
        timeout=(10, 600)
    )

    response.raise_for_status()
    body = response.json()

    if body.get("done_reason") == "length":
        raise ValueError("Response truncated")

    scores = json.loads(body["message"]["content"])

    for key in RULES:
        score = scores[key]["score"]

        if type(score) != int or not 0 <= score <= 5:
            raise ValueError(key)

        if not scores[key]["reason"].strip():
            raise ValueError(key)

    if not images and scores["plots"]["score"] != 0:
        raise ValueError("Plot score without images")

    return scores



def main():
    output = ROOT / "judge_v2"
    output.mkdir(exist_ok=True)

    runs = pd.read_csv(ROOT / "details.csv")

    rows = []
    errors = []

    for run in runs.itertuples():
        name = f"{run.method}_{run.seed}.json"

        target = output / name
        pilot = ROOT / f"pilot_v2_{name}"
        source = target if target.exists() else pilot

        try:
            if source.exists():
                scores = json.loads(
                    source.read_text(encoding="utf-8")
                )

            elif "--generate" in sys.argv:
                question = load_project(
                    "stix_flares"
                ).config.research_question

                scores = judge(Path(run.folder), question)

            else:
                raise ValueError("Missing evaluation")

            points = {
                key: scores[key]["score"]
                for key in RULES
            }

            if any(
                type(v) is not int or not 0 <= v <= 5
                for v in points.values()
            ):
                raise ValueError("Invalid score")

            if not target.exists():
                target.write_text(
                    json.dumps(scores, indent=2, ensure_ascii=False),
                    encoding="utf-8"
                )

            total = sum(points.values())

            rows.append({
                "method": run.method,
                "seed": run.seed,
                **points,
                "total": total,
                "score_pct": round(total / 30 * 100, 2),
            })

        except Exception as error:
            errors.append([run.method, run.seed, str(error)])

    pd.DataFrame(
        errors,
        columns=["method", "seed", "error"]
    ).to_csv(output / "errors.csv", index=False)

    if errors or not rows:
        raise SystemExit("Check judge_v2/errors.csv")

    df = pd.DataFrame(rows)

    groups = df.groupby("method", sort=False)

    columns = list(RULES) + ["total", "score_pct"]

    summary = groups[columns].mean().round(2)
    summary.insert(0, "evaluated", groups.size())

    overview = pd.read_csv(ROOT / "summary.csv").merge(
        summary["total"].rename("judge_30"),
        on="method",
        validate="one_to_one"
    )

    df.to_csv(
        output / "judge_details.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary.to_csv(
        output / "judge_summary.csv",
        encoding="utf-8-sig"
    )

    overview.to_csv(ROOT / "overview.csv", index=False)

    print(overview[
        ["method", "score_pct", "judge_30", "avg_seconds"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
