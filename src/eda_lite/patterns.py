import json
from eda_lite.tools import inspect_dataset
from eda_lite.grade import grade
from eda_lite.grade import FINDINGS, load_findings
from eda_lite.run import Pattern, Run


def zero_shot(run: Run) -> None:
    answer = run.ask(run.prompt(), step="generate")
    if answer.notebook:
        run.execute(answer, step="execute")


def reflection(run: Run) -> None:
    draft = run.ask(run.prompt("zero_shot"), step="generate")
    if not draft.text:
        return

    reflection_prompt = run.prompt("reflection", answer=draft.text)
    revised = run.ask(reflection_prompt, step="reflect")
    if revised.notebook:
        run.execute(revised, step="execute")



def collect_feedback(run: Run, result) -> str:
    errors = []

    for cell in result.cells:
        error = cell["error"]

        if error:
            errors.append(
                f"{cell['cell_id']}: {error['name']}: {error['message']}"
            )

    findings = load_findings(run.path(FINDINGS))

    missing = [
        claim for claim in run.project.config.claims
        if claim not in findings
    ]

    return (
        f"Execution status: {result.status}\n"
        "Execution errors:\n"
        + ("\n".join(errors) or "None")
        + "\nMissing claims:\n"
        + (", ".join(missing) or "None")
    )


def reflection_feedback(run: Run) -> None:
    draft = run.ask(run.prompt("zero_shot"), step="generate")

    if not draft.notebook:
        return

    result = run.execute(draft, step="execute_draft")

    feedback = collect_feedback(run, result)
    run.save("logs/feedback_001.txt", feedback)

    if result.executed is not None:
        run.save("logs/draft.ipynb", result.executed)

    prompt = run.prompt(
        "reflection_feedback",
        answer=draft.text,
        feedback=feedback,
    )

    revised = run.ask(prompt, step="reflect")

    if revised.notebook:
        run.execute(revised, step="execute_revised")
    else:
        run.log("revision_failed", reason="No valid revised notebook")



def reflection_loop(run: Run) -> None:
    answer = run.ask(run.prompt("zero_shot"), step="generate")

    for attempt in range(1, 5):
        if not answer.notebook:
            run.log("invalid_notebook", attempt=attempt)
            return

        result = run.execute(answer, step=f"execute_{attempt}")

        checks = grade(run.dir, run.project)

        wrong = [
            claim["claim_id"]
            for claim in checks["claims"]
            if claim["status"] == "fail"
        ]

        feedback = collect_feedback(run, result)
        feedback += "\nIncorrect claims: " + (", ".join(wrong) or "None")

        run.save(f"logs/feedback_{attempt}.txt", feedback)

        run.save(f"logs/score_{attempt}.json", {
            "attempt": attempt,
            "status": result.status,
            "passed": checks["passed"],
            "total": checks["total"]
        })

        if result.status == "ok" and checks["passed"] == checks["total"]:
            return

        if attempt == 4:
            return

        prompt = run.prompt(
            "reflection_loop",
            answer=answer.text,
            feedback=feedback,
        )

        answer = run.ask(prompt, step=f"revise_{attempt}")



def tool_use(run: Run) -> None:
    preview = ""
    latest = ""
    inspected = False
    reviewed = False
    attempts = 0

    while True:
        options = []

        if not inspected:
            options.append("inspect_dataset")

        if attempts < 3:
            options.append("execute_notebook")

        if attempts > 0:
            if not reviewed:
                options.append("review_claims")

            options.append("finish")

        schema = {
            "type": "object",
            "properties": {
                "tool": {
                    "type": "string",
                    "enum": options,
                }
            },
            "required": ["tool"],
            "additionalProperties": False,
        }

        prompt = run.prompt(
            "tool_use",
            context=preview + latest,
            options=", ".join(options),
        )

        decision = run.ask(
            prompt,
            step="choose",
            cells=False,
            schema=schema,
        )

        choice = json.loads(decision.text or "{}").get("tool")

        if choice not in options:
            raise ValueError("Invalid tool choice")

        run.log("tool_selected", tool=choice, call=decision.call)

        if choice == "finish":
            return

        if choice == "inspect_dataset":
            columns = inspect_dataset(
                run.project.dataset_path
            )["columns"]

            for name, info in columns.items():
                if "filename" in name.lower() or "path" in name.lower():
                    info.pop("examples", None)

            preview = "\nDataset preview:\n" + json.dumps(columns)
            inspected = True

        elif choice == "review_claims":
            checks = grade(run.dir, run.project)

            issues = {
                c["claim_id"]: c["status"]
                for c in checks["claims"]
                if c["status"] != "pass"
            }

            latest += "\nLatest claim issues: " + json.dumps(issues)
            reviewed = True

        elif choice == "execute_notebook":
            task = run.prompt("zero_shot") + preview + latest

            answer = run.ask(
                task + "\nReturn the complete notebook JSON only.",
                step="generate",
            )

            if not answer.notebook:
                raise ValueError("No valid notebook")

            result = run.execute(answer, step="execute")

            attempts += 1
            reviewed = False

            errors = [
                cell["error"]
                for cell in result.cells
                if cell["error"]
            ]

            latest = "\nNotebook: " + answer.text
            latest += "\nExecution: " + result.status
            latest += "\nErrors: " + json.dumps(errors[:2])



def multi_sequential(run: Run) -> None:
    columns = inspect_dataset(run.project.dataset_path)["columns"]

    for name, info in columns.items():
        if "filename" in name.lower() or "path" in name.lower():
            info.pop("examples", None)

    task = run.prompt(
        "multi_sequential",
        preview=json.dumps(columns),
    )

    # Planner
    plan = run.ask(
        task + "\nPlanner: Write a short analysis plan only, no code.",
        step="planner",
        cells=False,
    )

    if plan.error or not plan.text:
        raise ValueError("Planner failed")

    # Coder
    draft = run.ask(
        task + "\nCoder: Implement this plan as a notebook.\n"
        + plan.text,
        step="coder",
    )

    if not draft.notebook:
        raise ValueError("Coder failed")

    # Reviewer
    review = run.ask(
        task + "\nReviewer: Check all claims, syntax and column names. "
        "Return the complete corrected notebook.\n"
        + draft.text,
        step="reviewer",
    )

    if not review.notebook:
        raise ValueError("Reviewer failed")

    run.execute(review, step="execute")



def multi_feedback(run: Run) -> None:
    columns = inspect_dataset(run.project.dataset_path)["columns"]

    for name, info in columns.items():
        if "filename" in name.lower() or "path" in name.lower():
            info.pop("examples", None)

    task = run.prompt(
        "multi_feedback",
        preview=json.dumps(columns),
    )

    # Planner
    schema = {
        "type": "object",
        "properties": {
            "steps": {
                "type": "array",
                "minItems": 1,
                "maxItems": 5,
                "items": {
                    "type": "string",
                    "maxLength": 140,
                },
            }
        },
        "required": ["steps"],
        "additionalProperties": False,
    }

    plan = run.ask(
        task + "\nPlanner: Give up to five short steps. No code.",
        step="planner",
        cells=False,
        schema=schema,
    )

    if plan.error or not plan.text:
        raise ValueError("Planner failed")

    # Coder
    task += """
## Notebook requirements

The setup cell has already loaded the dataset into df.
The libraries pd, np, plt and sns are available.

- Start directly with the analysis.
- Never read another file or reload the dataset.
- Never replace df with another DataFrame.
- Do not repeat imports or setup functions.
- Do not hide errors with empty fallback datasets.
- Use separate code cells for independent calculations.
- Answer every claim using report("claim_id", value).
- Create plots using report_plot("name").
- Do not use plt.show().
- Include short markdown explanations.
- Answer the research question.

Return the complete notebook as valid JSON only.

{"cells": [{"type": "code", "content": "..."}, {"type": "markdown", "content": "..."}]}
"""

    draft = run.ask(
        task + "\nCoder: Implement this plan.\n" + plan.text,
        step="coder",
    )

    if not draft.notebook:
        raise ValueError("Coder failed")

    # Execute and evaluate draft
    result = run.execute(draft, step="execute_draft")
    checks = grade(run.dir, run.project)

    wrong = [
        c["claim_id"]
        for c in checks["claims"]
        if c["status"] == "fail"
    ]

    feedback = collect_feedback(run, result)
    feedback += "\nIncorrect claims: " + json.dumps(wrong)

    run.save("logs/feedback.txt", feedback)

    run.save("logs/draft_score.json", {
        "passed": checks["passed"],
        "total": checks["total"],
    })

    # Reviewer
    review = run.ask(
        task
        + "\nReviewer: Check the calculations against each claim. "
        + "Identify the root cause of each error. Check whether the original dataset was overwritten. Remove unnecessary data loading. Correct missing and incorrect claims. Preserve correct calculations.\n"
        + draft.text
        + "\n"
        + feedback,
        step="reviewer",
    )

    if not review.notebook:
        raise ValueError("Reviewer failed")

    run.execute(review, step="execute_review")



def multi_collaborative(run: Run) -> None:
    columns = inspect_dataset(run.project.dataset_path)["columns"]

    for name, info in columns.items():
        if "filename" in name.lower() or "path" in name.lower():
            info.pop("examples", None)

    task = run.prompt(
        "multi_collaborative",
        preview=json.dumps(columns),
    )

    # Analyst A
    a = run.ask(
        task
        + "\nAnalyst A: Solve the full task. "
        + "Focus on aggregation and denominators.",
        step="analyst_a",
    )

    if not a.notebook:
        raise ValueError("Analyst A failed")

    # Analyst B
    b = run.ask(
        task
        + "\nAnalyst B: Solve the full task. "
        + "Focus on data types and missing values.",
        step="analyst_b",
    )

    if not b.notebook:
        raise ValueError("Analyst B failed")

    # Coordinator
    final = run.ask(
        task
        + "\nCoordinator: Compare both drafts. "
        + "Resolve differences using the claim definitions. "
        + "Return one complete notebook."
        + "\nDraft A:\n" + a.text
        + "\nDraft B:\n" + b.text,
        step="coordinator",
    )

    if not final.notebook:
        raise ValueError("Coordinator failed")

    run.execute(final, step="execute")


PATTERNS: dict[str, Pattern] = {
    "multi_collaborative": multi_collaborative,
    "multi_feedback": multi_feedback,
    "multi_sequential": multi_sequential,
    "tool_use": tool_use,
    "reflection_loop": reflection_loop,
    "reflection_feedback": reflection_feedback,
    "zero_shot": zero_shot,
    "reflection": reflection,
}
