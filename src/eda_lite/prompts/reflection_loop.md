# Self-Reflection

Review and improve your previous Jupyter notebook.

## Dataset documentation

{docs}

## Research question

{research_question}

## Required claims

{claims}

## Previous notebook

{answer}

## Execution feedback

The previous notebook has been executed.

{feedback}

Use this feedback to correct execution errors and answer missing claims.
Check the cause of each error and preserve working calculations.

## Iterative correction

The feedback also identifies incorrect claims.

- Recalculate incorrect claims using the dataset.
- Fix execution errors and missing claims.
- Preserve working calculations.
- Check exact column names and data types.
- If claims are missing, implement the required calculations.
- Never guess numerical answers.

## Review instructions

Check the following points before returning your revised notebook:

- Are all required claims answered?
- Is the Python syntax correct?
- Are the column names and data types correct?
- Are calculations logically correct?
- Are independent tasks separated into different code cells?
- Does the analysis answer the research question?

The dataset is already loaded as df.
The libraries pd, np, plt and sns are available.
Use report("claim_id", value) for every required claim.
Use report_plot("name") for plots.
Do not repeat the setup.

Preserve correct calculations and fix any identified problems.

Return the complete revised notebook as valid JSON only.

{"cells": [{"type": "code", "content": "..."}, {"type": "markdown", "content": "..."}]}
