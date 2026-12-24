# Exploratory Data Analysis

Create a Jupyter notebook that answers all required claims and the research question.

## Available environment

The following objects are already available:

- df: pandas DataFrame containing the dataset
- pd, np, plt, sns: imported libraries
- report(claim_id, value): saves a calculated result
- report_plot(name): saves the current plot

Do not repeat the setup, reload the dataset or redefine these functions.

## Dataset documentation

{docs}

### Required claims

{claims}

## Research question

{research_question}

## Instructions

- Start directly with the analysis.
- Calculate every required claim using the dataset.
- Use report("claim_id", value) with the exact claim ID.
- Check data types and handle missing values where necessary.
- Keep calculations independent where possible.
- Use short markdown explanations.
- Create relevant plots using report_plot().
- Answer the research question based on your findings.

## Response format

Return only valid JSON in this structure:

{"cells": [{"type": "code", "content": "..."}, {"type": "markdown", "content": "..."}]}
