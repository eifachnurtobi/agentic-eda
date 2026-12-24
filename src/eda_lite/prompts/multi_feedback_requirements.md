## Notebook requirements

The dataset is already loaded as df.
The libraries pd, np, plt and sns are available.

### Data analysis

- Start directly with the analysis.
- Do not reload the dataset or repeat the setup.
- Use the exact column names from the dataset.
- Check data types before converting values.
- Convert timestamps only once.
- Keep calendar months in YYYY-MM format.
- Handle missing values where relevant.
- Use separate code cells for independent calculations.
- Report each result immediately using report("claim_id", value).

### Visualizations

- Create relevant and clearly labelled plots.
- Use report_plot("plot_name") with exactly one argument.
- Never pass plt as an argument.
- Never use savefig(), plt.show() or plt.close().
- The working directory is read-only.
- The provided report_plot function handles saving and closing.

### Interpretation

- Include short markdown explanations.
- Base conclusions on calculated results.
- Never invent numerical results.
- Address the research question and relevant limitations.

### Final check

- Check syntax and variable names.
- Check that every required claim is reported.
- Check that all plot instructions are followed.

Return the complete notebook as valid JSON only.

{"cells": [{"type": "code", "content": "..."}, {"type": "markdown", "content": "..."}]}
