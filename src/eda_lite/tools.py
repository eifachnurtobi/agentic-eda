import pandas as pd


def inspect_dataset(path) -> dict:
    df = pd.read_csv(path)

    columns = {}

    for name in df.columns:
        column = df[name]

        columns[name] = {
            "dtype": str(column.dtype),
            "missing": int(column.isna().sum()),
            "examples": column.dropna().head(2).astype(str).tolist(),
        }

    return {"columns": columns}
