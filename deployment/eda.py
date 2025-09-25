
# eda.py
# Lightweight EDA helpers for CSV with ticket texts.

import pandas as pd

TEXT_COL = "Body"
LABEL_COL = "Department5"

def summarize_csv(file_obj) -> dict:
    # file_obj may be a path or a file-like object from Gradio
    df = pd.read_csv(file_obj if hasattr(file_obj, "read") else file_obj)

    info = {"n_rows": int(len(df)), "columns": list(df.columns)}
    if TEXT_COL in df.columns:
        wl = df[TEXT_COL].astype(str).str.split().map(len)
        info.update({
            "avg_words": float(wl.mean()),
            "p50_words": float(wl.median()),
            "max_words": int(wl.max())
        })
    if LABEL_COL in df.columns:
        info["label_counts"] = df[LABEL_COL].value_counts().to_dict()
    return info