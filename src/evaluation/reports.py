"""Markdown report generation helpers."""
from __future__ import annotations

from pathlib import Path
import pandas as pd


def df_to_markdown(df: pd.DataFrame, float_digits: int = 4) -> str:
    """Convert a DataFrame to a clean GitHub-flavored Markdown table."""
    if df.empty:
        return "_No records available._"
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for row in df.itertuples(index=False):
        vals = []
        for v in row:
            if isinstance(v, float):
                vals.append("nan" if pd.isna(v) else f"{v:.{float_digits}f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def save_report(path: str | Path, title: str, body: str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"# {title}\n\n{body}\n", encoding="utf-8")
    return p
