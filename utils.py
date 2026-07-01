from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


class MissingDataError(FileNotFoundError):
    """Raised when local non-public input data are missing."""


def ensure_directories(*paths: Path) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def _display_path(path: Path) -> str:
    return path.name


def require_files(paths: list[Path], mdis_url: str) -> None:
    missing = [path for path in paths if not path.exists()]
    if missing:
        formatted = "\n".join(f"- {_display_path(path)}" for path in missing)
        raise MissingDataError(
            "Required local data files are missing.\n"
            f"{formatted}\n\n"
            "Obtain the source survey through MDIS, prepare the local input files, "
            "and place them in this folder:\n"
            f"{mdis_url}"
        )


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def cliffs_delta(x, y) -> float:
    x_arr = np.asarray(pd.Series(x).dropna())
    y_arr = np.asarray(pd.Series(y).dropna())
    if len(x_arr) == 0 or len(y_arr) == 0:
        return np.nan
    greater = sum((value > y_arr).sum() for value in x_arr)
    lower = sum((value < y_arr).sum() for value in x_arr)
    return (greater - lower) / (len(x_arr) * len(y_arr))


def set_plot_style() -> None:
    import seaborn as sns

    sns.set_theme(style="whitegrid", context="paper")
