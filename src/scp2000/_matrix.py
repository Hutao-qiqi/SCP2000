"""Read feature-by-sample matrices without losing sample identities."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def delimiter(path: Path) -> str:
    suffixes = path.name.lower().split(".")
    if len(suffixes) > 1 and suffixes[-1] in {"gz", "bz2", "xz", "zst", "zip"}:
        suffixes.pop()
    return "," if suffixes[-1] == "csv" else "\t"


def _check_samples(columns: pd.Index) -> None:
    # Serialized labels must also be distinct (e.g. 1 and "1").
    labels = pd.Index([str(c).strip() if not pd.isna(c) else "" for c in columns])
    if "" in labels:
        raise ValueError("Sample identifiers must be nonempty.")
    if labels.has_duplicates:
        repeated = labels[labels.duplicated()].unique().tolist()
        raise ValueError(f"Duplicate sample identifiers: {repeated[:5]}")


def read_sample_matrix(matrix: str | Path | pd.DataFrame) -> pd.DataFrame:
    if isinstance(matrix, pd.DataFrame):
        _check_samples(matrix.columns)
        frame = matrix.copy()
    else:
        path = Path(matrix).expanduser()
        sep = delimiter(path)
        # read_csv normally renames duplicate labels to A.1, A.2, ... .
        header = pd.read_csv(path, sep=sep, header=None, nrows=1, dtype=str, na_filter=False)
        _check_samples(pd.Index(header.iloc[0, 1:]))
        frame = pd.read_csv(path, sep=sep, index_col=0)
        # The index label may also be a perfectly valid sample name.
        frame.columns = header.iloc[0, 1:].tolist()
    if frame.empty:
        raise ValueError("Expected a non-empty feature x sample matrix.")
    return frame
