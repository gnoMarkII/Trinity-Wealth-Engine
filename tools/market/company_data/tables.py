"""Statement tables as something JSON can hold, and back without losing a digit, a gap or the order."""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import pandas as pd


def pack(table: Any) -> Optional[Dict[str, Any]]:
    """One list of figures for each date. None stands for a figure that the source does not give."""
    if not isinstance(table, pd.DataFrame):
        return None
    return {
        "dates": [pd.Timestamp(day).isoformat() for day in table.columns],
        "lines": [str(name) for name in table.index],
        "figures": [[None if pd.isna(v) else float(v) for v in table.iloc[:, i]] for i in range(table.shape[1])],
    }


def unpack(packed: Optional[Mapping[str, Any]]) -> Optional[pd.DataFrame]:
    if packed is None:
        return None
    if not packed["dates"]:
        return pd.DataFrame()
    table = pd.DataFrame(list(zip(*packed["figures"])), index=packed["lines"], dtype="float64")
    table.columns = pd.DatetimeIndex(packed["dates"]).as_unit("s")
    return table
