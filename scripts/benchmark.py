"""Reproducible local microbenchmarks for DataNex profiling/quality operations."""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datanex.engine import column_profile, issues, profile, quality
from datanex.collections import combine_related_frames


def measure(rows: int) -> dict:
    rng = np.random.default_rng(42)
    frame = pd.DataFrame({
        "transaction_value": rng.normal(125, 35, rows),
        "units": rng.integers(1, 20, rows),
        "region": rng.choice(["north", "south", "east", "west", None], rows),
        "category": rng.choice([f"category_{i}" for i in range(40)], rows),
    })
    frame.loc[::37, "transaction_value"] = np.nan
    result = {"rows": rows, "columns": len(frame.columns)}
    for name, operation in (("profile", profile), ("column_profile", column_profile), ("quality", quality), ("issues", issues)):
        started = time.perf_counter()
        operation(frame)
        result[f"{name}_seconds"] = round(time.perf_counter() - started, 4)
    result["dataframe_memory_mb"] = round(frame.memory_usage(deep=True).sum() / 1024**2, 2)
    main = pd.DataFrame({"record_id": np.arange(rows), "sales": rng.normal(100, 20, rows)})
    related = pd.DataFrame({"record_id": np.arange(rows), "available_stock": rng.integers(0, 500, rows)})
    started = time.perf_counter()
    combined, _ = combine_related_frames("sales.csv", main, [{"name":"stock.csv","frame":related,"left_key":"record_id","right_key":"record_id"}])
    result["related_join_seconds"] = round(time.perf_counter() - started, 4)
    result["related_join_rows"] = len(combined)
    result["combined_memory_mb"] = round(combined.memory_usage(deep=True).sum() / 1024**2, 2)
    return result


if __name__ == "__main__":
    runs = [measure(n) for n in (1_000, 10_000, 100_000)]
    print(json.dumps({"python": platform.python_version(), "platform": platform.platform(), "runs": runs}, indent=2))
