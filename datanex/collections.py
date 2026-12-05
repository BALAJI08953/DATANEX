"""Validated joins for a user's related tabular source files."""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

from .engine import MAX_ROWS


class CollectionJoinError(ValueError):
    """A related-file join needs a safe correction before it can be saved."""


def combine_related_frames(
    primary_name: str,
    primary: pd.DataFrame,
    related: list[dict[str, Any]],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    if primary.empty or not len(primary.columns):
        raise CollectionJoinError("The main file needs at least one data row and one field.")
    if primary.columns.duplicated().any():
        raise CollectionJoinError(f"The main file '{primary_name}' has duplicate field names. Rename them before combining.")
    if len(primary) > MAX_ROWS:
        raise CollectionJoinError(f"The main file exceeds the {MAX_ROWS:,}-row processing limit.")
    result = primary.copy()
    summaries = []
    for item in related:
        name = str(item.get("name", "related file"))
        frame = item.get("frame")
        left_key = item.get("left_key")
        right_key = item.get("right_key")
        allow_multiple = bool(item.get("allow_multiple", False))
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise CollectionJoinError(f"'{name}' has no data rows to combine.")
        if frame.columns.duplicated().any():
            raise CollectionJoinError(f"'{name}' has duplicate field names. Rename them before combining.")
        if left_key not in result or right_key not in frame:
            raise CollectionJoinError(f"Choose a matching field in both the main file and '{name}'.")
        if result[left_key].dtype != frame[right_key].dtype:
            raise CollectionJoinError(f"The selected match fields for '{name}' have different data types. Make their formats match first (for example, both as text IDs).")

        right = frame.loc[frame[right_key].notna()]
        duplicate_right = int(right[right_key].duplicated(keep=False).sum())
        if duplicate_right and not allow_multiple:
            raise CollectionJoinError(f"'{name}' has repeated values in '{right_key}'. Check the field or allow multiple matches if repeated rows are expected.")
        counts = right[right_key].value_counts(dropna=True)
        row_multiplier = result[left_key].map(counts).fillna(0).clip(lower=1)
        projected = int(row_multiplier.sum())
        if projected > MAX_ROWS:
            raise CollectionJoinError(f"Combining '{name}' would produce about {projected:,} rows, above the {MAX_ROWS:,}-row limit. Choose a more specific match field.")
        coverage_key=primary[left_key] if left_key in primary else result[left_key]
        matched=int(coverage_key.notna().sum() and coverage_key.isin(counts.index).sum())
        denominator=int(coverage_key.notna().sum())
        slug = re.sub(r"[^A-Za-z0-9]+", "_", name.rsplit(".", 1)[0]).strip("_")[:24] or "related"
        try:
            result = result.merge(
                right, how="left", left_on=left_key, right_on=right_key,
                suffixes=("", f"__{slug}"), validate=None if allow_multiple else "many_to_one",
                sort=False,
            )
        except (pd.errors.MergeError, ValueError, TypeError) as exc:
            raise CollectionJoinError(f"Could not safely match '{name}'. Check the selected fields and repeated IDs. Details: {exc}") from exc
        if len(result) > MAX_ROWS:
            raise CollectionJoinError(f"Combining '{name}' exceeded the {MAX_ROWS:,}-row limit. No source file was changed.")
        summaries.append({
            "file": name, "main_field": str(left_key), "related_field": str(right_key),
            "main_rows_matched": matched, "main_rows_checked": denominator,
            "match_rate": round(matched / denominator * 100, 1) if denominator else 0.0,
            "repeated_related_key_rows": duplicate_right,
            "rows_after_join": len(result), "multiple_matches_allowed": allow_multiple,
        })
    return result, summaries
